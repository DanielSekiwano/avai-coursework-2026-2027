import argparse
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import torchvision.utils as vutils
from tqdm import tqdm
import csv
from models.liif import LIIF

from utils.dataloader import DIV2KDataset
from utils.metrics import SREvaluator
from models.deep_unfolding import DeepUnfoldingPGD
from models.hat import CompactHAT
from models.nafnet import NAFNetSR

def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate Super-Resolution Models")

    # Allow parameter-free bicubic baseline without requiring a checkpoint file
    parser.add_argument('--model', type=str, required=True, choices=['bicubic', 'unfolding', 'liif', 'hat', 'nafnet'])
    parser.add_argument('--weights', type=str, default=None, help="Path to .pth file (unused for bicubic)")
    parser.add_argument('--output_dir', type=str, default='./results/task2_2', help="Where to save visual outputs")
    parser.add_argument('--scale', type=int, default=8, help="Downscaling factor")
    parser.add_argument('--val_hr', type=str, default='./data/val/DIV2K_valid_HR')
    parser.add_argument('--val_lr', type=str, default='./data/val/DIV2K_valid_LR_x8')
    parser.add_argument('--save_images', action='store_true', help="Flag to save output images to disk")
    parser.add_argument('--noise_level', type=float, default=0.0, help="Synthetic AWGN std dev in [0, 1]")
    parser.add_argument('--log_csv', type=str, default='./results/eval_log.csv', help="CSV path to append eval metrics")
    parser.add_argument('--model_scale', type=int, default=None,
                    help='Override model upsample scale (e.g. 8 for zero-shot x16 eval)')

    # Evaluation tagging, blind-sigma zero-shot testing, and report crop generation
    parser.add_argument('--tag', type=str, default=None, help="Label for CSV and saved visuals")
    parser.add_argument('--blind_sigma', action='store_true', help="Pass sigma=0.0 to model even when noise > 0")
    parser.add_argument('--save_visuals', action='store_true', help="Save 3-panel strips + standalone 512x512 crops for 3 images")
    return parser.parse_args()

def evaluate(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    if args.model != 'bicubic' and not args.weights:
        raise ValueError("--weights is required unless --model bicubic")
    tag = args.tag or f"{args.model}_x{args.scale}"

    # Dataloader setup (batch size 1 for evaluation)
    val_dataset = DIV2KDataset(
        hr_dir=args.val_hr, lr_dir=args.val_lr,
        scale=args.scale, is_train=False
    )
    val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False, num_workers=4, pin_memory=True)

    # Model selection
    if args.model == 'bicubic': 
        model = None
    elif args.model == 'unfolding':
        model = DeepUnfoldingPGD(scale=args.scale, num_stages=8, base_ch=48).to(device)
    elif args.model == 'liif':
        model = LIIF(scale=args.scale).to(device)
    elif args.model == 'hat':
        model = CompactHAT(scale=args.scale).to(device)
    elif args.model == 'nafnet':
        model = NAFNetSR(scale=args.model_scale or args.scale).to(device)
    else:
        raise ValueError(f"Unknown model type: {args.model}")

    # Load weights
    if model is not None:
        model.load_state_dict(torch.load(args.weights, map_location=device, weights_only=True))
        model.eval()

    if args.save_images:
        os.makedirs(args.output_dir, exist_ok=True)

    strips_dir = os.path.join(args.output_dir, 'visuals', 'strips')
    crops_dir = os.path.join(args.output_dir, 'visuals', 'crops')
    if args.save_visuals:
        os.makedirs(strips_dir, exist_ok=True)
        os.makedirs(crops_dir, exist_ok=True)

    # Initialize evaluator
    evaluator = SREvaluator(device=device)
    total_psnr, total_ssim, total_lpips = 0.0, 0.0, 0.0
    rng = torch.Generator(device=device).manual_seed(42)

    # Canonical validation indices and sigma passed to model (0.0 when testing clean weights zero-shot)
    vis_indices = {0, 15, 42}
    model_sigma = 0.0 if args.blind_sigma else args.noise_level

    with torch.no_grad():
        for i, (input_lr, target) in enumerate(tqdm(val_loader, desc=f"Eval [{args.model.upper()}]")):
            input_lr = input_lr.to(device, non_blocking=True)
            target = target.to(device, non_blocking=True)

            if args.noise_level > 0.0:
                noise = torch.randn(input_lr.shape, generator=rng, device=device, dtype=input_lr.dtype)
                input_lr = (input_lr + noise * args.noise_level).clamp(0.0, 1.0)

            # Forward pass under AMP, then cast back to FP32 and clamp to valid [0, 1] range
            with torch.amp.autocast('cuda', enabled=(device.type == 'cuda')):
                if args.model == 'bicubic':
                    output_hr = F.interpolate(input_lr, size=target.shape[-2:], mode='bicubic', align_corners=False)
                elif args.model == 'unfolding':
                    output_hr = model(input_lr, sigma=model_sigma, hr_size=target.shape[-2:])
                elif args.model == 'liif':
                    output_hr = model(input_lr, out_size=target.shape[-2:], sigma=model_sigma)
                else:
                    output_hr = model(input_lr, hr_size=target.shape[-2:])
            output_hr = output_hr.float().clamp(0.0, 1.0)
            metrics = evaluator.evaluate(output_hr, target)
            total_psnr += metrics['PSNR']
            total_ssim += metrics['SSIM']
            total_lpips += metrics['LPIPS']

            # Save 3-panel strips and standalone 512x512 crops for report figures
            if args.save_visuals and i in vis_indices:
                H, W = target.shape[-2:]
                ch, cw = min(512, H), min(512, W)
                y0, x0 = (H - ch) // 2, (W - cw) // 2
                crop_fn = lambda t: t[0, :, y0:y0 + ch, x0:x0 + cw]

                lr_near = F.interpolate(input_lr, size=(H, W), mode='nearest').clamp(0.0, 1.0)
                bicubic = F.interpolate(input_lr, size=(H, W), mode='bicubic', align_corners=False).clamp(0.0, 1.0)

                # 3-panel strip: [Bicubic | Prediction | Ground Truth]
                strip = torch.cat([crop_fn(bicubic), crop_fn(output_hr), crop_fn(target)], dim=2)
                vutils.save_image(strip, os.path.join(strips_dir, f"{tag}_n{args.noise_level:.2f}_img{i+1:03d}_strip.png"))
                vutils.save_image(crop_fn(output_hr), os.path.join(crops_dir, f"{tag}_n{args.noise_level:.2f}_img{i+1:03d}_crop.png"))

                # Save shared raw noisy LR & GT crops once per noise level
                lr_path = os.path.join(crops_dir, f"lr_n{args.noise_level:.2f}_img{i+1:03d}_crop.png")
                if not os.path.exists(lr_path):
                    vutils.save_image(crop_fn(lr_near), lr_path)
                gt_path = os.path.join(crops_dir, f"gt_img{i+1:03d}_crop.png")
                if not os.path.exists(gt_path):
                    vutils.save_image(crop_fn(target), gt_path)
                
    # Final aggregation
    avg_psnr = total_psnr / len(val_loader)
    avg_ssim = total_ssim / len(val_loader)
    avg_lpips = total_lpips / len(val_loader)

    weights_name = os.path.basename(args.weights) if args.weights else 'none'

    print("\n" + "="*40)
    print(f"Final Evaluation Results: {args.model.upper()}")
    print(f"Weights: {weights_name}")
    print(f"Scale: x{args.scale}")
    print("-" * 40)
    print(f"Average PSNR:  {avg_psnr:.2f} dB")
    print(f"Average SSIM:  {avg_ssim:.4f}")
    print(f"Average LPIPS: {avg_lpips:.4f}")
    print("="*40 + "\n")


    if args.log_csv:
        os.makedirs(os.path.dirname(args.log_csv) or '.', exist_ok=True)
        write_header = not os.path.exists(args.log_csv)
        with open(args.log_csv, 'a', newline='') as f:
            writer = csv.writer(f)
            if write_header:
                writer.writerow(['tag', 'model', 'weights', 'scale', 'noise_level', 'model_sigma', 'avg_psnr', 'avg_ssim', 'avg_lpips'])
            writer.writerow([
                tag, args.model, weights_name, args.scale,
                f"{args.noise_level:.2f}", f"{model_sigma:.2f}",
                f"{avg_psnr:.4f}", f"{avg_ssim:.6f}", f"{avg_lpips:.6f}"
            ])


if __name__ == "__main__":
    args = parse_args()
    evaluate(args)