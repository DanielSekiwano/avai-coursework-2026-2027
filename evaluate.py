import argparse
import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import torchvision.utils as vutils
from tqdm import tqdm

from utils.dataloader import DIV2KDataset
from utils.metrics import SREvaluator

def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate Super-Resolution Models")
    parser.add_argument('--model', type=str, required=True, choices=['unfolding', 'liif', 'challenge'])
    parser.add_argument('--weights', type=str, required=True, help="Path to the specific .pth file to load")
    parser.add_argument('--scale', type=int, default=8, help="Downscaling factor")
    parser.add_argument('--val_hr', type=str, default='./data/val/DIV2K_valid_HR')
    parser.add_argument('--val_lr', type=str, default='./data/val/DIV2K_valid_LR_x8')
    parser.add_argument('--save_images', action='store_true', help="Flag to save output images to disk")
    parser.add_argument('--output_dir', type=str, default='./results', help="Where to save visual outputs")
    return parser.parse_args()

def evaluate(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Dataloader setup (batch size 1 for evaluation)
    val_dataset = DIV2KDataset(
        hr_dir=args.val_hr, lr_dir=args.val_lr,
        scale=args.scale, is_train=False
    )
    val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False, num_workers=4, pin_memory=True)

    # Model selection
    if args.model == 'unfolding':
        model = nn.Identity()  # Placeholder for actual unfolding model
    elif args.model == 'liif':
        model = nn.Identity()  # Placeholder for actual LIIF model
    elif args.model == 'challenge':
        model = nn.Identity()  # Placeholder for actual challenge model
    else:
        raise ValueError(f"Unknown model type: {args.model}")

    # Load weights
    model.load_state_dict(torch.load(args.weights, map_location=device))
    model.eval()

    # Initialize evaluator
    evaluator = SREvaluator(device=device)
    total_psnr, total_ssim, total_lpips = 0.0, 0.0, 0.0

    # Output dict for qualitative analysis
    if args.save_images:
        # vutils handles [0, 1] tensor to 255 PNG conversion
        out_path = os.path.join(args.output_dir, f"{args.model}_img{i+1:03d}")
        vutils.save_image(output_hr, out_path)

    # Final aggregation
    avg_psnr = total_psnr / len(val_loader)
    avg_ssim = total_ssim / len(val_loader)
    avg_lpips = total_lpips / len(val_loader)

    print("\n" + "="*40)
    print(f"Final Evaluation Results: {args.model.upper()}")
    print(f"Weights: {os.path.basename(args.weights)}")
    print(f"Scale: x{args.scale}")
    print("-" * 40)
    print(f"Average PSNR:  {avg_psnr:.2f} dB")
    print(f"Average SSIM:  {avg_ssim:.4f}")
    print(f"Average LPIPS: {avg_lpips:.4f}")
    print("="*40 + "\n")


if __name__ == "__main__":
    args = parse_args()
    evaluate(args)