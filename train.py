import argparse
import csv
import json
import os
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
import torchvision.utils as vutils
import lpips

from utils.dataloader import DIV2KDataset
from utils.metrics import SREvaluator
from models.deep_unfolding import DeepUnfoldingPGD
from models.liif import LIIF, sample_hr_coords
from models.hat import CompactHAT
from models.nafnet import NAFNetSR

def parse_args():
    parser = argparse.ArgumentParser(description="Train Super-Resolution Models")

    # Model configuration
    parser.add_argument('--model', type=str, required=True, choices=['unfolding', 'liif', 'hat', 'nafnet'],
                        help="Which model architecture to train")
    parser.add_argument('--run_name', type=str, default=None,
                        help="Subfolder inside save_dir (defaults to <model>_x<scale>_noise<noise>)")
    parser.add_argument('--scale', type=int, default=8,
                        help="Downscaling factor")
    parser.add_argument('--noise_level', type=float, default=0.0,
                        help="Synthetic noise level")
    parser.add_argument('--noise_max', type=float, default=0.0,
                        help="If > 0, sample per-image AWGN std ~ U[0, noise_max] during training")
    parser.add_argument('--val_noise', type=float, default=None,
                        help="Validation AWGN std (defaults to 0.05 if noise_max > 0 else noise_level)")
    parser.add_argument('--init_weights', type=str, default=None,
                        help="Path to .pth state_dict to warm-start fine-tuning")

    # Training hyperparameters
    parser.add_argument('--epochs', type=int, default=300, help="Number of training epochs")
    parser.add_argument('--batch_size', type=int, default=16, help="Training batch size")
    parser.add_argument('--lr', type=float, default=2e-4, help="Initial learning rate")
    parser.add_argument('--val_every', type=int, default=5, help="Validate every N epochs")
    parser.add_argument('--no_amp', action='store_true', help="Disable FP16 mixed precision")
    parser.add_argument('--num_samples', type=int, default=2304, help="HR coords sampled per patch for LIIF training")
    parser.add_argument('--lpips_weight', type=float, default=0.0,
                        help="Perceptual LPIPS loss weight (0.0 = pure L1, backwards compatible)")
    parser.add_argument('--lpips_net', type=str, default='vgg', choices=['vgg', 'alex'],
                        help="Backbone for training perceptual loss (default: vgg to separate from alex eval)")
    # Paths
    parser.add_argument('--train_hr', type=str, default='./data/train/DIV2K_train_HR')
    parser.add_argument('--train_lr', type=str, default='./data/train/DIV2K_train_LR_x8')
    parser.add_argument('--val_hr', type=str, default='./data/val/DIV2K_valid_HR')
    parser.add_argument('--val_lr', type=str, default='./data/val/DIV2K_valid_LR_x8')
    parser.add_argument('--save_dir', type=str, default='./experiments', help="Root directory for run outputs")

    return parser.parse_args()

def forward_model(model, args, input_lr, hr_size, sigma=None):
    """Forward wrapper to generalise trainer across all 3 models"""
    s = args.noise_level if sigma is None else sigma
    if args.model == 'unfolding':
        return model(input_lr, sigma=s, hr_size=hr_size)
    if args.model == 'liif':
        return model(input_lr, out_size=hr_size, sigma=s)
    return model(input_lr, hr_size=hr_size)

def save_comparison_strip(lr_img, pred_hr, target_hr, out_path, crop=512):
    """Saves horizontal [Bicubic | Prediction | Ground Truth] centre crop"""
    hr_size = target_hr.shape[-2:]
    bicubic = F.interpolate(lr_img, size=hr_size, mode='bicubic', align_corners=False).clamp(0.0, 1.0)
    
    H, W = hr_size
    ch, cw = min(crop, H), min(crop, W)
    y0, x0 = (H - ch) // 2, (W - cw) // 2

    strip = torch.cat([
        bicubic[0, :, y0 : y0 + ch, x0 : x0 + cw],
        pred_hr[0, :, y0 : y0 + ch, x0 : x0 + cw],
        target_hr[0, :, y0 : y0 + ch, x0 : x0 + cw],
    ], dim=2)
    vutils.save_image(strip, out_path)

def train(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    use_amp = (device.type == 'cuda') and (not args.no_amp)

    # run folder: ./experiments/<run_name>/{checkpoints, visuals, metrics_log.csv, config.json}
    noise_tag = f"noisemax{args.noise_max:.2f}" if args.noise_max > 0 else f"noise{args.noise_level}"
    val_sigma = args.val_noise if args.val_noise is not None else (0.05 if args.noise_max > 0.0 else args.noise_level)
    run_name = args.run_name or f"{args.model}_x{args.scale}_{noise_tag}"
    exp_dir = os.path.join(args.save_dir, run_name)
    ckpt_dir = os.path.join(exp_dir, 'checkpoints')
    vis_dir = os.path.join(exp_dir, 'visuals')
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(vis_dir, exist_ok=True)

    # Dataloaders
    train_dataset = DIV2KDataset(
        hr_dir=args.train_hr, lr_dir=args.train_lr,
        scale=args.scale, is_train=True
    )
    val_dataset = DIV2KDataset(
        hr_dir=args.val_hr, lr_dir=args.val_lr,
        scale=args.scale, is_train=False
    )

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=0, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False, num_workers=0, pin_memory=True)

    # Model selection
    if args.model == 'unfolding':
        model = DeepUnfoldingPGD(scale=args.scale, num_stages=8, base_ch=48).to(device)
    elif args.model == 'liif':
        model = LIIF(scale=args.scale).to(device)
    elif args.model == 'hat':
        model = CompactHAT(scale=args.scale).to(device)
    elif args.model == 'nafnet':
        model = NAFNetSR(scale=args.scale).to(device)
    else:
        raise ValueError(f"Unknown model type: {args.model}")

    if args.init_weights:
        ckpt = torch.load(args.init_weights, map_location=device, weights_only=True)
        # Allow partial load when adding a 4th PixelShuffle stage for x16
        strict = args.model not in ('hat', 'nafnet')
        missing, unexpected = model.load_state_dict(ckpt, strict=strict)
        print(f"Loaded initial weights: {args.init_weights}", flush=True)
        if missing or unexpected:
            print(f"  Partial load | Missing: {missing} | Unexpected: {unexpected}", flush=True)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
    scaler = torch.amp.GradScaler('cuda', enabled=use_amp)
    criterion = nn.L1Loss().to(device)
    evaluator = SREvaluator(device=device)

    lpips_train_fn = None
    if args.lpips_weight > 0.0:
        lpips_train_fn = lpips.LPIPS(net=args.lpips_net).to(device).eval()
        for p in lpips_train_fn.parameters():
            p.requires_grad = False
        print(f"Perceptual loss active: L1 + {args.lpips_weight} * LPIPS({args.lpips_net})", flush=True)

    # Save run config immediately
    config = vars(args).copy()
    config.update({'run_name': run_name, 'trainable_params': n_params, 'device': str(device), 'amp': use_amp})
    with open(os.path.join(exp_dir, 'config.json'), 'w') as f:
        json.dump(config, f, indent=2)

    # CSV log header (flushed on every validation pass)
    csv_path = os.path.join(exp_dir, 'metrics_log.csv')
    has_alphas = hasattr(model, 'get_step_sizes')
    has_betas = hasattr(model, 'betas')
    alpha_cols = [f'alpha_{k}' for k in range(len(model.get_step_sizes()))] if has_alphas else []
    beta_cols = [f'beta_{k}' for k in range(len(model.betas))] if has_betas else []
    with open(csv_path, 'w', newline='') as f:
        csv.writer(f).writerow(
            ['epoch', 'train_loss', 'val_psnr', 'val_ssim', 'val_lpips', 'lr', 'elapsed_min'] + alpha_cols + beta_cols
        )

    print(f"Run: {run_name} | Device: {device} | Params: {n_params:,} | AMP: {use_amp}", flush=True)
    print(f"Outputs: {exp_dir}", flush=True)

    best_psnr, best_ssim, best_lpips = 0.0, 0.0, float('inf')
    vis_indices = {0, 15, 42}
    start_time = time.time()

    # Training loop
    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss = 0.0

        # DIV2KDataset returns (lr_tensor, hr_tensor)
        for input_lr, target in train_loader:
            input_lr = input_lr.to(device, non_blocking=True)
            target = target.to(device, non_blocking=True)

            if args.noise_max > 0.0:
                sigma_batch = torch.rand(input_lr.size(0), device=device) * args.noise_max
                input_lr = (input_lr + torch.randn_like(input_lr) * sigma_batch.view(-1, 1, 1, 1)).clamp(0.0, 1.0)
            elif args.noise_level > 0.0:
                sigma_batch = args.noise_level
                input_lr = (input_lr + torch.randn_like(input_lr) * args.noise_level).clamp(0.0, 1.0)
            else:
                sigma_batch = 0.0

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast('cuda', enabled=use_amp):
                if args.model == 'liif' and lpips_train_fn is None:
                    # Sample sparse HR coords per patch for fast training instead of full 192x192 grid
                    coord, cell, gt_rgb = sample_hr_coords(target, num_samples=args.num_samples)
                    output_hr = model(input_lr, coord=coord, cell=cell, sigma=sigma_batch)
                    loss = criterion(output_hr, gt_rgb)
                else:
                    # Full-patch prediction otherwise
                    output_hr = forward_model(model, args, input_lr, hr_size=target.shape[-2:], sigma=sigma_batch)
                    loss = criterion(output_hr, target)

            if lpips_train_fn is not None:
                with torch.amp.autocast('cuda', enabled=False):
                    pred_norm = output_hr.float().clamp(0.0, 1.0) * 2.0 - 1.0
                    gt_norm = target.float() * 2.0 - 1.0
                    p_loss = lpips_train_fn(pred_norm, gt_norm).mean()
                loss = loss + args.lpips_weight * p_loss

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()

            train_loss += loss.item()

        scheduler.step()
        avg_train_loss = train_loss / len(train_loader)
        current_lr = scheduler.get_last_lr()[0]
        elapsed_min = (time.time() - start_time) / 60.0

        should_validate = (epoch == 1) or (epoch % args.val_every == 0) or (epoch == args.epochs)
        if not should_validate:
            print(f"Epoch [{epoch:03d}/{args.epochs}] ({elapsed_min:5.1f}m) | Train L1: {avg_train_loss:.4f} | LR: {current_lr:.2e}", flush=True)
            continue

        del loss, output_hr
        optimizer.zero_grad(set_to_none=True)

        # Validation
        model.eval()
        if device.type == 'cuda':
            torch.cuda.empty_cache()

        val_psnr, val_ssim, val_lpips = 0.0, 0.0, 0.0
        vis_cache = {}
        val_rng = torch.Generator(device=device).manual_seed(42)

        with torch.no_grad():
            for i, (input_lr, target) in enumerate(val_loader):
                input_lr = input_lr.to(device, non_blocking=True)
                target = target.to(device, non_blocking=True)

                # Deterministic validation via seed
                if val_sigma > 0.0:
                    noise = torch.randn(input_lr.shape, generator=val_rng, device=device, dtype=input_lr.dtype)
                    input_lr = (input_lr + noise * val_sigma).clamp(0.0, 1.0)

                with torch.amp.autocast('cuda', enabled=use_amp):
                    output_hr = forward_model(model, args, input_lr, hr_size=target.shape[-2:], sigma=val_sigma)
                output_hr = output_hr.float().clamp(0.0, 1.0)
                metrics = evaluator.evaluate(output_hr, target)

                val_psnr += metrics['PSNR']
                val_ssim += metrics['SSIM']
                val_lpips += metrics['LPIPS']

                if i in vis_indices:
                    strip_path = os.path.join(vis_dir, f"ep{epoch:03d}_img{i+1:03d}_strip.png")
                    save_comparison_strip(input_lr, output_hr, target, strip_path)
                    vis_cache[i] = output_hr.detach().cpu()

        n_val = len(val_loader)
        val_psnr /= n_val
        val_ssim /= n_val
        val_lpips /= n_val

        print(
            f"Epoch [{epoch:03d}/{args.epochs}] ({elapsed_min:5.1f}m) | "
            f"Train L1: {avg_train_loss:.4f} | "
            f"Val PSNR: {val_psnr:.2f} dB | Val SSIM: {val_ssim:.4f} | Val LPIPS: {val_lpips:.4f} | "
            f"LR: {current_lr:.2e}",
            flush=True
        )

        # Flush row to CSV immediately
        alpha_vals = [f"{a:.4f}" for a in model.get_step_sizes().detach().cpu().tolist()] if has_alphas else []
        beta_vals = [f"{b:.4f}" for b in model.betas.detach().cpu().tolist()] if has_betas else []
        with open(csv_path, 'a', newline='') as f:
            csv.writer(f).writerow(
                [epoch, f"{avg_train_loss:.6f}", f"{val_psnr:.4f}", f"{val_ssim:.6f}",
                 f"{val_lpips:.6f}", f"{current_lr:.2e}", f"{elapsed_min:.2f}"] + alpha_vals + beta_vals
            )

        # Save independent best checkpoints + full-res PNGs for best PSNR / LPIPS
        checkpoint_base = os.path.join(ckpt_dir, f"scale{args.scale}_{noise_tag}")

        if val_psnr > best_psnr:
            best_psnr = val_psnr
            torch.save(model.state_dict(), f"{checkpoint_base}_best_psnr.pth")
            for idx, img_tensor in vis_cache.items():
                vutils.save_image(img_tensor, os.path.join(vis_dir, f"best_psnr_img{idx+1:03d}_full.png"))
            print(f"  --> [PSNR]  New best: {best_psnr:.2f} dB", flush=True)

        if val_ssim > best_ssim:
            best_ssim = val_ssim
            torch.save(model.state_dict(), f"{checkpoint_base}_best_ssim.pth")
            print(f"  --> [SSIM]  New best: {best_ssim:.4f}", flush=True)

        if val_lpips < best_lpips:
            best_lpips = val_lpips
            torch.save(model.state_dict(), f"{checkpoint_base}_best_lpips.pth")
            for idx, img_tensor in vis_cache.items():
                vutils.save_image(img_tensor, os.path.join(vis_dir, f"best_lpips_img{idx+1:03d}_full.png"))
            print(f"  --> [LPIPS] New best: {best_lpips:.4f}", flush=True)

        # Overwrite resumable latest state every validation pass
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict(),
            'best_psnr': best_psnr,
            'best_ssim': best_ssim,
            'best_lpips': best_lpips,
        }, f"{checkpoint_base}_latest.pth")

    print("\n" + "=" * 50, flush=True)
    print(f"Finished: {run_name}", flush=True)
    print(f"Best PSNR:  {best_psnr:.2f} dB | Best SSIM: {best_ssim:.4f} | Best LPIPS: {best_lpips:.4f}", flush=True)
    print(f"Outputs saved in: {exp_dir}", flush=True)
    print("=" * 50, flush=True)
if __name__ == "__main__":
    args = parse_args()
    train(args)