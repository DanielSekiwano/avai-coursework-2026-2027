import argparse
import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm

from utils.dataloader import DIV2KDataset
from utils.metrics import SREvaluator

def parse_args():
    parser = argparse.ArgumentParser(description="Train Super-Resolution Models")
    
    # Model configuration
    parser.add_argument('--model', type=str, required=True, choices=['unfolding', 'liif', 'challenge'], 
                        help="Which model architecture to train")
    parser.add_argument('--scale', type=int, default=8, 
                        help="Downscaling factor")
    parser.add_argument('--noise_level', type=float, default=0.0, 
                        help="Synthetic noise level")
    
    # Training hyperparameters
    parser.add_argument('--epochs', type=int, default=50, help="Number of training epochs")
    parser.add_argument('--batch_size', type=int, default=16, help="Training batch size")
    parser.add_argument('--lr', type=float, default=1e-4, help="Learning rate")
    
    # Paths
    parser.add_argument('--train_hr', type=str, default='./data/train/DIV2K_train_HR')
    parser.add_argument('--train_lr', type=str, default='./data/train/DIV2K_train_LR_x8')
    parser.add_argument('--val_hr', type=str, default='./data/val/DIV2K_valid_HR')
    parser.add_argument('--val_lr', type=str, default='./data/val/DIV2K_valid_LR_x8')
    parser.add_argument('--save_dir', type=str, default='./weights', help="Directory to save model checkpoints")
    
    return parser.parse_args()

def train(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Isolating weights by model preventing overwriting
    model_save_path = os.path.join(args.save_dir, args.model)
    os.makedirs(model_save_path, exist_ok=True)

    # Dataloaders
    train_dataset = DIV2KDataset(
        hr_dir=args.train_hr, lr_dir=args.train_lr,
        scale=args.scale, is_train=True
    )
    val_dataset = DIV2KDataset(
        hr_dir=args.val_hr, lr_dir=args.val_lr,
        scale=args.scale, is_train=False
    )

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=4, pin_memory=True)

    # Model selection
    if args.model == 'unfolding':
        model = nn.Identity()  # Placeholder for actual unfolding model
    elif args.model == 'liif':
        model = nn.Identity()  # Placeholder for actual LIIF model
    elif args.model == 'challenge':
        model = nn.Identity()  # Placeholder for actual challenge model
    else:
        raise ValueError(f"Unknown model type: {args.model}")

    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.L1Loss().to(device) 
    evaluator = SREvaluator(device=device)
    best_psnr, best_ssim, best_lpips = 0.0, 0.0, float('inf')

    # Training loop
    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss = 0.0

        loop = tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs} [{args.model.upper()}]")
        for target, input_lr in loop:
            input_lr = input_lr.to(device, non_blocking=True)
            target = target.to(device, non_blocking=True)

            output_hr = model(input_lr)
            loss = criterion(output_hr, target)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

            train_loss += loss.item()
            loop.set_postfix(loss=loss.item())

            average_loss = train_loss / len(train_loader)

        avg_train_loss = train_loss / len(train_loader)

        # Validation
        model.eval()
        val_psnr, val_ssim, val_lpips = 0.0, 0.0, 0.0

        with torch.no_grad():
            for target, input_lr in val_loader:
                input_lr = input_lr.to(device, non_blocking=True)
                target = target.to(device, non_blocking=True)

                output_hr = model(input_lr)
                metrics = evaluator.evaluate(output_hr, target)

                val_psnr += metrics['PSNR']
                val_ssim += metrics['SSIM']
                val_lpips += metrics['LPIPS']

        val_psnr /= len(val_loader)
        val_ssim /= len(val_loader)
        val_lpips /= len(val_loader)

        print(f"Epoch [{epoch}/{args.epochs}] - Train Loss: {avg_train_loss:.4f} | Val PSNR: {val_psnr:.2f} | Val SSIM: {val_ssim:.4f} | Val LPIPS: {val_lpips:.4f}")


        checkpoint_base = os.path.join(model_save_path, f"scale{args.scale}_noise{args.noise_level}")

        # Save the model if it has the best PSNR, SSIM, or LPIPS
        if val_psnr > best_psnr:
            best_psnr = val_psnr
            torch.save(model.state_dict(), f"{checkpoint_base}_best_psnr.pth")
            print(f"[PSNR] Saved best PSNR model with PSNR: {best_psnr:.2f}")

        if val_ssim > best_ssim:
            best_ssim = val_ssim
            torch.save(model.state_dict(), f"{checkpoint_base}_best_ssim.pth")
            print(f"[SSIM] Saved best SSIM model with SSIM: {best_ssim:.4f}")

        if val_lpips < best_lpips:
            best_lpips = val_lpips
            torch.save(model.state_dict(), f"{checkpoint_base}_best_lpips.pth")
            print(f"[LPIPS] Saved best LPIPS model with LPIPS: {best_lpips:.4f}")

if __name__ == "__main__":
    args = parse_args()
    train(args)