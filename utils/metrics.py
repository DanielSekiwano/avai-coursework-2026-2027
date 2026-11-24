import torch
from torchmetrics.image import PeakSignalNoiseRatio, StructuralSimilarityIndexMeasure
from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity

class SREvaluator:

    def __init__(self, device='cuda'):
        self.device = device
        
        # Initialize metrics
        # data_range=1.0 because dataloader normalises tensors to [0, 1]
        self.psnr = PeakSignalNoiseRatio(data_range=1.0).to(device)
        self.ssim = StructuralSimilarityIndexMeasure(data_range=1.0).to(device)

        # alexnet-based LPIPS model is standard for perceptual SR evaluation
        # normalize=True expects inputs in [0, 1] range and handles shift to [-1, 1] internally
        self.lpips = LearnedPerceptualImagePatchSimilarity(net_type='alex', normalize=True).to(device)

    def evaluate(self, sr_tensor, hr_tensor):
        """
        Evaluate the super-resolved image against the high-resolution ground truth using PSNR, SSIM, and LPIPS metrics.

        Args:
            sr_tensor (torch.Tensor): Super-resolved image tensor of shape (B, C, H, W) in [0, 1].
            hr_tensor (torch.Tensor): High-resolution ground truth tensor of shape (B, C, H, W) in [0, 1].

        Returns:
            dict: A dictionary containing the computed PSNR, SSIM, and LPIPS values.
        """
        # Ensure the tensors are on the correct device
        sr_tensor = sr_tensor.to(self.device).clamp(0.0, 1.0)
        hr_tensor = hr_tensor.to(self.device).clamp(0.0, 1.0)

        # We just want the metric values, so we disable gradients
        with torch.no_grad():
            psnr_val = self.psnr(sr_tensor, hr_tensor).item()
            ssim_val = self.ssim(sr_tensor, hr_tensor).item()
            lpips_val = self.lpips(sr_tensor, hr_tensor).item()

            # Reset state to avoid accumulation in VRAM
            self.psnr.reset()
            self.ssim.reset()
            self.lpips.reset()

        return {
            'PSNR': psnr_val,
            'SSIM': ssim_val,
            'LPIPS': lpips_val
        }
        