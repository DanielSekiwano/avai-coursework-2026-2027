import torch
import torch.nn as nn
import torch.nn.functional as F

class ResBlock(nn.Module):
    """Residual conv block without BatchNorm (preserving pixel contrast for SR)"""
    def __init__(self, channels: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x) # Residual

class ResUNetDenoiser(nn.Module):
    """
    Learned proximal operator is a denoiser 
    Using 3-scale UNet to achieve wider receptive field than x8/x16 pixel blocks
    """
    def __init__(self, base_ch: int = 48):
        super().__init__()

        # 4 in channels, RGB and constant noise-level map sigma
        self.enc1 = nn.Sequential(
            nn.Conv2d(4, base_ch, kernel_size=3, padding=1),
            ResBlock(base_ch)
        )
        self.down1 = nn.Sequential(
            nn.Conv2d(base_ch, base_ch * 2, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            ResBlock(base_ch * 2)
        )
        self.bottleneck = nn.Sequential(
            nn.Conv2d(base_ch * 2, base_ch * 4, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            ResBlock(base_ch * 4)
        )

        # Decoder fuses upsampled features using encoder skip connections
        self.dec2 = nn.Sequential(
            nn.Conv2d(base_ch * 4 + base_ch * 2, base_ch * 2, kernel_size=1),
            nn.ReLU(inplace=True),
            ResBlock(base_ch * 2)
        )
        self.dec1 = nn.Sequential(
            nn.Conv2d(base_ch * 2 + base_ch, base_ch, kernel_size=1),
            nn.ReLU(inplace=True),
            ResBlock(base_ch)
        )
        self.tail = nn.Conv2d(base_ch, 3, kernel_size=3, padding=1)

    def forward(self, v: torch.Tensor, sigma_map: torch.Tensor) -> torch.Tensor:
        _, _, H, W = v.shape
        x_in = torch.cat([v, sigma_map], dim=1)

        # Padding to nearest multiple of 4 for clean alignment
        pad_h = (4 - H % 4) % 4
        pad_w = (4 - W % 4) % 4

        if pad_h > 0 or pad_w > 0:
            x_in = F.pad(x_in, (0, pad_w, 0, pad_h), mode='reflect')
        
        e1 = self.enc1(x_in)
        e2 = self.down1(e1)
        b = self.bottleneck(e2)

        d2 = F.interpolate(b, size=e2.shape[-2:], mode='bilinear', align_corners=False)
        d2 = self.dec2(torch.cat([d2, e2], dim=1))

        d1 = F.interpolate(d2, size=e1.shape[-2:], mode='bilinear', align_corners=False)
        d1 = self.dec1(torch.cat([d1, e1], dim=1))

        residual = self.tail(d1)[:, :, :H, :W]

        return residual


    
class DeepUnfoldingPGD(nn.Module):
    """
    Unfolded ISTA for SR, using a learned denoising prior
    """

    def __init__(self, scale: int = 8, num_stages: int = 8, base_ch: int = 48):
        super().__init__()
        self.scale = scale
        self.num_stages = num_stages

        # Weight sharing replicates constant prior
        self.denoiser = ResUNetDenoiser(base_ch=base_ch)

        # Learnable step sizes
        self.step_logits = nn.Parameter(torch.full((num_stages,), -0.7))

        # Scales the correction
        self.betas = nn.Parameter(torch.ones(num_stages))

    
    def get_step_sizes(self) -> torch.Tensor:
        """Returns +ve stable step sizes for gradient descent"""
        return 1.5 * torch.sigmoid(self.step_logits)

    @staticmethod
    def H(x: torch.Tensor, lr_size: tuple[int, int]) -> torch.Tensor:
        """Forward operator H performs downsampling from HR to LR"""
        return F.interpolate(x, size=lr_size, mode='bicubic', align_corners=False, antialias=True)

    @staticmethod
    def P(err: torch.Tensor, hr_size: tuple[int, int]) -> torch.Tensor:
        """Back-projection operator P approximates scaled upsampling"""
        return F.interpolate(err, size=hr_size, mode='bicubic', align_corners=False, antialias=False)

    def _make_sigma_map(self, x: torch.Tensor, sigma) -> torch.Tensor:
        """Broadcasts noise standard deviation sigma to shape (B, 1, H, W)"""
        B, _, H, W = x.shape
        if isinstance(sigma, (int, float)):
            return torch.full((B, 1, H, W), float(sigma), device=x.device, dtype=x.dtype)
        return sigma.view(B, 1, 1, 1).to(device=x.device, dtype=x.dtype).expand(B, 1, H, W)


    def forward(
        self,
        y: torch.Tensor,
        sigma: float | torch.Tensor = 0.0,
        hr_size: tuple[int, int] | None = None,
    ) -> torch.Tensor:
    
        lr_size = y.shape[-2:]
        if hr_size is None:
            hr_size = (lr_size[0] * self.scale, lr_size[1] * self.scale)

        # Initialised with bicubic upsampling
        x = self.P(y, hr_size)
        sigma_map = self._make_sigma_map(x, sigma)
        alphas = self.get_step_sizes()

        # Unfolded ISTA loop for L stages
        for l in range(self.num_stages):

            # Data fidelity gradient step
            lr_residual = y - self.H(x, lr_size)
            v = x + alphas[l] * self.P(lr_residual, hr_size)

            # Learned proximal denoising step
            x = v + self.betas[l] * self.denoiser(v, sigma_map)

        return x


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = DeepUnfoldingPGD(scale=8, num_stages=8, base_ch=48).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Device: {device} | Trainable parameters: {n_params:,}")

    # Training patch forward + backward pass, 16x16 LR -> 128x128 HR
    lr_patch = torch.rand(4, 3, 16, 16, device=device)
    hr_pred = model(lr_patch, sigma=0.0)
    loss = hr_pred.mean()
    loss.backward()
    print(f"[Train Patch x8] {tuple(lr_patch.shape)} -> {tuple(hr_pred.shape)} | Grad OK")

    # x16 scaling (same arch, scale shifted)
    model_x16 = DeepUnfoldingPGD(scale=16, num_stages=8, base_ch=48).to(device)
    lr_x16 = torch.rand(2, 3, 12, 12, device=device)
    with torch.no_grad():
        hr_x16 = model_x16(lr_x16, sigma=0.05)
    print(f"[Task x16] {tuple(lr_x16.shape)} -> {tuple(hr_x16.shape)}")

    # OOM/Shape errors
    lr_2k = torch.rand(1, 3, 170, 255, device=device)
    with torch.no_grad():
        hr_2k = model(lr_2k, sigma=0.0, hr_size=(1356, 2040))
    print(f"[Full 2k Val] {tuple(lr_2k.shape)} -> {tuple(hr_2k.shape)}")