import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class LayerNorm2d(nn.Module):
    """Channel-wise LayerNorm for (B, C, H, W) feature maps"""
    def __init__(self, channels: int):
        super().__init__()
        self.norm = nn.LayerNorm(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)


class SimpleGate(nn.Module):
    """Activation-free nonlinearity: split channels in half and multiply"""
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1, x2 = x.chunk(2, dim=1)
        return x1 * x2


class LocalSCA(nn.Module):
    """Simplified Channel Attention with local window pooling at eval (TLC)"""
    def __init__(self, channels: int, local_k: int = 25):
        super().__init__()
        self.local_k = local_k
        self.proj = nn.Conv2d(channels, channels, kernel_size=1)
        # Start near identity gate (x * 1.0) so early spatial gradients are not attenuated
        nn.init.normal_(self.proj.weight, mean=0.0, std=1e-2)
        nn.init.ones_(self.proj.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, _, H, W = x.shape
        if self.training or H < self.local_k or W < self.local_k:
            pool = F.adaptive_avg_pool2d(x, 1)
        else:
            pool = F.avg_pool2d(
                x,
                kernel_size=self.local_k,
                stride=1,
                padding=self.local_k // 2,
                count_include_pad=False,
            )
        return x * self.proj(pool)


class NAFBlock(nn.Module):
    """Nonlinear Activation Free block (spatial depthwise + channel FFN)"""
    def __init__(self, c: int, dw_expand: int = 2, ffn_expand: int = 2, local_k: int = 25):
        super().__init__()
        dw_c = c * dw_expand
        ffn_c = c * ffn_expand

        self.norm1 = LayerNorm2d(c)
        self.conv1 = nn.Conv2d(c, dw_c, kernel_size=1)
        self.conv2 = nn.Conv2d(dw_c, dw_c, kernel_size=3, padding=1, groups=dw_c)
        self.sg = SimpleGate()
        self.sca = LocalSCA(dw_c // 2, local_k=local_k)
        self.conv3 = nn.Conv2d(dw_c // 2, c, kernel_size=1)

        self.norm2 = LayerNorm2d(c)
        self.conv4 = nn.Conv2d(c, ffn_c, kernel_size=1)
        self.conv5 = nn.Conv2d(ffn_c // 2, c, kernel_size=1)

        self.beta = nn.Parameter(torch.full((1, c, 1, 1), 0.1))
        self.gamma = nn.Parameter(torch.full((1, c, 1, 1), 0.1))

    def forward(self, inp: torch.Tensor) -> torch.Tensor:
        x = self.norm1(inp)
        x = self.conv2(self.conv1(x))
        x = self.sg(x)
        x = self.sca(x)
        y = inp + self.conv3(x) * self.beta

        x = self.sg(self.conv4(self.norm2(y)))
        return y + self.conv5(x) * self.gamma


class GatedUpsampleStage(nn.Module):
    """2x PixelShuffle stage with activation-free residual SimpleGate refinement"""
    def __init__(self, channels: int):
        super().__init__()
        self.conv_up = nn.Conv2d(channels, channels * 4, kernel_size=3, padding=1)
        self.shuffle = nn.PixelShuffle(2)

        # Residual gated refinement keeps each 2x stage nonlinear without main-path variance collapse
        self.norm = LayerNorm2d(channels)
        self.refine_conv1 = nn.Conv2d(channels, channels * 2, kernel_size=3, padding=1)
        self.sg = SimpleGate()
        self.refine_conv2 = nn.Conv2d(channels, channels, kernel_size=1)
        self.scale = nn.Parameter(torch.full((1, channels, 1, 1), 0.1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.shuffle(self.conv_up(x))
        r = self.refine_conv2(self.sg(self.refine_conv1(self.norm(x))))
        return x + r * self.scale


class NAFNetSR(nn.Module):
    """100% activation-free NAFNet adapted for x8 / x16 super-resolution"""
    def __init__(
        self,
        scale: int = 8,
        width: int = 96,
        num_blocks: int = 20,
        upsample_feat: int = 48,
    ):
        super().__init__()
        num_stages = int(math.log2(scale))
        assert 2 ** num_stages == scale, "scale must be a power of 2 (e.g. 8 or 16)"

        self.scale = scale
        # Match eval local pooling window to LR training crop (24 -> 25 at x8, 12 -> 13 at x16)
        local_k = max(13, (192 // scale) | 1)

        self.conv_first = nn.Conv2d(3, width, kernel_size=3, padding=1)
        self.blocks = nn.Sequential(*[NAFBlock(width, local_k=local_k) for _ in range(num_blocks)])
        self.conv_after_body = nn.Conv2d(width, width, kernel_size=3, padding=1)

        self.conv_before_upsample = nn.Conv2d(width, upsample_feat, kernel_size=3, padding=1)
        self.upsample = nn.ModuleList([GatedUpsampleStage(upsample_feat) for _ in range(num_stages)])
        self.conv_last = nn.Conv2d(upsample_feat, 3, kernel_size=3, padding=1)
        nn.init.normal_(self.conv_last.weight, mean=0.0, std=1e-2)
        nn.init.zeros_(self.conv_last.bias)

    def forward(self, x: torch.Tensor, hr_size: tuple[int, int] | None = None) -> torch.Tensor:
        _, _, H, W = x.shape
        target_size = hr_size if hr_size is not None else (H * self.scale, W * self.scale)

        base = F.interpolate(x, size=target_size, mode="bicubic", align_corners=False)

        f0 = self.conv_first((x - 0.5) * 2.0)
        f = f0 + self.conv_after_body(self.blocks(f0))

        out = self.conv_before_upsample(f)
        for stage in self.upsample:
            out = stage(out)
        res = self.conv_last(out)

        if res.shape[-2:] != target_size:
            res = F.interpolate(res, size=target_size, mode="bicubic", align_corners=False)

        return base + res