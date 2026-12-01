import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def window_partition(x: torch.Tensor, ws: int) -> torch.Tensor:
    """Split (B, H, W, C) into non-overlapping (B*nW, ws, ws, C) windows"""
    B, H, W, C = x.shape
    x = x.view(B, H // ws, ws, W // ws, ws, C)
    return x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, ws, ws, C)


def window_reverse(windows: torch.Tensor, ws: int, H: int, W: int) -> torch.Tensor:
    """Merge (B*nW, ws, ws, C) windows back to (B, H, W, C)"""
    B = windows.shape[0] // ((H // ws) * (W // ws))
    x = windows.view(B, H // ws, W // ws, ws, ws, -1)
    return x.permute(0, 1, 3, 2, 4, 5).contiguous().view(B, H, W, -1)


def build_attn_mask(H: int, W: int, ws: int, shift: int, device: torch.device) -> torch.Tensor:
    """Mask preventing wrap-around tokens from attending after cyclic shift"""
    img_mask = torch.zeros((1, H, W, 1), device=device)
    h_slices = (slice(0, -ws), slice(-ws, -shift), slice(-shift, None))
    w_slices = (slice(0, -ws), slice(-ws, -shift), slice(-shift, None))
    cnt = 0
    for h in h_slices:
        for w in w_slices:
            img_mask[:, h, w, :] = cnt
            cnt += 1
    mask_win = window_partition(img_mask, ws).view(-1, ws * ws)
    mask = mask_win.unsqueeze(1) - mask_win.unsqueeze(2)
    return mask.masked_fill(mask != 0, -100.0).masked_fill(mask == 0, 0.0)


class ChannelAttention(nn.Module):
    """Squeeze-and-excitation channel weighting"""
    def __init__(self, dim: int, squeeze_factor: int = 16):
        super().__init__()
        self.net = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(dim, dim // squeeze_factor, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(dim // squeeze_factor, dim, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.net(x)


class CAB(nn.Module):
    """Channel Attention Block run in parallel with window attention"""
    def __init__(self, dim: int, compress_ratio: int = 3, squeeze_factor: int = 16):
        super().__init__()
        mid = dim // compress_ratio
        self.net = nn.Sequential(
            nn.Conv2d(dim, mid, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(mid, dim, kernel_size=3, padding=1),
            ChannelAttention(dim, squeeze_factor),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class MLP(nn.Module):
    """Feed-forward network inside transformer blocks"""
    def __init__(self, dim: int, mlp_ratio: float = 2.0):
        super().__init__()
        hidden = int(dim * mlp_ratio)
        self.net = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class WindowAttention(nn.Module):
    """Windowed multi-head self-attention with relative position bias"""
    def __init__(self, dim: int, ws: int, num_heads: int):
        super().__init__()
        self.ws = ws
        self.num_heads = num_heads
        self.scale = (dim // num_heads) ** -0.5

        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)

        self.rel_pos_bias_table = nn.Parameter(torch.zeros((2 * ws - 1) ** 2, num_heads))
        nn.init.trunc_normal_(self.rel_pos_bias_table, std=0.02)

        # Precompute pairwise 2D relative position indices inside ws x ws window
        coords = torch.stack(torch.meshgrid(torch.arange(ws), torch.arange(ws), indexing="ij")).flatten(1)
        rel = (coords[:, :, None] - coords[:, None, :]).permute(1, 2, 0).contiguous()
        rel[:, :, 0] += ws - 1
        rel[:, :, 1] += ws - 1
        rel[:, :, 0] *= 2 * ws - 1
        self.register_buffer("rel_pos_index", rel.sum(-1))

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        B_, N, C = x.shape
        qkv = self.qkv(x).reshape(B_, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)

        attn = (q * self.scale) @ k.transpose(-2, -1)
        bias = self.rel_pos_bias_table[self.rel_pos_index.view(-1)].view(N, N, -1).permute(2, 0, 1)
        attn = attn + bias.unsqueeze(0)

        if mask is not None:
            nW = mask.shape[0]
            attn = attn.view(B_ // nW, nW, self.num_heads, N, N) + mask.to(attn.dtype).unsqueeze(1).unsqueeze(0)
            attn = attn.view(-1, self.num_heads, N, N)

        attn = F.softmax(attn, dim=-1)
        out = (attn @ v).transpose(1, 2).reshape(B_, N, C)
        return self.proj(out)


class HAB(nn.Module):
    """Hybrid Attention Block combining (S)W-MSA and parallel CAB"""
    def __init__(self, dim: int, ws: int, num_heads: int, shift_size: int = 0, mlp_ratio: float = 2.0, cab_scale: float = 0.01):
        super().__init__()
        self.ws = ws
        self.shift_size = shift_size
        self.cab_scale = cab_scale

        self.norm1 = nn.LayerNorm(dim)
        self.attn = WindowAttention(dim, ws, num_heads)
        self.cab = CAB(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = MLP(dim, mlp_ratio)

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        _, H, W, C = x.shape
        shortcut = x
        x_norm = self.norm1(x)

        # Parallel channel attention (conv expects NCHW)
        conv_x = self.cab(x_norm.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)

        # Windowed self-attention (with cyclic shift on odd blocks)
        if self.shift_size > 0:
            shifted = torch.roll(x_norm, shifts=(-self.shift_size, -self.shift_size), dims=(1, 2))
            win = window_partition(shifted, self.ws).view(-1, self.ws * self.ws, C)
            attn_win = self.attn(win, mask=attn_mask).view(-1, self.ws, self.ws, C)
            attn_x = torch.roll(window_reverse(attn_win, self.ws, H, W), shifts=(self.shift_size, self.shift_size), dims=(1, 2))
        else:
            win = window_partition(x_norm, self.ws).view(-1, self.ws * self.ws, C)
            attn_win = self.attn(win, mask=None).view(-1, self.ws, self.ws, C)
            attn_x = window_reverse(attn_win, self.ws, H, W)

        x = shortcut + attn_x + self.cab_scale * conv_x
        return x + self.mlp(self.norm2(x))


class OCAB(nn.Module):
    """Overlapping Cross-Attention Block querying wider overlapping K/V windows"""
    def __init__(self, dim: int, ws: int, num_heads: int, overlap_ratio: float = 0.5, mlp_ratio: float = 2.0):
        super().__init__()
        self.ws = ws
        self.ow = ws + int(ws * overlap_ratio)
        assert (self.ow - ws) % 2 == 0, "ws * overlap_ratio must be even for symmetric overlap"
        self.pad = (self.ow - ws) // 2

        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = MLP(dim, mlp_ratio)

        # Relative position table between ws x ws queries and ow x ow keys
        span = ws + self.ow - 1
        max_dist = ws - 1 + self.pad
        self.rel_pos_bias_table = nn.Parameter(torch.zeros(span * span, num_heads))
        nn.init.trunc_normal_(self.rel_pos_bias_table, std=0.02)

        q_coords = torch.stack(
            torch.meshgrid(torch.arange(ws) + self.pad, torch.arange(ws) + self.pad, indexing="ij")
        ).flatten(1)
        k_coords = torch.stack(
            torch.meshgrid(torch.arange(self.ow), torch.arange(self.ow), indexing="ij")
        ).flatten(1)
        rel = (q_coords[:, :, None] - k_coords[:, None, :]).permute(1, 2, 0).contiguous()
        rel[:, :, 0] += max_dist
        rel[:, :, 1] += max_dist
        rel[:, :, 0] *= span
        self.register_buffer("rel_pos_index", rel.sum(-1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, H, W, C = x.shape
        nW = (H // self.ws) * (W // self.ws)
        shortcut = x
        x_norm = self.norm1(x)

        q, kv = self.qkv(x_norm).split([C, 2 * C], dim=-1)
        q = window_partition(q, self.ws).view(-1, self.ws * self.ws, self.num_heads, self.head_dim).permute(0, 2, 1, 3)

        # Extract overlapping ow x ow K/V patches aligned with each ws x ws Q window
        kv = F.unfold(kv.permute(0, 3, 1, 2), kernel_size=self.ow, stride=self.ws, padding=self.pad)
        kv = kv.view(B, 2, self.num_heads, self.head_dim, self.ow * self.ow, nW).permute(1, 0, 5, 2, 4, 3).contiguous()
        k = kv[0].view(-1, self.num_heads, self.ow * self.ow, self.head_dim)
        v = kv[1].view(-1, self.num_heads, self.ow * self.ow, self.head_dim)

        attn = (q * self.scale) @ k.transpose(-2, -1)
        bias = self.rel_pos_bias_table[self.rel_pos_index.view(-1)].view(
            self.ws * self.ws, self.ow * self.ow, -1
        ).permute(2, 0, 1)
        attn = F.softmax(attn + bias.unsqueeze(0), dim=-1)

        out = (attn @ v).transpose(1, 2).reshape(-1, self.ws, self.ws, C)
        out = self.proj(window_reverse(out, self.ws, H, W))

        x = shortcut + out
        return x + self.mlp(self.norm2(x))


class RHAG(nn.Module):
    """Residual Hybrid Attention Group (HABs + OCAB + residual conv)"""
    def __init__(self, dim: int, depth: int, ws: int, num_heads: int, overlap_ratio: float = 0.5, mlp_ratio: float = 2.0):
        super().__init__()
        self.blocks = nn.ModuleList([
            HAB(dim, ws, num_heads, shift_size=0 if i % 2 == 0 else ws // 2, mlp_ratio=mlp_ratio)
            for i in range(depth)
        ])
        self.ocab = OCAB(dim, ws, num_heads, overlap_ratio=overlap_ratio, mlp_ratio=mlp_ratio)
        self.conv = nn.Conv2d(dim, dim, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        h = x.permute(0, 2, 3, 1)
        for blk in self.blocks:
            h = blk(h, attn_mask)
        h = self.ocab(h)
        return x + self.conv(h.permute(0, 3, 1, 2))


class CompactHAT(nn.Module):
    """Compact Hybrid Attention Transformer for x8 / x16 super-resolution"""
    def __init__(
        self,
        scale: int = 8,
        embed_dim: int = 96,
        depths: tuple[int, ...] = (4, 4, 4, 4),
        num_heads: int = 6,
        window_size: int = 8,
        overlap_ratio: float = 0.5,
        mlp_ratio: float = 2.0,
        upsample_feat: int = 64,
    ):
        super().__init__()
        num_stages = int(math.log2(scale))
        assert 2 ** num_stages == scale, "scale must be a power of 2 (e.g. 8 or 16)"

        self.scale = scale
        self.ws = window_size

        self.conv_first = nn.Conv2d(3, embed_dim, kernel_size=3, padding=1)
        self.groups = nn.ModuleList([
            RHAG(embed_dim, d, window_size, num_heads, overlap_ratio, mlp_ratio)
            for d in depths
        ])
        self.norm = nn.LayerNorm(embed_dim)
        self.conv_after_body = nn.Conv2d(embed_dim, embed_dim, kernel_size=3, padding=1)

        # Progressive 2x PixelShuffle stages (3 for x8, 4 for x16)
        self.conv_before_upsample = nn.Sequential(
            nn.Conv2d(embed_dim, upsample_feat, kernel_size=3, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.upsample = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(upsample_feat, upsample_feat * 4, kernel_size=3, padding=1),
                nn.PixelShuffle(2),
            )
            for _ in range(num_stages)
        ])
        self.conv_last = nn.Conv2d(upsample_feat, 3, kernel_size=3, padding=1)

        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(m: nn.Module):
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.LayerNorm):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor, hr_size: tuple[int, int] | None = None) -> torch.Tensor:
        _, _, H, W = x.shape
        target_size = hr_size if hr_size is not None else (H * self.scale, W * self.scale)

        # Global bicubic skip so network predicts high-frequency residual
        base = F.interpolate(x, size=target_size, mode="bicubic", align_corners=False)

        # [0, 1] -> [-1, 1] internally and pad to multiple of window_size
        x_in = (x - 0.5) * 2.0
        pad_h = (self.ws - H % self.ws) % self.ws
        pad_w = (self.ws - W % self.ws) % self.ws
        if pad_h > 0 or pad_w > 0:
            x_in = F.pad(x_in, (0, pad_w, 0, pad_h), mode="reflect")

        Hp, Wp = x_in.shape[-2:]
        attn_mask = build_attn_mask(Hp, Wp, self.ws, self.ws // 2, x.device)

        f0 = self.conv_first(x_in)
        f = f0
        for grp in self.groups:
            f = grp(f, attn_mask)
        f = self.norm(f.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)

        # Crop back to unpadded LR before PixelShuffle upsampling
        f = (f0 + self.conv_after_body(f))[:, :, :H, :W]

        out = self.conv_before_upsample(f)
        for stage in self.upsample:
            out = stage(out)
        res = self.conv_last(out)

        if res.shape[-2:] != target_size:
            res = F.interpolate(res, size=target_size, mode="bicubic", align_corners=False)

        return base + res