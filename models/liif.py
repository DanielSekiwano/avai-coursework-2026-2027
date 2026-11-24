import torch # pyright: ignore[reportMissingImports]
import torch.nn as nn # pyright: ignore[reportMissingImports]
import torch.nn.functional as F # pyright: ignore[reportMissingImports]


def make_coord(shape, ranges=None, flatten=True, device=None):
    """Helper that generates noramlised (y, x) pixel-centre coordinates in [-1, 1]^2"""
    coord_seqs = []
    for i, n in enumerate(shape):
        v0, v1 = (-1.0, 1.0) if ranges is None else ranges[i]
        r = (v1 - v0) / (2.0 * n)
        seq = v0 + r + (2.0 * r) * torch.arange(n, dtype=torch.float32, device=device)
        coord_seqs.append(seq)
    ret = torch.stack(torch.meshgrid(*coord_seqs, indexing="ij"), dim=-1)
    if flatten:
        ret = ret.view(-1, ret.shape[-1])
    return ret

def sample_hr_coords(hr, num_samples=2304):
    """
    Samples random HR coordinates, raw cell sizes, and target RGBs for each image

    Args:
        hr: Tensor of shape (B, 3, H_hr, W_hr) in [0, 1].
        num_samples: Number of HR pixels to sample per image (None = all pixels).

    Returns:
        coord:  (B, N, 2) continuous (y, x) coordinates in [-1, 1], float32
        cell:   (B, N, 2) target pixel size (2 / H_hr, 2 / W_hr), float32
        gt_rgb: (B, N, 3) ground-truth RGB at each sampled coordinate
    """

    B, C, H, W = hr.shape
    device = hr.device
    full_coord = make_coord((H, W), flatten=True, device=device)
    hr_flat = hr.permute(0, 2, 3, 1).reshape(B, H * W, C)

    if num_samples is None or num_samples >= H * W:
        coord = full_coord.unsqueeze(0).expand(B, -1, -1)
        gt_rgb = hr_flat
    else:
        idx = torch.randint(0, H * W, (B, num_samples), device=device)
        coord = full_coord[idx]
        gt_rgb = torch.gather(hr_flat, 1, idx.unsqueeze(-1).expand(-1, -1, C))

    cell = torch.empty_like(coord)
    cell[:, :, 0] = 2.0 / H
    cell[:, :, 1] = 2.0 / W

    return coord, cell, gt_rgb


class ResBlock(nn.Module):

    def __init__(self, n_feats=64, res_scale=1.0):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(n_feats, n_feats, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(n_feats, n_feats, kernel_size=3, padding=1),
        )
        self.res_scale = res_scale

    def forward(self, x):
        return x + self.body(x) * self.res_scale


class EDSREncoder(nn.Module):
    """ESDR-baseline feature extractor (no upsampling head)"""

    def __init__(self, in_channels=3, n_resblocks=16, n_feats=64, res_scale=1.0):
        super().__init__()
        self.head = nn.Conv2d(in_channels, n_feats, kernel_size=3, padding=1)
        self.body = nn.Sequential(
            *[ResBlock(n_feats, res_scale) for _ in range(n_resblocks)],
            nn.Conv2d(n_feats, n_feats, kernel_size=3, padding=1)
        )
        self.out_dim = n_feats

    def forward(self, x):
        # [0, 1] -> [-1, 1] internally
        x = (x - 0.5) * 2.0
        h = self.head(x)
        return h + self.body(h)


class MLPDecoder(nn.Module):
    """Shared coordinate-conditioned 5-layer ReLU MLP"""
    def __init__(self, in_dim, out_dim=3, hidden_dims=(256, 256, 256, 256)):
        super().__init__()
        layers = []
        last_dim = in_dim
        for h in hidden_dims:
            layers.append(nn.Linear(last_dim, h))
            layers.append(nn.ReLU(inplace=True))
            last_dim = h    
        layers.append(nn.Linear(last_dim, out_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        shape = x.shape[:-1]
        out = self.net(x.reshape(-1, x.shape[-1]))
        return out.view(*shape, -1)


class LIIF(nn.Module):
    """Local Implicit Image Function with residual learning"""

    def __init__(
            self,
            scale=8,
            n_resblocks=16,
            n_feats=64,
            mlp_hidden=(256, 256, 256, 256),
            feat_unfold=True,
            local_ensemble=True,
            cell_decode=True,
            eval_chunk_size=30000
    ):
        super().__init__()
        self.scale = scale
        self.feat_unfold = feat_unfold
        self.local_ensemble = local_ensemble
        self.cell_decode = cell_decode
        self.eval_chunk_size = eval_chunk_size

        self.encoder = EDSREncoder(
            in_channels=3, n_resblocks=n_resblocks, n_feats=n_feats
        )


        # 8 surrounding cells are concatenated to current
        imnet_in_dim = self.encoder.out_dim * (9 if self.feat_unfold else 1)
        imnet_in_dim += 2

        if self.cell_decode:
            imnet_in_dim += 2
        
        self.imnet = MLPDecoder(
            in_dim=imnet_in_dim, out_dim=3, hidden_dims=mlp_hidden
        )

    def gen_feat(self, lr):
        feat = self.encoder(lr)
        if self.feat_unfold:
            B, C, H, W = feat.shape
            feat = F.unfold(feat, kernel_size=3, padding=1).view(B, C * 9, H, W)
        return feat

    def query_rgb(self, lr_f, feat_f, feat_coord, coord, cell):
        """
        Query continuous coordinates against precomputed LR feature grid

        Args:
            lr_f:       (B, 3, H_lr, W_lr) float32 LR image
            feat_f:     (B, C_eff, H_lr, W_lr) float32 unfolded feature map
            feat_coord: (B, 2, H_lr, W_lr) float32 LR pixel-centre coordinates
            coord:      (B, N, 2) target HR coordinates in [-1, 1], (y, x) order
            cell:       (B, N, 2) raw HR pixel sizes (2 / H_hr, 2 / W_hr)

        Returns:
            (B, N, 3) predicted RGB values
        """

        B, _, H_lr, W_lr = feat_f.shape
        device = feat_f.device

        with torch.amp.autocast(device_type=device.type, enabled=False):
            coord_f = coord.float()
            cell_f = cell.float()

            base_rgb = F.grid_sample(
                lr_f,
                coord_f.flip(-1).unsqueeze(1),
                mode='bicubic',
                align_corners=False,
                padding_mode="border"
            )[:, :, 0, :].permute(0, 2, 1) # (B, N, 3)

        if self.local_ensemble:
            vy_lst, vx_lst, eps_shift = [-1, 1], [-1, 1], 1e-6
        else:
            vy_lst, vx_lst, eps_shift = [0], [0], 0.0

        ry, rx = 1.0 / H_lr, 1.0 / W_lr

        mlp_outs = []
        areas = []

        for vy in vy_lst:
            for vx in vx_lst:
                with torch.amp.autocast(device_type=device.type, enabled=False):
                    coord_ = coord_f.clone()
                    coord_[:, :, 0] += vy * ry + eps_shift
                    coord_[:, :, 1] += vx * rx + eps_shift
                    coord_.clamp_(-1.0 + 1e-6, 1.0 - 1e-6)

                    grid_xy = coord_.flip(-1).unsqueeze(1) # (B, 1, N, 2)
                    
                    q_feat = F.grid_sample(
                        feat_f,
                        grid_xy,
                        mode="nearest",
                        padding_mode="border",
                        align_corners=False,
                    )[:, :, 0, :].permute(0, 2, 1) # (B, N, C_eff)

                    q_coord = F.grid_sample(
                        feat_coord,
                        grid_xy,
                        mode="nearest",
                        padding_mode="border",
                        align_corners=False,
                    )[:, :, 0, :].permute(0, 2, 1) # (B, N, 2)

                    # Convert offsets from [-1, 1] to LR pixel units
                    rel_coord = coord_f - q_coord
                    rel_coord[:, :, 0] *= H_lr
                    rel_coord[:, :, 1] *= W_lr

                    areas.append(torch.abs(rel_coord[:, :, 0] * rel_coord[:, :, 1]) + 1e-9)

                    inp_list = [q_feat, rel_coord]

                    if self.cell_decode:
                        # Cvt cell size to LR pixels
                        rel_cell = cell_f.clone()
                        rel_cell[:, :, 0] *= H_lr
                        rel_cell[:, :, 1] *= W_lr
                        inp_list.append(rel_cell)

                    inp = torch.cat(inp_list, dim=-1)

                mlp_outs.append(self.imnet(inp))

        with torch.amp.autocast(device_type=device.type, enabled=False):
            tot_area = torch.stack(areas).sum(dim=0) # (B, N)
            if self.local_ensemble:
                # Assign each corner the area of its diagonally opposite rectangle
                areas[0], areas[3] = areas[3], areas[0]
                areas[1], areas[2] = areas[2], areas[1]

            res_rgb = 0.0
            for pred, area in zip(mlp_outs, areas):
                res_rgb = res_rgb + pred.float() * (area / tot_area).unsqueeze(-1)

            return base_rgb + res_rgb

    def forward(self, lr, coord=None, cell=None, scale=None, out_size=None, sigma=None):
        """
        Fast training mode -> (B, N, 3)
        Full-image mode for validation (omit coord) -> (B, 3, H_hr, W_hr)
        """

        feat = self.gen_feat(lr)
        B, _, H_lr, W_lr = feat.shape

        # Precomputed once per image in FP32
        lr_f = lr.float()
        feat_f = feat.float()
        feat_coord = (
            make_coord((H_lr, W_lr), flatten=False, device=lr.device)
            .permute(2, 0, 1)
            .unsqueeze(0)
            .expand(B, 2, H_lr, W_lr)
        )

        if coord is not None:
            assert cell is not None, "Must provide cell alongside coord"
            return self.query_rgb(lr_f, feat_f, feat_coord, coord, cell)

        if out_size is not None:
            H_hr, W_hr = out_size
        else:
            s = self.scale if scale is None else scale
            H_hr, W_hr = int(round(H_lr * s)), int(round(W_lr * s))

        full_coord = make_coord((H_hr, W_hr), flatten=True, device=lr.device)
        full_coord = full_coord.unsqueeze(0).expand(B, -1, -1)
        full_cell = torch.empty_like(full_coord)
        full_cell[:, :, 0] = 2.0 / H_hr
        full_cell[:, :, 1] = 2.0 / W_hr

        n_pts = H_hr * W_hr
        if self.eval_chunk_size is None or n_pts <= self.eval_chunk_size:
            pred = self.query_rgb(lr_f, feat_f, feat_coord, full_coord, full_cell)
        else:
            chunks = []
            for i in range(0, n_pts, self.eval_chunk_size):
                chunks.append(
                    self.query_rgb(
                        lr_f,
                        feat_f,
                        feat_coord,
                        full_coord[:, i : i + self.eval_chunk_size, :],
                        full_cell[:, i : i + self.eval_chunk_size, :],
                    )
                )
            pred = torch.cat(chunks, dim=1)

        return pred.view(B, H_hr, W_hr, 3).permute(0, 3, 1, 2).contiguous()