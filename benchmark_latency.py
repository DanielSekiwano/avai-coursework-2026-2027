import csv
import glob
import os
import time
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from models.deep_unfolding import DeepUnfoldingPGD
from models.liif import LIIF
from models.nafnet import NAFNetSR

VAL_LR_DIR = "./data/val/DIV2K_valid_LR_x8"
OUT_CSV = "results/latency_x8.csv"
SCALE = 8
WARMUP_RUNS = 10


def build_models(device):
    pgd = DeepUnfoldingPGD(scale=SCALE, num_stages=8, base_ch=48).to(device).eval()
    liif = LIIF(scale=SCALE, eval_chunk_size=30000).to(device).eval()
    naf = NAFNetSR(scale=SCALE).to(device).eval()

    def run_bicubic(lr):
        h, w = lr.shape[-2] * SCALE, lr.shape[-1] * SCALE
        return F.interpolate(lr, size=(h, w), mode="bicubic", align_corners=False)

    def run_pgd(lr):
        h, w = lr.shape[-2] * SCALE, lr.shape[-1] * SCALE
        return pgd(lr, sigma=0.0, hr_size=(h, w))

    def run_liif(lr):
        h, w = lr.shape[-2] * SCALE, lr.shape[-1] * SCALE
        return liif(lr, out_size=(h, w), sigma=0.0)

    def run_nafnet(lr):
        h, w = lr.shape[-2] * SCALE, lr.shape[-1] * SCALE
        return naf(lr, hr_size=(h, w))

    return {
        "Bicubic":      (None, run_bicubic),
        "Unfolded PGD": (pgd,  run_pgd),
        "LIIF":         (liif, run_liif),
        "NAFNet":       (naf,  run_nafnet),
    }


def load_val_lr_tensors(lr_dir):
    paths = sorted(glob.glob(os.path.join(lr_dir, "*.png")))
    assert len(paths) > 0, f"No PNGs found in {lr_dir}"
    tensors = []
    for p in paths:
        arr = np.asarray(Image.open(p).convert("RGB"), dtype=np.float32) / 255.0
        t = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)
        tensors.append(t)
    print(f"Loaded {len(tensors)} validation LR images from {lr_dir}")
    return tensors


@torch.inference_mode()
def benchmark_one(name, model, forward_fn, lr_tensors, device):
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

    sample = lr_tensors[0].to(device, non_blocking=True)
    for _ in range(WARMUP_RUNS):
        with torch.amp.autocast("cuda", dtype=torch.float16):
            _ = forward_fn(sample).float().clamp(0.0, 1.0)
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)

    times_ms = []
    for t_cpu in lr_tensors:
        lr = t_cpu.to(device, non_blocking=True)
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        with torch.amp.autocast("cuda", dtype=torch.float16):
            _ = forward_fn(lr).float().clamp(0.0, 1.0)
        torch.cuda.synchronize(device)
        t1 = time.perf_counter()
        times_ms.append((t1 - t0) * 1000.0)

    peak_vram_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
    params_m = (
        sum(p.numel() for p in model.parameters()) / 1e6 if model is not None else 0.0
    )

    arr = np.array(times_ms)
    return {
        "method": name,
        "params_M": round(params_m, 2),
        "mean_ms": round(float(arr.mean()), 2),
        "median_ms": round(float(np.median(arr)), 2),
        "std_ms": round(float(arr.std()), 2),
        "peak_vram_MB": round(peak_vram_mb, 1),
    }


def main():
    assert torch.cuda.is_available(), "CUDA GPU required."
    device = torch.device("cuda")
    print(f"GPU: {torch.cuda.get_device_name(device)}")

    lr_tensors = load_val_lr_tensors(VAL_LR_DIR)
    models = build_models(device)

    rows = []
    for name, (model, fn) in models.items():
        print(f"Benchmarking {name} across {len(lr_tensors)} 2K images...", flush=True)
        res = benchmark_one(name, model, fn, lr_tensors, device)
        rows.append(res)
        print(
            f"  {name:14s} | Params: {res['params_M']:5.2f}M | "
            f"Mean: {res['mean_ms']:7.2f} ms (Med: {res['median_ms']:7.2f}, Std: {res['std_ms']:6.2f}) | "
            f"Peak VRAM: {res['peak_vram_MB']:7.1f} MB",
            flush=True,
        )

    os.makedirs(os.path.dirname(OUT_CSV) or ".", exist_ok=True)
    with open(OUT_CSV, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nSaved to {OUT_CSV}")


if __name__ == "__main__":
    main()