# Extreme Single-Image Super-Resolution: A Comparative Study of Deep Unfolding, Implicit Neural Representations, and Activation-Free Networks
Repository hosting the code for the COMSM0160 Advanced Visual AI Coursework.
## Repository layout
```
.
├── models/                  # PyTorch architectures (Unfolded PGD, LIIF, NAFNet)
├── utils/                   # DIV2K patch/full-res dataloader and PSNR/SSIM/LPIPS evaluator
├── experiments/             # Saved config.json and metrics_log.csv for all main runs
├── experiments_perceptual/  # Preliminary L1 + LPIPS-VGG ablation logs (mentioned in conclusion)
├── results/                 # Evaluation CSVs across clean x8, AWGN noise, x16, and latency
├── train.py                 # Unified training & fine-tuning script
├── evaluate.py              # Full-RGB 2K validation & qualitative crop exporter
├── benchmark_latency.py     # 2K FP16 inference latency & peak VRAM benchmark
├── run_task2_2.sh           # Batch evaluation script for noise robustness tests
└── README.md
```
## Environment and Dataset Setup
### Python/PyTorch dependencies
```
torch, torchvision, lpips, numpy, pillow, tqdm, matplotlib
```
### Dataset
Expected under:
```
- ./data/train/DIV2K_train_HR
- ./data/train/DIV2K_train_LR_x8
- ./data/val/DIV2K_valid_LR_x8
- ./data/val/DIV2K_valid_HR
```
## Task Instructions
CLI interfaces for each task are as follows, for `<MODEL>` IN `{unfolding, liif, nafnet}` (`bicubic` available for evaluate.py only), and `<SIGMA>` IN `{0.00, 0.02, 0.05, 0.10}`
### Task 2.1: x8 SR
```bash
# Train from scratch (100 epochs, L1 loss, AdamW, FP16 AMP)
python train.py --model <MODEL> --scale 8 --epochs 100 --batch_size 16 --lr 2e-4 \
    --run_name <MODEL>_x8_clean

# Full-RGB 2K evaluation (omit --weights for --model bicubic)
python evaluate.py --model <MODEL> --scale 8 --weights <CKPT_PATH> \
    --log_csv results/x8_eval.csv --save_visuals
```

### Task 2.2: Impact of Noise
```bash
# Zero-shot evaluation on clean weights (--blind_sigma forces sigma=0 into model)
python evaluate.py --model <MODEL> --scale 8 --noise_level <SIGMA> --blind_sigma \
    --weights <CLEAN_CKPT> --log_csv results/task2_2/<MODEL>_noise_eval.csv

# Noise-range adaptation (25 epochs, sigma ~ U[0, 0.10])
python train.py --model <MODEL> --scale 8 --epochs 25 --noise_max 0.10 \
    --init_weights <CLEAN_CKPT> --run_name <MODEL>_x8_noise_adapted

# Adapted evaluation (passes true sigma; only Unfolded PGD conditions on it)
python evaluate.py --model <MODEL> --scale 8 --noise_level <SIGMA> \
    --weights <NOISE_CKPT> --log_csv results/task2_2/<MODEL>_noise_eval.csv
```
N.B. `run_task2_2.sh` automates this entire sweep.
### Task 2.3: x16 SR
```bash
# Zero-shot x16 evaluation (add --model_scale 8 for NAFNet)
python evaluate.py --model <MODEL> --scale 16 [--model_scale 8] \
    --weights <CLEAN_X8_CKPT> --log_csv results/task2_3/<MODEL>_x16_eval.csv

# x16 adaptation (40 epochs; NAFNet loads x8 trunk strictly=False + new 4th stage)
python train.py --model <MODEL> --scale 16 --epochs 40 \
    --init_weights <CLEAN_X8_CKPT> --run_name <MODEL>_x16_adapted
```

## Benchmark and Ablation
```bash
# 2K FP16 latency & peak VRAM across all 100 DIV2K validation images
python benchmark_latency.py

# Hybrid perceptual loss ablation (L1 + 0.05 LPIPS-VGG)
python train.py --model <MODEL> --scale 8 --epochs 25 --lpips_weight 0.05 \
    --lpips_net vgg --init_weights <CLEAN_CKPT> --save_dir ./experiments_perceptual
```
## Report
See [report.pdf](./report.pdf).
