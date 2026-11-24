#!/usr/bin/env bash
set -euo pipefail

MODEL="${1:?Usage: bash run_task2_2.sh <unfolding|liif>}"
NOISE_LEVELS=(0.00 0.02 0.05 0.10)

CLEAN_W="experiments/${MODEL}_x8_clean/checkpoints/scale8_noise0.0_best_psnr.pth"
ADAPT_W="experiments/${MODEL}_x8_noise_adapted/checkpoints/scale8_noisemax0.10_best_psnr.pth"
CSV="results/task2_2/${MODEL}_noise_eval.csv"

eval_sweep() {
    local tag="$1"
    local weights="$2"
    local extra_flag="${3:-}"
    for s in "${NOISE_LEVELS[@]}"; do
        python -u evaluate.py \
            --model "$MODEL" \
            --weights "$weights" \
            --tag "$tag" \
            --noise_level "$s" \
            --save_visuals \
            --output_dir results/task2_2 \
            --log_csv "$CSV" \
            $extra_flag
    done
}

# Classical bicubic baseline (runs once on Machine 1 alongside unfolding)
if [ "$MODEL" = "unfolding" ]; then
    for s in "${NOISE_LEVELS[@]}"; do
        python -u evaluate.py \
            --model bicubic \
            --tag bicubic \
            --noise_level "$s" \
            --save_visuals \
            --output_dir results/task2_2 \
            --log_csv results/task2_2/bicubic_noise_eval.csv
    done
fi

# 1. Zero-shot sweep on clean weights (4 evals)
BLIND_FLAG=""
[ "$MODEL" = "unfolding" ] && BLIND_FLAG="--blind_sigma"
eval_sweep "${MODEL}_clean" "$CLEAN_W" "$BLIND_FLAG"

# 2. Multi-noise fine-tuning (25 epochs, sigma ~ U[0, 0.10])
python -u train.py \
    --model "$MODEL" \
    --run_name "${MODEL}_x8_noise_adapted" \
    --init_weights "$CLEAN_W" \
    --scale 8 \
    --epochs 25 \
    --batch_size 16 \
    --lr 1e-4 \
    --noise_max 0.10 \
    --val_noise 0.05 \
    --val_every 5

# 3. Adapted sweep on fine-tuned weights (4 evals)
eval_sweep "${MODEL}_adapted" "$ADAPT_W"
