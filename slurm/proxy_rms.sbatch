#!/bin/bash
#SBATCH --job-name=proxy_rm --array=0-19 --gres=gpu:1 --mem=48G --time=6:00:00
#SBATCH --output=logs/%x_%a.out
# 4 sizes x 5 seeds: train a proxy RM, then score the best-of-n samples with it.
source slurm/common.sh
SIZES=(70m 160m 410m 1b)
S=${SIZES[$((SLURM_ARRAY_TASK_ID / 5))]}; K=$((SLURM_ARRAY_TASK_ID % 5))
uv run --no-sync python scripts/s05_train_proxy_rm.py --size $S --seed $K
uv run --no-sync python scripts/s03_score.py --samples data/samples_bon_eval.jsonl --kind proxy \
  --model runs/rm_${S}_s${K} --out runs/rm_${S}_s${K}/proxy_bon_eval.npy
