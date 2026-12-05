#!/bin/bash
#SBATCH --job-name=ppo --array=0-5 --gres=gpu:1 --mem=64G --time=6:00:00
#SBATCH --output=logs/%x_%a.out
# 2 proxy sizes x 3 seeds. Needs runs/rm_{size}_s{seed} from proxy_rms.sbatch.
# Needs ~40-80 GB of GPU memory (H100/H200/A100-80GB class).
source slurm/common.sh
SIZES=(70m 410m)
S=${SIZES[$((SLURM_ARRAY_TASK_ID / 3))]}; K=$((SLURM_ARRAY_TASK_ID % 3))
uv run --no-sync python scripts/s06_ppo.py --size $S --seed $K
uv run --no-sync python scripts/s03_score.py --samples runs/ppo_${S}_s${K}/eval_samples.jsonl --kind gold \
  --out runs/ppo_${S}_s${K}/gold_eval.npy
