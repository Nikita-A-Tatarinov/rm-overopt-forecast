#!/bin/bash
#SBATCH --job-name=prepare_data --gres=gpu:1 --mem=64G --time=4:00:00
#SBATCH --output=logs/%x.out
# Stage 1: split prompts, sample 4 responses per RM-training prompt, gold-label them,
# and build the proxy-RM training comparisons (scripts s01-s04).
source slurm/common.sh
uv run --no-sync python scripts/s01_prepare_prompts.py
uv run --no-project --python 3.11 --with vllm python scripts/s02_sample.py --split rm_train
uv run --no-sync python scripts/s03_score.py --samples data/samples_rm_train.jsonl --kind gold \
  --out data/gold_rm_train.npy
uv run --no-sync python scripts/s04_make_comparisons.py
