#!/bin/bash
#SBATCH --job-name=sample_bon --gres=gpu:1 --mem=64G --time=3:00:00
#SBATCH --output=logs/%x.out
# Best-of-n samples: 500 prompts x 1000 responses (vLLM, in its own temporary uv environment).
source slurm/common.sh
uv run --no-project --python 3.11 --with vllm python scripts/s02_sample.py --split bon_eval
