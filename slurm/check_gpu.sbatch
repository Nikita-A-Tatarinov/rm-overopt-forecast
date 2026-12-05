#!/bin/bash
#SBATCH --job-name=check_gpu --gres=gpu:1 --mem=16G --time=0:10:00
#SBATCH --output=logs/%x.out
# 1-minute sanity check: GPU visible, uv environment works, model cache location.
source slurm/common.sh
nvidia-smi --query-gpu=name,memory.total --format=csv
uv run --no-sync python -c "import torch, os; print('cuda', torch.cuda.is_available()); print('HF_HOME', os.environ['HF_HOME'])"
