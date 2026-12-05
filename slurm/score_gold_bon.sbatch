#!/bin/bash
#SBATCH --job-name=gold_bon --array=0-3 --gres=gpu:1 --mem=64G --time=4:00:00
#SBATCH --output=logs/%x_%a.out
# Gold-score the best-of-n samples in 4 shards (merged by analyze.sbatch).
source slurm/common.sh
uv run --no-sync python scripts/s03_score.py --samples data/samples_bon_eval.jsonl --kind gold \
  --out data/gold_bon_eval.npy --shard $SLURM_ARRAY_TASK_ID --nshards 4
