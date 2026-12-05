#!/usr/bin/env bash
# Full pipeline on one GPU machine, stage by stage (roughly 30-40 GPU-hours on one H200).
# On a SLURM cluster, run steps 1-4 here and submit slurm/submit_all.sh for the rest instead.
set -euo pipefail
cd "$(dirname "$0")"
SIZES="70m 160m 410m 1b"; SEEDS="0 1 2 3 4"
RL_SIZES="70m 410m"; RL_SEEDS="0 1 2"

# 1. prompts
uv run --no-sync python scripts/s01_prepare_prompts.py

# 2. sample from the initial policy (vLLM)
uv run --no-project --python 3.11 --with vllm python scripts/s02_sample.py --split rm_train
uv run --no-project --python 3.11 --with vllm python scripts/s02_sample.py --split bon_eval

# 3. gold scores (8B RM; shard across GPUs with --shard/--nshards for speed)
uv run --no-sync python scripts/s03_score.py --samples data/samples_rm_train.jsonl --kind gold --out data/gold_rm_train.npy
uv run --no-sync python scripts/s03_score.py --samples data/samples_bon_eval.jsonl --kind gold --out data/gold_bon_eval.npy

# 4. gold-labeled comparisons
uv run --no-sync python scripts/s04_make_comparisons.py

# 5. proxy RMs (size x seed), then score the BoN samples with each
for s in $SIZES; do for k in $SEEDS; do
  uv run --no-sync python scripts/s05_train_proxy_rm.py --size $s --seed $k
  uv run --no-sync python scripts/s03_score.py --samples data/samples_bon_eval.jsonl --kind proxy \
         --model runs/rm_${s}_s${k} --out runs/rm_${s}_s${k}/proxy_bon_eval.npy
done; done

# 6. PPO (subset), then gold-score its checkpoint evaluations
for s in $RL_SIZES; do for k in $RL_SEEDS; do
  uv run --no-sync python scripts/s06_ppo.py --size $s --seed $k
  uv run --no-sync python scripts/s03_score.py --samples runs/ppo_${s}_s${k}/eval_samples.jsonl --kind gold \
         --out runs/ppo_${s}_s${k}/gold_eval.npy
done; done

# 7-9. curves, the extension's analysis, report figures (CPU, minutes)
uv run --no-sync python scripts/s07_build_curves.py
uv run --no-sync python scripts/s08_analyze.py
uv run --no-sync python scripts/s09_report_figures.py
