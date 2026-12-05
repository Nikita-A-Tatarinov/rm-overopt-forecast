#!/bin/bash
#SBATCH --job-name=ppo_slow_pilot --gres=gpu:1 --mem=64G --time=3:00:00
#SBATCH --output=logs/%x.out
# Slow PPO pilot from the report (Section 6.4.2): 410M proxy, seed 0, learning rate 4x lower
# (5e-8), 80 updates, gold checkpoint every 2 updates. Needs runs/rm_410m_s0.
source slurm/common.sh
OUT=runs/ppo_slow_pilot_410m_s0
uv run --no-sync python scripts/s06_ppo.py --size 410m --seed 0 --out $OUT \
  --lr 5e-8 --steps 80 --dense_until 80 --dense_every 2
uv run --no-sync python scripts/s03_score.py --samples $OUT/eval_samples.jsonl --kind gold \
  --out $OUT/gold_eval.npy
uv run --no-sync python scripts/s10_show_ppo_curve.py $OUT
