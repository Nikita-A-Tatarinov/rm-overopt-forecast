#!/bin/bash
#SBATCH --job-name=analyze --cpus-per-task=8 --mem=64G --time=2:00:00
#SBATCH --output=logs/%x.out
# CPU only: merge gold-score shards, build curves, run the analysis, make the report figures.
source slurm/common.sh
uv run --no-sync python scripts/s03_score.py --samples data/samples_bon_eval.jsonl --kind gold \
  --out data/gold_bon_eval.npy --nshards 4 --merge
uv run --no-sync python scripts/s07_build_curves.py
uv run --no-sync python scripts/s08_analyze.py
uv run --no-sync python scripts/s09_report_figures.py
