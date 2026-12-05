# Predicting Reward-Model Overoptimization Before It Happens

Code for our extension of Gao, Schulman & Hilton,
[*Scaling Laws for Reward Model Overoptimization*](https://arxiv.org/abs/2210.10760) (ICML 2023).

Gao et al. show that, as a policy is optimized against a proxy reward model, the "gold" reward
first rises and then falls, following simple functional forms in d = √KL:

- best-of-n: `R(d) = d (α − β d)`, peak at `d* = α / 2β`
- RL: `R(d) = d (α − β log d)`, peak at `d* = exp(α/β − 1)`

They fit these forms after the fact. **We test whether they can forecast the peak from early
data only**: fit on the beginning of a run, predict where gold reward will peak (with a
bootstrap interval), and compare with the peak that actually happens.

## Main results

On an open-model replica of the paper's synthetic setup (Qwen2.5-0.5B-Instruct policy,
Skywork-Reward-Llama-3.1-8B gold RM, Pythia 70M–1B proxy RMs, 5 seeds each):

- **Best-of-n point forecasts are useful.** Fit on data up to KL = 3 nats (best-of-32),
  stopping at the forecast loses a median 3% of the achievable gold gain (at worst 15%).
- **They are systematically late.** In 11 of 12 runs the forecast comes after the true peak,
  because early fits underestimate the downturn coefficient β.
- **Their uncertainty is overconfident.** 90% bootstrap intervals contain the true peak in only
  42–75% of runs, even when pooled across seeds.
- **PPO reproduces overoptimization but could not test forecasting.** Gold reward falls while
  proxy reward rises and policies collapse to 3–11-token answers. With the KL penalty needed for
  stability, KL rises and then falls during training, and a slower pilot gave no gold gain.

Tables are in [`results/summary.md`](results/summary.md); figures in
[`results/report_figs/`](results/report_figs/).

## Repository layout

```
config.py                  all settings: models, sizes, seeds, PPO hyperparameters, cutoffs
common.py                  IO, prompt formatting, reward-model scoring
overopt.py                 best-of-n estimator, fits, peak prediction, bootstrap (numpy only)
scripts/
  s01_prepare_prompts.py   split Alpaca prompts into disjoint sets
  s02_sample.py            sample responses from the policy (vLLM)
  s03_score.py             score responses with the gold RM or a proxy RM
  s04_make_comparisons.py  build gold-labeled comparisons for proxy-RM training
  s05_train_proxy_rm.py    train one proxy RM (size x seed)
  s06_ppo.py               PPO against one proxy RM, with gold checkpoints
  s07_build_curves.py      raw scores -> per-run optimization curves
  s08_analyze.py           the forecasting test: early fits, intervals, coverage, regret
  s09_report_figures.py    the report's figures
  s10_show_ppo_curve.py    print one PPO run's KL / gold curve
  simulate.py              simulated curves, to test the analysis without GPUs
slurm/                     SLURM jobs (submit_all.sh chains them)
run_all.sh                 the whole pipeline on one GPU machine
results/                   our outputs: curves for every run, tables, figures
runs/rm_*/metrics.json     validation accuracy of each proxy RM we trained
```

## Setup with uv

Requirements: Linux, an NVIDIA GPU (see [Hardware](#hardware)), and about 20 GB of disk for
model downloads.

1. **Install uv** (once):

   ```bash
   curl -LsSf https://astral.sh/uv/install.sh | sh
   ```

2. **Clone the repo and create the environment.** `uv sync` installs the exact versions in
   `uv.lock` into `.venv/`:

   ```bash
   git clone https://github.com/Nikita-A-Tatarinov/rm-overopt-forecast.git rm-overopt-forecast
   cd rm-overopt-forecast
   uv sync
   ```

3. **Check that PyTorch sees your GPU** (on a GPU machine):

   ```bash
   uv run python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
   ```

   This should print `True`. The lock file installs a PyTorch build for CUDA 13, which needs a
   recent NVIDIA driver (`nvidia-smi` shows the highest CUDA version yours supports). If it
   prints `False`, install a build that matches your driver, e.g. for CUDA 12.6:
   `uv add torch --index https://download.pytorch.org/whl/cu126`.

4. **Choose where models are downloaded.** The 8B gold RM alone is about 16 GB:

   ```bash
   export HF_HOME=/path/with/space/hf_cache     # add to ~/.bashrc to keep it
   ```

**vLLM is not in the main environment.** It needs newer `transformers` than the pinned `trl`
version allows. The sampling step therefore runs it in a separate, temporary environment that
uv builds automatically on first use:

```bash
uv run --no-project --python 3.11 --with vllm python scripts/s02_sample.py --split bon_eval
```

All scripts are run from the repo root with `uv run python scripts/...`.

## Quick check without a GPU

Rerun our analysis and figures from the per-run curves included in `results/curves/`. This
needs only a few small packages, not the GPU stack:

```bash
uv run --no-project --with numpy,scipy,pandas,matplotlib,tabulate python scripts/s08_analyze.py
uv run --no-project --with numpy,scipy,pandas,matplotlib,tabulate python scripts/s09_report_figures.py
```

This rewrites `results/` with the same numbers as in the report. To test the analysis on
simulated data instead:

```bash
uv run --no-project --with numpy,scipy,pandas,matplotlib,tabulate python scripts/simulate.py --out results_sim/curves
uv run --no-project --with numpy,scipy,pandas,matplotlib,tabulate python scripts/s08_analyze.py --curves results_sim/curves --out results_sim
```

## Reproducing the experiments

All settings are in `config.py`. **Start with a smoke test** to catch version or memory
problems cheaply. In `config.py`, set `N_BON_EVAL = 20`, `BON_N = 64`, `PPO_STEPS = 20`,
`PPO_EVAL_EVERY = 10`, `SEEDS = [0]`, `RL_SIZES = ["70m"]` and `RL_SEEDS = [0]`, and in
`run_all.sh` set `SIZES="70m"; SEEDS="0"` and `RL_SIZES="70m"; RL_SEEDS="0"`. Then run
`bash run_all.sh`. It takes about an hour, mostly preparing the RM-training data.

### On one GPU machine

```bash
bash run_all.sh 2>&1 | tee run_all.log
```

This runs every stage in order. Expect roughly 17 hours on one H200.

### On a SLURM cluster

Set your cluster's account (and queue/partition if it needs them) once; `sbatch` reads these
variables itself:

```bash
export SBATCH_ACCOUNT=<your account>
export SBATCH_QOS=<your QOS>                  # if your cluster uses one
export SBATCH_PARTITION=<your GPU partition>  # e.g. gpu-h200, or several: gpu-h200,gpu-h100
export HF_HOME=/path/with/space/hf_cache
```

Check that a job can see a GPU (takes a minute; output in `logs/check_gpu.out`):

```bash
sbatch slurm/check_gpu.sbatch
```

Then submit the whole experiment as one dependency chain:

```bash
bash slurm/submit_all.sh
squeue -u $USER        # PD = waiting, R = running
```

| Job | Does | GPU-hours on H200 (ours) |
|---|---|---|
| `prepare_data` | Splits prompts, samples and gold-labels RM-training data (s01–s04) | ~0.7 |
| `sample_bon` | 500 prompts × 1,000 responses for best-of-n | 0.8 |
| `gold_bon` (4 tasks) | Gold-scores those responses | 2.5 |
| `proxy_rm` (20 tasks) | Trains 4 sizes × 5 seeds of proxy RMs, each scores the responses | 7.3 |
| `ppo` (6 tasks) | PPO with 70M and 410M proxies × 3 seeds | 5.9 |
| `analyze` (CPU) | Curves, the forecasting analysis, figures | minutes |

The slow PPO pilot from the report (Section 6.4.2) is separate:
`sbatch slurm/ppo_slow_pilot.sbatch` (after the proxy RMs exist).

## Outputs

`scripts/s08_analyze.py` and `s09_report_figures.py` write to `results/`:

| File | Contents |
|---|---|
| `summary.md`, `summary.csv` | Coverage, interval width and regret per method × RM size × cutoff |
| `early_predictions.csv` | Every early-data forecast, one row per run × cutoff |
| `full_fits.csv`, `seed_variance.csv`, `beta_trend.csv` | Full-curve fits, their spread across seeds, β vs. RM size |
| `loso_intervals.csv` | Leave-one-seed-out intervals |
| `curves/*.npz` | Per-prompt gold/proxy/KL curves for every run (input to s08) |
| `report_figs/` | The report's figures (PNG and PDF) |
| `fig_*.png` | Diagnostic figures from s08 |

## Hardware

| Stage | GPU memory |
|---|---|
| Sampling, proxy RMs up to 410M | 24 GB is enough |
| Gold scoring (8B RM), 1B proxy RM | 24 GB tight, 40 GB comfortable |
| PPO | 40 GB minimum, 80 GB comfortable |

We used NVIDIA H200s (141 GB). The analysis itself runs on a CPU.

## Notes and known issues

- **Pinned versions.** `trl==0.11.4` is required: `s06_ppo.py` uses the classic
  `PPOTrainer.step` API, removed after 0.11. That pins `transformers==4.44.2`, which needs
  NumPy < 2, which in turn pins `pyarrow<18` and `datasets<3.2`. Don't upgrade these.
- **PPO deviates from the paper.** We use a KL penalty of 0.05, reward normalization, 256
  rollouts per update and learning rate 2×10⁻⁷. Without these, PPO drifted to random text; see
  the report's Appendix B. Even so, 2 of 6 runs became numerically unstable.
- **Reward models** read their score at the last non-padding token (`common.last_token_reward`),
  not via Hugging Face's pad-token heuristic, which picks the wrong token for Llama-3 chat
  templates.
- **Best-of-n budget.** With n ≤ 1,000, the 1B proxy RMs never reach their peak; raise `BON_N`
  to study larger RMs.

## Citation

If you use this code, please cite the original paper:

```bibtex
@inproceedings{gao2023scaling,
  title     = {Scaling Laws for Reward Model Overoptimization},
  author    = {Gao, Leo and Schulman, John and Hilton, Jacob},
  booktitle = {Proceedings of the 40th International Conference on Machine Learning},
  series    = {Proceedings of Machine Learning Research},
  volume    = {202},
  pages     = {10835--10866},
  year      = {2023}
}
```

Authors: Sarang Deshpande, Nikita Tatarinov, Michael Waltuch (Team 31, Georgia Institute of Technology).
