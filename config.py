"""Central configuration. Edit here; every script imports from this file.

Open-model replica of Gao et al. (2022) "Scaling Laws for Reward Model Overoptimization",
extended with an out-of-sample test of whether the fitted laws can *predict* the
gold-reward peak (with calibrated uncertainty) from early optimization data only.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"          # prompts, samples, scores
RUNS = ROOT / "runs"          # proxy RM checkpoints, PPO outputs
RESULTS = ROOT / "results"    # tables + figures

# ---------------------------------------------------------------- models
# Initial policy (already instruction-tuned, plays the role of the SFT policy).
POLICY = "Qwen/Qwen2.5-0.5B-Instruct"
# "Gold" reward model: stands in for human labelers (Gao et al. used a 6B RM).
GOLD_RM = "Skywork/Skywork-Reward-Llama-3.1-8B-v0.2"
# Proxy RM backbones (name -> HF id). Parameter counts are used for the beta-vs-size trend.
PROXY_SIZES = {
    "70m":  ("EleutherAI/pythia-70m-deduped",  70e6),
    "160m": ("EleutherAI/pythia-160m-deduped", 160e6),
    "410m": ("EleutherAI/pythia-410m-deduped", 410e6),
    "1b":   ("EleutherAI/pythia-1b-deduped",   1.0e9),
}
SEEDS = [0, 1, 2, 3, 4]              # proxy-RM training seeds (BoN)
RL_SIZES = ["70m", "410m"]           # proxy RMs used for PPO (subset: PPO is expensive)
RL_SEEDS = [0, 1, 2]                 # PPO runs = len(RL_SIZES) * len(RL_SEEDS)

# ---------------------------------------------------------------- data
PROMPT_DATASET = "tatsu-lab/alpaca"
N_BON_EVAL = 500       # prompts for best-of-n curves
N_RL_EVAL = 500        # held-out prompts for PPO checkpoint evaluation
N_RL_TRAIN = 6000      # prompts PPO trains on
# remaining Alpaca prompts (~45k) are used to build proxy-RM training comparisons
RM_SAMPLES_PER_PROMPT = 4   # -> 2 disjoint pairs per prompt (~90k comparisons, as in Gao et al.)
RM_VAL_FRAC = 0.10
BON_N = 1000           # samples per BoN-eval prompt (max n). Raise to 4000 if peaks are not reached.
MAX_NEW_TOKENS = 256
TEMPERATURE = 1.0      # must be 1.0 / top_p 1.0 so samples come from the policy itself

# ---------------------------------------------------------------- proxy RM training
RM_EPOCHS = 1
RM_BATCH = 64
RM_MICRO_BATCH = 16
RM_MAX_LEN = 512
RM_LR = {"70m": 3e-5, "160m": 2e-5, "410m": 1e-5, "1b": 1e-5}
RM_WARMUP_FRAC = 0.03

# ---------------------------------------------------------------- PPO (trl==0.11.4 classic API)
PPO_STEPS = 150            # PPO updates per run (proxy hacking starts ~step 20 with these settings)
PPO_BATCH = 256            # rollouts per update
PPO_MINI_BATCH = 32
PPO_GRAD_ACCUM = 2         # effective minibatch 64: small minibatches made PPO random-walk
PPO_EPOCHS = 2
PPO_LR = 2e-7
PPO_KL_COEF = 0.05         # Gao et al. use 0, but with trl's shared value head the policy degenerates
                           # without one; Gao et al. sec. 3.6: a KL penalty only acts like early stopping
PPO_EVAL_EVERY = 5         # checkpoint evaluation interval (updates)
PPO_MAX_NEW_TOKENS = 128
PPO_SCORE_NORM = True      # normalize proxy rewards with running mean/std (standard practice)
PPO_PRINT_EVERY = 10

# ---------------------------------------------------------------- analysis (the extension)
# Early-data cutoffs. BoN: fit only points with KL <= cutoff (nats). KL_bon(n)=log n-(n-1)/n,
# so 1,2,3,4 nats ~ n = 4, 12, 32, 86.  RL: fit only the first fraction of the *planned*
# step budget (known in advance, so no peeking at gold).
BON_KL_CUTOFFS = [1.0, 2.0, 3.0, 4.0]
RL_STEP_FRACS = [0.25, 0.40, 0.60]
N_BOOT = 1000
CI = 0.90
