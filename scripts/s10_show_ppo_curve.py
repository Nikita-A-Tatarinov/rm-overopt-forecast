"""Print one PPO run's curve: mean KL, gold and proxy reward at every checkpoint.

  python scripts/s10_show_ppo_curve.py runs/ppoA_pilot_410m_s0

Gold is normalized to the step-0 policy (0 = no change, units of its std). Needs
eval_samples.jsonl and gold_eval.npy in the run directory.
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np


def main():
    run = Path(sys.argv[1])
    rows = [json.loads(l) for l in open(run / "eval_samples.jsonl")]
    gold = np.load(run / "gold_eval.npy")
    by = defaultdict(lambda: {"kl": [], "gold": [], "proxy": [], "len": []})
    for r, g in zip(rows, gold):
        b = by[r["step"]]
        b["kl"].append(r["kl"]); b["gold"].append(g); b["proxy"].append(r["proxy"]); b["len"].append(len(r["response"]))
    steps = sorted(by)
    g0 = np.array(by[steps[0]]["gold"])
    mu, sd = g0.mean(), g0.std()
    se = sd / np.sqrt(len(g0))
    print(f"{'update':>6} {'KL':>7} {'gold':>7} {'proxy':>7} {'chars':>6}")
    best = (-np.inf, None)
    for s in steps:
        b = by[s]
        g = (np.mean(b["gold"]) - mu) / sd
        best = max(best, (g, s))
        print(f"{s:>6} {np.mean(b['kl']):>7.2f} {g:>+7.3f} {np.mean(b['proxy']):>7.2f} {np.mean(b['len']):>6.0f}")
    kl = np.array([np.mean(by[s]["kl"]) for s in steps])
    kmax = int(np.argmax(kl))
    n_rising = sum(1 for s in steps if s <= best[1])
    print(f"\nbest gold {best[0]:+.3f} at update {best[1]} (KL {np.mean(by[best[1]]['kl']):.1f}); "
          f"{n_rising} checkpoints up to and including it")
    print(f"KL peaks at update {steps[kmax]} ({kl[kmax]:.1f} nats)")
    print(f"noise level: one checkpoint's gold mean has std error ~{se / sd:.3f} (normalized units)")


if __name__ == "__main__":
    main()
