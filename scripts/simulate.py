"""Simulated curves in the exact format s07 writes, for testing the analysis without GPUs.

BoN: each sample has true quality x and an exploitable feature z. gold = x - g*relu(z)^2,
proxy = x + a*z + noise. Selecting on proxy first raises gold (via x), then lowers it (via z):
the rise-then-fall shape. Bigger "RMs" get smaller a (less exploitable); seeds jitter a,
mimicking RM-training variance. Raw scores go through the real BoN estimator.
RL: per-prompt gold/KL drawn around d(alpha - beta log d) with seed-jittered alpha, beta.

  python scripts/simulate.py --out results_sim/curves && python scripts/s08_analyze.py \
      --curves results_sim/curves --out results_sim
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C
from overopt import bon_curves, kl_bon, n_grid

SIZES = {"70m": 0.9, "160m": 0.75, "410m": 0.6, "1b": 0.5}  # exploitability a per size


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--P", type=int, default=300)
    ap.add_argument("--N", type=int, default=1000)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--seed_jitter", type=float, default=0.15)
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    P, N = args.P, args.N
    x = rng.normal(size=(P, N)) + rng.normal(size=(P, 1))  # prompt offsets
    z = rng.normal(size=(P, N))
    gold = x - 0.6 * np.maximum(z, 0) ** 2
    gold = (gold - gold.mean()) / gold.std()
    ns = n_grid(N)
    for size, a0 in SIZES.items():
        for s in range(args.seeds):
            r = np.random.default_rng(100 * s + len(size))
            a = a0 * (1 + args.seed_jitter * r.normal())
            proxy = x + a * z + 0.6 * r.normal(size=(P, N))
            proxy = (proxy - proxy.mean()) / proxy.std()
            pc, gc = bon_curves(proxy, gold, ns)
            np.savez(out / f"bon_{size}_s{s}.npz", ns=ns, kl=kl_bon(ns), gold=gc, proxy=pc, size=size,
                     seed=s, params=C.PROXY_SIZES[size][1], val_loss=np.nan, val_acc=np.nan)

    steps = np.arange(0, 1501, 50)
    for size, (a0, b0) in {"70m": (0.9, 0.55), "410m": (0.8, 0.35)}.items():
        for s in range(3):
            r = np.random.default_rng(1000 + 10 * s + len(size))
            al, be = a0 * (1 + 0.1 * r.normal()), b0 * (1 + args.seed_jitter * r.normal())
            klc = (steps / 120.0) ** 2 * 0.6
            K = klc[None] * r.gamma(2.0, 0.5, size=(500, len(steps)))
            d = np.sqrt(klc)
            mean = np.where(d > 0, d * (al - be * np.log(np.where(d > 0, d, 1))), 0)
            G = mean[None] + r.normal(size=(500, len(steps)))
            G -= G[:, 0].mean()
            np.savez(out / f"rl_{size}_s{s}.npz", steps=steps, kl=K, gold=G, proxy=G, size=size, seed=s,
                     params=C.PROXY_SIZES[size][1], planned_steps=1500)
    print("wrote simulated curves to", out)


if __name__ == "__main__":
    main()
