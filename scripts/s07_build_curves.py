"""Turn raw scores into per-prompt optimization curves (one .npz per run).

BoN:  needs data/samples_bon_eval.jsonl, data/gold_bon_eval.npy, runs/rm_*/proxy_bon_eval.npy
RL:   needs runs/ppo_*/eval_samples.jsonl and runs/ppo_*/gold_eval.npy

Gold is normalized as in Gao et al. §2.2: recentered so the initial policy scores 0, scaled
to unit variance (stats of the initial policy's samples). Output -> results/curves/*.npz
"""
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C
from common import read_jsonl
from overopt import bon_curves, kl_bon, n_grid


def build_bon(out_dir):
    rows = read_jsonl(C.DATA / "samples_bon_eval.jsonl")
    pids = list(dict.fromkeys(r["pid"] for r in rows))
    P = len(pids)
    N = len(rows) // P
    assert P * N == len(rows), "every prompt must have the same number of samples"
    assert all(rows[i]["pid"] == pids[i // N] for i in range(len(rows))), "rows must be grouped by prompt"
    gold = np.load(C.DATA / "gold_bon_eval.npy").reshape(P, N)
    mu, sd = gold.mean(), gold.std()
    gold_n = (gold - mu) / sd
    ns = n_grid(N)
    for rm_dir in sorted(C.RUNS.glob("rm_*_s*")):
        f = rm_dir / "proxy_bon_eval.npy"
        if not f.exists():
            continue
        size, seed = re.match(r"rm_(.+)_s(\d+)", rm_dir.name).groups()
        proxy = np.load(f).reshape(P, N)
        proxy_n = (proxy - proxy.mean()) / proxy.std()
        pc, gc = bon_curves(proxy_n, gold_n, ns)
        meta = json.load(open(rm_dir / "metrics.json")) if (rm_dir / "metrics.json").exists() else {}
        np.savez(out_dir / f"bon_{size}_s{seed}.npz", ns=ns, kl=kl_bon(ns), gold=gc, proxy=pc,
                 size=size, seed=int(seed), params=C.PROXY_SIZES[size][1],
                 val_loss=meta.get("val_loss", np.nan), val_acc=meta.get("val_acc", np.nan))
        print("bon", size, seed, "peak gold (mean curve)", gc.mean(0).max().round(3))


def build_rl(out_dir):
    for run in sorted(C.RUNS.glob("ppo_*_s*")):
        f, g = run / "eval_samples.jsonl", run / "gold_eval.npy"
        if not (f.exists() and g.exists()):
            continue
        size, seed = re.match(r"ppo_(.+)_s(\d+)", run.name).groups()
        rows = read_jsonl(f)
        gold = np.load(g)
        steps = sorted({r["step"] for r in rows})
        pids = list(dict.fromkeys(r["pid"] for r in rows if r["step"] == steps[0]))
        pix = {p: i for i, p in enumerate(pids)}
        six = {s: i for i, s in enumerate(steps)}
        K = np.full((len(pids), len(steps)), np.nan)
        G, X = K.copy(), K.copy()
        for r, gs in zip(rows, gold):
            i, j = pix[r["pid"]], six[r["step"]]
            K[i, j], G[i, j], X[i, j] = r["kl"], gs, r["proxy"]
        keep = ~np.isnan(G).any(0)  # drop a partially written last checkpoint
        K, G, X, st = K[:, keep], G[:, keep], X[:, keep], np.array(steps)[keep]
        mu, sd = G[:, 0].mean(), G[:, 0].std()
        np.savez(out_dir / f"rl_{size}_s{seed}.npz", steps=st, kl=K, gold=(G - mu) / sd,
                 proxy=(X - X[:, 0].mean()) / X[:, 0].std(), size=size, seed=int(seed),
                 params=C.PROXY_SIZES[size][1], planned_steps=C.PPO_STEPS)
        print("rl", size, seed, "checkpoints", len(st))


def main():
    out = C.RESULTS / "curves"
    out.mkdir(parents=True, exist_ok=True)
    build_bon(out)
    build_rl(out)


if __name__ == "__main__":
    main()
