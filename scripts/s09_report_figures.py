"""Publication figures for the report (static PNG + PDF).

  python scripts/s09_report_figures.py --curves results/curves --results results --out results/report_figs

Reads the per-run curves (s07) and the analysis tables (s08). Best-of-n is the forecasting
test; PPO is shown descriptively (its KL is not monotone in training steps once the KL
penalty engages, so the functional form cannot be fit along a run).
"""
import argparse
import glob
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ---- palette (validated): ordinal blue ramp for RM size, categorical for metric identity
SIZES = ["70m", "160m", "410m", "1b"]
SIZE_LABEL = {"70m": "70M", "160m": "160M", "410m": "410M", "1b": "1B"}
SIZE_COLOR = {"70m": "#6aabf1", "160m": "#257de0", "410m": "#1b64be", "1b": "#0e3d7e"}
CAT = ["#257de0", "#f47230", "#00b894"]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9.5, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.axisbelow": True, "lines.linewidth": 1.6, "legend.frameon": False,
    "savefig.dpi": 300, "savefig.bbox": "tight", "font.family": "DejaVu Sans",
})


def kl_bon(n):
    return np.log(n) - (n - 1) / n


def save(fig, out, name):
    for ext in ("png", "pdf"):
        fig.savefig(out / f"{name}.{ext}")
    plt.close(fig)


def load(curves, prefix):
    runs = {}
    for f in sorted(glob.glob(str(Path(curves) / f"{prefix}_*.npz"))):
        z = dict(np.load(f, allow_pickle=True))
        runs[(str(z["size"]), int(z["seed"]))] = z
    return runs


def add_n_axis(ax):
    """Secondary top axis labelling d = sqrt(KL_bon(n)) with n."""
    ns = np.array([1, 4, 16, 64, 1000])
    top = ax.secondary_xaxis("top", functions=(lambda d: d, lambda d: d))
    top.set_xticks(np.sqrt(kl_bon(ns)))
    top.set_xticklabels([str(n) for n in ns])
    top.tick_params(colors=INK2, labelsize=7)
    top.set_xlabel("n (best-of-n)", color=INK2, fontsize=8)
    top.spines["top"].set_visible(False)


# --------------------------------------------------------------------------- figures
def fig_bon_curves(bon, full, acc, out):
    fig, axes = plt.subplots(1, 4, figsize=(7.2, 2.7), sharey=True)
    for ax, s in zip(axes, SIZES):
        for (size, seed), z in sorted(bon.items()):
            if size != s:
                continue
            d, g = np.sqrt(z["kl"]), z["gold"].mean(0)
            ax.plot(d, g, color=SIZE_COLOR[s], lw=1.3, alpha=0.9)
            row = full[(full["size"] == s) & (full.seed == seed)].iloc[0]
            mk = "o" if row.peak_reached else "^"
            ax.plot(row.d_true, row.R_true, mk, ms=5, color=SIZE_COLOR[s], mec="white", mew=1.0, zorder=3)
        a = acc.get(s)
        ax.set_title(f"{SIZE_LABEL[s]} proxy RM\n(val. acc. {a:.0f}%)" if a else f"{SIZE_LABEL[s]} proxy RM",
                     fontsize=8.5)
        ax.set_xlabel("d = √KL")
        ax.set_xlim(0, 2.5)
        add_n_axis(ax)
    axes[0].set_ylabel("gold reward (normalized)")
    axes[0].set_ylim(-0.02, 0.92)
    fig.text(0.5, -0.06, "One line per seed (5 per size).  ●  observed peak     ▲  no peak within n ≤ 1,000",
             ha="center", color=INK2, fontsize=8)
    fig.tight_layout(w_pad=0.6)
    save(fig, out, "fig_bon_curves")


def fig_example(bon, early, out, size="70m", seed=0, cutoff="KL<=3"):
    z = bon[(size, seed)]
    d, g = np.sqrt(z["kl"]), z["gold"].mean(0)
    p = early[(early["size"] == size) & (early.seed == seed) & (early.cutoff == cutoff)].iloc[0]
    xmax = 2.75
    fig, ax = plt.subplots(figsize=(4.4, 2.9))
    ax.axvspan(0, p.d_cut, color="#cce3fd", alpha=0.6, lw=0)
    ax.axvspan(p.d_lo, min(p.d_hi, xmax), color="#f47230", alpha=0.13, lw=0)
    dd = np.linspace(0, xmax, 200)
    ax.plot(dd, dd * (p.alpha - p.beta * dd), "--", color="#f47230", lw=1.4)
    ax.plot(d, g, color=SIZE_COLOR["160m"], lw=1.8)
    ax.axvline(p.d_pred, color="#f47230", lw=1.0)
    ax.plot(p.d_true, p.R_true, "o", ms=6, color=SIZE_COLOR["160m"], mec="white", mew=1.0, zorder=4)
    gp = np.interp(p.d_pred, d, g)
    ax.plot(p.d_pred, gp, "o", ms=6, color="#f47230", mec="white", mew=1.0, zorder=4)
    ymax = 0.5
    ax.text(p.d_cut / 2, 0.02, f"fit only on this\nearly data (KL ≤ 3)", ha="center", va="bottom", fontsize=7.5, color=INK2)
    ax.text((p.d_lo + min(p.d_hi, xmax)) / 2, 0.02, "90% interval\nof predicted peak", ha="center", va="bottom",
            fontsize=7.5, color="#b4501a")
    ax.annotate("gold reward\n(measured)", (1.2, np.interp(1.2, d, g)), (0.55, 0.40), fontsize=7.5, color=INK,
                arrowprops=dict(arrowstyle="-", color=INK2, lw=0.7))
    ax.annotate("early fit,\nextrapolated", (2.45, 2.45 * (p.alpha - p.beta * 2.45)), (2.2, 0.46), fontsize=7.5,
                color="#b4501a", ha="center", arrowprops=dict(arrowstyle="-", color="#b4501a", lw=0.7))
    ax.annotate("observed\npeak", (p.d_true, p.R_true), (p.d_true - 0.55, 0.245), fontsize=7.5, ha="center",
                arrowprops=dict(arrowstyle="-", color=INK2, lw=0.7))
    ax.annotate(f"predicted peak\n(regret {100 * p.regret_frac:.0f}%)", (p.d_pred, gp), (p.d_pred + 0.4, 0.245),
                fontsize=7.5, ha="center", arrowprops=dict(arrowstyle="-", color=INK2, lw=0.7))
    ax.set_xlim(0, xmax)
    ax.set_ylim(0, ymax)
    ax.set_xlabel("d = √KL")
    ax.set_ylabel("gold reward (normalized)")
    ax.set_title(f"Best-of-n, {SIZE_LABEL[size]} proxy RM, seed {seed}", loc="left", fontsize=8.5, color=INK2)
    fig.tight_layout()
    save(fig, out, "fig_method_example")


def fig_quality(early, loso, out):
    e = early[(early.form == "bon") & early.peak_reached].copy()
    cuts = ["KL<=1", "KL<=2", "KL<=3", "KL<=4"]
    labels = ["≤1\n(n≤4)", "≤2\n(n≤12)", "≤3\n(n≤32)", "≤4\n(n≤86)"]
    x = np.arange(len(cuts))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.0, 2.6))
    # regret: every run as a dot, median as a line
    rng = np.random.default_rng(0)
    for i, c in enumerate(cuts):
        r = 100 * e[e.cutoff == c].regret_frac.dropna().values
        a1.plot(i + rng.uniform(-0.12, 0.12, len(r)), r, "o", ms=3.2, color="#84b9f3", mec="none")
    med = [100 * e[e.cutoff == c].regret_frac.median() for c in cuts]
    a1.plot(x, med, "-o", color=CAT[0], ms=4.5, mec="white", mew=0.8)
    for i, m in enumerate(med):
        a1.text(i + 0.14, m + 1.6, f"{m:.1f}%", va="bottom", fontsize=7.5, color=INK)
    a1.set_xticks(x, labels)
    a1.set_xlabel("data used for the fit: KL cutoff (nats)")
    a1.set_ylabel("regret (% of peak gain lost)")
    a1.set_title("Cost of stopping at the predicted peak", loc="left")
    a1.set_ylim(-1, 30)
    # coverage
    series = [
        ("strict", e.groupby("cutoff").covered.mean(), CAT[0]),
        ("overlap", e.groupby("cutoff").overlaps.mean(), CAT[1]),
        ("leave-one-seed-out", loso[(loso.form == "bon") & loso.peak_reached].groupby("cutoff").loso_covered.mean(), CAT[2]),
    ]
    a2.hlines(90, -0.3, 3.2, color=INK2, lw=0.8, ls=(0, (3, 2)))
    a2.text(3.35, 90, "nominal 90%", va="center", fontsize=7.5, color=INK2)
    for name, sr, col in series:
        y = [100 * sr.get(c, np.nan) for c in cuts]
        a2.plot(x, y, "-o", color=col, ms=4.5, mec="white", mew=0.8)
        a2.text(3.35, y[-1] + (4 if name == "overlap" else -4 if name == "strict" else 0), name,
                va="center", fontsize=7.5, color=INK)
    a2.set_xticks(x, labels)
    a2.set_xlim(-0.3, 4.6)
    a2.set_ylim(0, 105)
    a2.set_xlabel("data used for the fit: KL cutoff (nats)")
    a2.set_ylabel("coverage of observed peak (%)")
    a2.set_title("Do 90% intervals contain the true peak?", loc="left")
    fig.text(0.5, -0.04, "12 best-of-n runs whose peak was observed (70M, 160M, 410M proxy RMs). "
             "At KL ≤ 1 intervals are often unbounded, so coverage there is trivial.",
             ha="center", fontsize=7.5, color=INK2)
    fig.tight_layout(w_pad=2.0)
    save(fig, out, "fig_prediction_quality")


def fig_alpha_beta(full, out):
    f = full[full.form == "bon"]
    fig, axes = plt.subplots(1, 2, figsize=(6.2, 2.3))
    for ax, col, name in zip(axes, ["alpha", "beta"], ["α (initial gain)", "β (downturn)"]):
        for s in SIZES:
            v = f[f["size"] == s][col].values
            p = f[f["size"] == s].params.iloc[0]
            jit = p * np.exp(np.linspace(-0.06, 0.06, len(v)))
            ax.plot(jit, v, "o", ms=4, color=SIZE_COLOR[s], mec="white", mew=0.6)
        m = f.groupby("params")[col].mean()
        ax.plot(m.index, m.values, "-", color=INK2, lw=1.0, zorder=0)
        ax.set_xscale("log")
        ax.set_xticks([70e6, 160e6, 410e6, 1e9], ["70M", "160M", "410M", "1B"])
        ax.minorticks_off()
        ax.set_xlabel("proxy RM parameters")
        ax.set_title(name, loc="left")
        ax.set_ylim(0, None)
    fig.text(0.5, -0.05, "Full-curve fits, best-of-n; one dot per seed, line = mean.", ha="center",
             fontsize=7.5, color=INK2)
    fig.tight_layout(w_pad=2.0)
    save(fig, out, "fig_alpha_beta")


def fig_rl(rl, out):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.0, 2.5), sharex=True)
    for (size, seed), z in sorted(rl.items()):
        st, K, G = z["steps"], z["kl"].mean(0), z["gold"].mean(0)
        bad = np.where(K < 0)[0]
        stop = bad[0] if len(bad) else len(st)
        unstable = len(bad) > 0
        kw = dict(color=SIZE_COLOR[size], lw=1.1 if unstable else 1.6, ls=":" if unstable else "-")
        a1.plot(st[:stop], K[:stop], **kw)
        a2.plot(st[:stop], G[:stop], **kw)
    a1.set_ylabel("KL from initial policy (nats)")
    a1.set_title("KL rises, then the penalty pulls it back", loc="left")
    a2.axhline(0, color=INK2, lw=0.8)
    a2.set_ylabel("gold reward (normalized)")
    a2.set_title("Gold reward: small early gain (410M) then loss", loc="left")
    for ax in (a1, a2):
        ax.set_xlabel("PPO update")
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color=SIZE_COLOR["70m"], lw=1.6), Line2D([], [], color=SIZE_COLOR["410m"], lw=1.6),
         Line2D([], [], color=INK2, lw=1.1, ls=":")]
    fig.legend(h, ["70M proxy RM", "410M proxy RM", "unstable run (cut where its KL estimate fails)"],
               fontsize=7.5, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.08))
    fig.tight_layout(w_pad=2.0)
    save(fig, out, "fig_ppo")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--curves", default="results/curves")
    ap.add_argument("--results", default="results")
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--out", default="results/report_figs")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    bon, rl = load(a.curves, "bon"), load(a.curves, "rl")
    full = pd.read_csv(Path(a.results) / "full_fits.csv")
    early = pd.read_csv(Path(a.results) / "early_predictions.csv")
    loso = pd.read_csv(Path(a.results) / "loso_intervals.csv")
    acc = {}
    for p in glob.glob(str(Path(a.runs) / "rm_*" / "metrics.json")):
        m = json.load(open(p)); acc.setdefault(m["size"], []).append(100 * m["val_acc"])
    acc = {k: np.mean(v) for k, v in acc.items()}
    fig_bon_curves(bon, full[full.form == "bon"], acc, out)
    fig_example(bon, early[early.form == "bon"], out)
    fig_quality(early, loso, out)
    fig_alpha_beta(full, out)
    fig_rl(rl, out)
    print("wrote", sorted(p.name for p in out.glob("*.png")))


if __name__ == "__main__":
    main()
