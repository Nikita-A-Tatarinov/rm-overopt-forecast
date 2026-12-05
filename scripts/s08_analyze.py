"""The extension: can the scaling laws predict the gold-reward peak from early data only?

For every run (proxy RM size x seed, for BoN and PPO):
  1. Fit alpha, beta on the FULL curve (replicates Gao et al.) with prompt-bootstrap CIs.
  2. For each early cutoff, fit only on early points, predict the peak d* (and R*), and get a
     90% interval by bootstrapping over evaluation prompts ("within-run" interval: what a
     practitioner with a single run could compute).
  3. Compare with the observed peak of the full curve: coverage, interval width, and regret
     (gold reward lost by stopping at the predicted d* instead of the true peak).
Across seeds:
  4. Leave-one-seed-out (LOSO) intervals: pool the other seeds' early-data bootstrap draws and
     test coverage of the held-out seed's peak (does a seed-aware interval fix under-coverage?).
  5. Seed variance of alpha, beta; is the beta-vs-RM-size trend distinguishable from noise?

  python scripts/s08_analyze.py [--curves results/curves] [--out results]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C
from overopt import bootstrap_prediction, fit, interval, observed_peak, peak, predict, value_at


MIN_GAIN = 0.05  # normalized gold gain below which a run is treated as "never improved"


# ------------------------------------------------------------------ loading
def load_runs(curve_dir):
    runs = []
    for f in sorted(Path(curve_dir).glob("*.npz")):
        z = dict(np.load(f, allow_pickle=True))
        form = "bon" if f.name.startswith("bon_") else "rl"
        r = {"form": form, "size": str(z["size"]), "seed": int(z["seed"]), "params": float(z["params"])}
        if form == "bon":
            r["G"] = z["gold"]                                   # [P, n_points]
            r["K"] = np.broadcast_to(z["kl"], r["G"].shape)      # KL is analytic for BoN
            r["cutoffs"] = [("KL<=%g" % c, z["kl"] <= c) for c in C.BON_KL_CUTOFFS]
        else:
            r["G"], r["K"] = z["gold"], z["kl"]
            steps, planned = z["steps"], int(z["planned_steps"])
            r["cutoffs"] = [("steps<=%d%%" % round(100 * f_), steps <= f_ * planned) for f_ in C.RL_STEP_FRACS]
        r["proxy"] = z["proxy"]
        runs.append(r)
    return runs


def curve(G, K, idx=None):
    """Mean curve over (resampled) prompts. d = sqrt(mean KL) (KL est. clipped at 0)."""
    if idx is not None:
        G, K = G[idx], K[idx]
    return np.sqrt(np.clip(K.mean(0), 0, None)), G.mean(0)


# ------------------------------------------------------------------ per-run analysis
def analyze_run(r, rng):
    G, K, form = r["G"], r["K"], r["form"]
    P = G.shape[0]
    d, R = curve(G, K)
    d_true, R_true, reached = observed_peak(d, R)
    # the observed peak is itself noisy (flat top): bootstrap it over prompts too
    obs = np.array([observed_peak(*curve(G, K, rng.integers(0, P, P)))[0] for _ in range(C.N_BOOT)])
    t_lo, t_hi = interval(obs, C.CI)
    base = {"form": form, "size": r["size"], "seed": r["seed"], "params": r["params"],
            "d_true": d_true, "d_true_lo": t_lo, "d_true_hi": t_hi, "R_true": R_true,
            "peak_reached": reached, "d_max_measured": d[-1]}

    # (1) full-curve fit
    a, b = fit(d, R, form)
    bs_full = bootstrap_prediction(lambda i: curve(G, K, i), P, form, C.N_BOOT, rng)
    full = dict(base, alpha=a, beta=b,
                alpha_lo=interval(bs_full[:, 0], C.CI)[0], alpha_hi=interval(bs_full[:, 0], C.CI)[1],
                beta_lo=interval(bs_full[:, 1], C.CI)[0], beta_hi=interval(bs_full[:, 1], C.CI)[1],
                d_star_fullfit=peak(a, b, form)[0])

    # (2)-(3) early-data prediction
    preds, draws = [], {}
    for name, m in r["cutoffs"]:
        m = np.asarray(m) & (d > 0)
        if m.sum() < 3:
            continue
        a_e, b_e = fit(d[m], R[m], form)
        d_pred, R_pred = peak(a_e, b_e, form)
        bs = bootstrap_prediction(lambda i: tuple(x[m] for x in curve(G, K, i)), P, form, C.N_BOOT, rng)
        lo, hi = interval(bs[:, 2], C.CI)
        R_at_stop = value_at(d_pred, d, R)
        preds.append(dict(base, cutoff=name, n_fit_points=int(m.sum()), d_cut=d[m].max(),
                          alpha=a_e, beta=b_e, d_pred=d_pred, R_pred=R_pred, d_lo=lo, d_hi=hi,
                          frac_no_peak=float(np.mean(~np.isfinite(bs[:, 2]))),
                          covered=bool(lo <= d_true <= hi) if reached else np.nan,
                          # lenient version: predicted interval overlaps the observed peak's own interval
                          overlaps=bool(lo <= t_hi and t_lo <= hi) if reached else np.nan,
                          log_width=np.log(hi / lo) if np.isfinite(hi) and lo > 0 else np.inf,
                          R_at_stop=R_at_stop,
                          # regret is only defined when a peak was observed and gold actually rose
                          # (R_true near 0 = gold never improved; dividing by it is meaningless)
                          regret_frac=(R_true - R_at_stop) / R_true if (reached and R_true > MIN_GAIN) else np.nan))
        draws[name] = bs[:, 2]
    return full, preds, draws


# ------------------------------------------------------------------ across-seed analysis
def loso(pred_df, draws, rng):
    """Leave-one-seed-out pooled intervals per (form, size, cutoff)."""
    rows = []
    for (form, size, cut), grp in pred_df.groupby(["form", "size", "cutoff"]):
        seeds = sorted(grp.seed)
        if len(seeds) < 3:
            continue
        for s in seeds:
            others = [draws[(form, size, o, cut)] for o in seeds if o != s]
            pooled = np.concatenate([rng.choice(x, C.N_BOOT // len(others)) for x in others])
            lo, hi = interval(pooled, C.CI)
            row = grp[grp.seed == s].iloc[0]
            rows.append({"form": form, "size": size, "cutoff": cut, "seed": s, "d_true": row.d_true,
                         "peak_reached": row.peak_reached, "loso_lo": lo, "loso_hi": hi,
                         "loso_covered": bool(lo <= row.d_true <= hi) if row.peak_reached else np.nan})
    return pd.DataFrame(rows)


def beta_trend(full_df, rng, n_boot=2000):
    """Slope of log(beta) vs log(params), CI by resampling seeds within each size."""
    out = []
    for form, df in full_df.groupby("form"):
        df = df[df.beta > 0]
        sizes = sorted(df["size"].unique(), key=lambda s: df[df["size"] == s].params.iloc[0])
        if len(sizes) < 2:
            continue
        x = np.log([df[df["size"] == s].params.iloc[0] for s in sizes])
        per = [np.log(df[df["size"] == s].beta.values) for s in sizes]
        slope = np.polyfit(x, [p.mean() for p in per], 1)[0]
        bs = [np.polyfit(x, [rng.choice(p, len(p)).mean() for p in per], 1)[0] for _ in range(n_boot)]
        lo, hi = interval(np.array(bs), C.CI)
        out.append({"form": form, "slope_logbeta_vs_logparams": slope, "lo": lo, "hi": hi,
                    "excludes_zero": bool(hi < 0 or lo > 0), "n_sizes": len(sizes)})
    return pd.DataFrame(out)


# ------------------------------------------------------------------ figures
def plot_predictions(runs, pred_df, form, cutoff, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rs = [r for r in runs if r["form"] == form]
    sizes = sorted({r["size"] for r in rs}, key=lambda s: [r for r in rs if r["size"] == s][0]["params"])
    if not sizes:
        return
    fig, axes = plt.subplots(1, len(sizes), figsize=(4.2 * len(sizes), 3.6), squeeze=False)
    for ax, size in zip(axes[0], sizes):
        for r in sorted([r for r in rs if r["size"] == size], key=lambda r: r["seed"]):
            d, R = curve(r["G"], r["K"])
            p = pred_df[(pred_df.form == form) & (pred_df["size"] == size) & (pred_df.seed == r["seed"])
                        & (pred_df.cutoff == cutoff)]
            line, = ax.plot(d, R, lw=1.2, alpha=0.8)
            if len(p):
                p = p.iloc[0]
                dd = np.linspace(1e-3, max(d[-1], min(p.d_pred, 3 * d[-1]) if np.isfinite(p.d_pred) else d[-1]), 200)
                ax.plot(dd, predict(dd, p.alpha, p.beta, form), "--", color=line.get_color(), lw=0.9)
                hi = p.d_hi if np.isfinite(p.d_hi) else ax.get_xlim()[1]
                ax.axvspan(p.d_lo, hi, color=line.get_color(), alpha=0.08)
                ax.axvline(p.d_cut, color="grey", lw=0.6, ls=":")
            dt, Rt, reached = observed_peak(d, R)
            ax.plot([dt], [Rt], "o" if reached else "^", color=line.get_color(), ms=6, mec="k")
        dmax = max(curve(r["G"], r["K"])[0][-1] for r in rs if r["size"] == size)
        ax.set_xlim(0, 1.4 * dmax)
        ax.set_title(f"proxy RM {size}")
        ax.set_xlabel("d = sqrt(KL)")
        ax.set_ylim(bottom=min(-0.1, ax.get_ylim()[0]))
    axes[0][0].set_ylabel("gold reward (normalized)")
    fig.suptitle(f"{form.upper()}: fit on early data ({cutoff}, dotted line) → predicted peak band vs observed peak (●)",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_summary(pred_df, loso_df, full_df, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 4, figsize=(18, 3.9))
    # coverage
    ax = axes[0]
    cov = pred_df.dropna(subset=["covered"]).groupby(["form", "cutoff"], sort=False).covered.mean()
    ovl = pred_df.dropna(subset=["overlaps"]).groupby(["form", "cutoff"], sort=False).overlaps.mean()
    lcov = loso_df.dropna(subset=["loso_covered"]).groupby(["form", "cutoff"]).loso_covered.mean() \
        if len(loso_df) else pd.Series(dtype=float)
    labels = list(cov.index)
    x = np.arange(len(labels))
    ax.bar(x - 0.27, cov.values, 0.27, label="within-run: covers observed peak")
    ax.bar(x, [ovl.get(l, np.nan) for l in labels], 0.27, label="within-run: overlaps peak's own CI")
    if len(lcov):
        ax.bar(x + 0.27, [lcov.get(l, np.nan) for l in labels], 0.27, label="leave-one-seed-out")
    ax.axhline(C.CI, color="k", ls="--", lw=0.8)
    ax.set_xticks(x, [f"{f}\n{c}" for f, c in labels], fontsize=7, rotation=30)
    ax.set_ylim(0, 1.05); ax.set_ylabel("coverage"); ax.legend(fontsize=6, loc="lower left")
    ax.set_title(f"Do {int(C.CI*100)}% intervals cover the true peak?", fontsize=10)
    # regret, one panel per form
    for ax, form in zip(axes[1:3], ["bon", "rl"]):
        sub = pred_df[pred_df.form == form]
        for size, g in sub.groupby("size"):
            m = g.groupby("cutoff", sort=False).regret_frac.median()
            ax.plot(range(len(m)), m.values, "o-", label=size)
            ax.set_xticks(range(len(m)), m.index, fontsize=8)
        ax.axhline(0, color="k", lw=0.6)
        ax.set_ylabel("median regret (share of peak gain lost)")
        ax.set_title(f"{form.upper()}: cost of stopping at predicted peak", fontsize=10)
        if len(sub):
            ax.legend(fontsize=7, title="proxy RM", title_fontsize=7)
    ax = axes[3]
    # beta vs size
    for form, g in full_df[full_df.beta > 0].groupby("form"):
        ax.scatter(g.params, g.beta, s=14, label=form, alpha=0.7)
        mean = g.groupby("params").beta.apply(lambda b: np.exp(np.log(b).mean()))
        ax.plot(mean.index, mean.values, "-", lw=1)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("proxy RM parameters"); ax.set_ylabel("beta (full-curve fit)")
    ax.set_title("beta vs RM size, one point per seed"); ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--curves", default=str(C.RESULTS / "curves"))
    ap.add_argument("--out", default=str(C.RESULTS))
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    runs = load_runs(args.curves)
    assert runs, f"no curves found in {args.curves}"
    fulls, preds, draws = [], [], {}
    for r in runs:
        f, p, dr = analyze_run(r, rng)
        fulls.append(f); preds.extend(p)
        for k, v in dr.items():
            draws[(r["form"], r["size"], r["seed"], k)] = v
        print(f"{r['form']} {r['size']} s{r['seed']}: alpha={f['alpha']:.3f} beta={f['beta']:.3f} "
              f"d_true={f['d_true']:.2f} reached={f['peak_reached']}")
    full_df, pred_df = pd.DataFrame(fulls), pd.DataFrame(preds)
    loso_df = loso(pred_df, draws, rng)
    trend_df = beta_trend(full_df, rng)

    seed_var = full_df.groupby(["form", "size"]).agg(
        n_seeds=("seed", "count"), alpha_mean=("alpha", "mean"), alpha_sd=("alpha", "std"),
        beta_mean=("beta", "mean"), beta_sd=("beta", "std"), d_true_mean=("d_true", "mean"),
        d_true_sd=("d_true", "std"), peaks_reached=("peak_reached", "sum")).reset_index()
    seed_var["beta_cv"] = seed_var.beta_sd / seed_var.beta_mean

    summary = pred_df.groupby(["form", "size", "cutoff"], sort=False).agg(
        n_runs=("seed", "count"), n_peak_reached=("peak_reached", "sum"),
        coverage=("covered", "mean"), overlap=("overlaps", "mean"), median_log_width=("log_width", "median"),
        median_regret=("regret_frac", "median"), worst_regret=("regret_frac", "max"),
        frac_no_peak_predicted=("frac_no_peak", "mean")).reset_index()
    if len(loso_df):
        summary = summary.merge(loso_df.groupby(["form", "size", "cutoff"]).loso_covered.mean()
                                .rename("loso_coverage").reset_index(), how="left")

    full_df.to_csv(out / "full_fits.csv", index=False)
    pred_df.to_csv(out / "early_predictions.csv", index=False)
    loso_df.to_csv(out / "loso_intervals.csv", index=False)
    seed_var.to_csv(out / "seed_variance.csv", index=False)
    trend_df.to_csv(out / "beta_trend.csv", index=False)
    summary.to_csv(out / "summary.csv", index=False)

    for form, cuts in (("bon", C.BON_KL_CUTOFFS), ("rl", C.RL_STEP_FRACS)):
        sub = pred_df[pred_df.form == form] if len(pred_df) else pred_df
        if len(sub):
            mid = sub.cutoff.unique()[min(1, sub.cutoff.nunique() - 1)]
            plot_predictions(runs, pred_df, form, mid, out / f"fig_{form}_prediction.png")
    plot_summary(pred_df, loso_df, full_df, out / "fig_summary.png")

    with open(out / "summary.md", "w") as f:
        f.write("# Early-data peak prediction: summary\n\n")
        f.write(f"Intervals are {int(C.CI*100)}%. coverage = share of runs whose observed peak lies in the "
                "within-run interval (runs whose peak was not reached are excluded). regret = fraction of "
                "the peak gold gain lost by stopping at the predicted peak.\n\n")
        f.write(summary.to_markdown(index=False, floatfmt=".3f") + "\n\n## Seed variance (full-curve fits)\n\n")
        f.write(seed_var.to_markdown(index=False, floatfmt=".3f") + "\n\n## beta vs RM size\n\n")
        f.write(trend_df.to_markdown(index=False, floatfmt=".3f") + "\n")
    print("\n", summary.to_string(index=False))
    print("\n", trend_df.to_string(index=False))


if __name__ == "__main__":
    main()
