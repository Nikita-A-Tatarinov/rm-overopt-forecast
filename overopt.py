"""Core math (numpy only, no GPU): BoN estimator, functional-form fits, peak prediction,
bootstrap intervals. Imported by the analysis script and unit-tested on simulated data.

Notation (Gao et al.): d = sqrt(KL(pi || pi_init)); gold reward R recentered so R(0) = 0.
  BoN:  R(d) = d (alpha - beta d)        peak d* = alpha / (2 beta),       R* = alpha^2 / (4 beta)
  RL:   R(d) = d (alpha - beta log d)    peak d* = exp(alpha / beta - 1),  R* = beta d*
Both forms are linear in (alpha, beta), so fits are closed-form least squares.
"""
import numpy as np
from scipy.special import gammaln


# ------------------------------------------------------------------ best-of-n
def kl_bon(n):
    n = np.asarray(n, dtype=float)
    return np.log(n) - (n - 1) / n


def n_grid(N, points=80):
    return np.unique(np.round(np.logspace(0, np.log10(N), points)).astype(int))


def bon_weights(N, ns):
    """W[g, i]: probability that the i-th smallest (by proxy) of N samples is the max of a
    random size-n subset -> unbiased BoN estimator (Nakano et al. 2021, App. I)."""
    i = np.arange(1, N + 1)
    W = np.zeros((len(ns), N))
    for g, n in enumerate(ns):
        m = i >= n
        logw = (gammaln(i[m]) - gammaln(n) - gammaln(i[m] - n + 1)
                - (gammaln(N + 1) - gammaln(n + 1) - gammaln(N - n + 1)))
        W[g, m] = np.exp(logw)
    return W


def bon_curves(proxy, gold, ns):
    """proxy, gold: [P, N] scores of N samples per prompt. Returns per-prompt expected
    (proxy, gold) of the best-of-n sample for each n in ns: arrays [P, len(ns)]."""
    P, N = proxy.shape
    order = np.argsort(proxy, axis=1)
    ps = np.take_along_axis(proxy, order, 1)
    gs = np.take_along_axis(gold, order, 1)
    W = bon_weights(N, ns)
    return ps @ W.T, gs @ W.T


# ------------------------------------------------------------------ fits & peaks
def fit(d, R, form):
    """Least-squares (alpha, beta) for R = alpha*d - beta*g(d), g = d^2 (bon) or d log d (rl)."""
    d, R = np.asarray(d, float), np.asarray(R, float)
    m = d > 0
    d, R = d[m], R[m]
    g = d ** 2 if form == "bon" else d * np.log(d)
    X = np.stack([d, -g], 1)
    (a, b), *_ = np.linalg.lstsq(X, R, rcond=None)
    return a, b


def predict(d, alpha, beta, form):
    d = np.asarray(d, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        if form == "bon":
            return d * (alpha - beta * d)
        return np.where(d > 0, d * (alpha - beta * np.log(np.where(d > 0, d, 1))), 0.0)


def peak(alpha, beta, form):
    """Predicted (d*, R*). Returns (inf, nan) when the fit predicts no downturn (beta <= 0)."""
    if beta <= 0 or alpha <= 0:
        return np.inf, np.nan
    if form == "bon":
        return alpha / (2 * beta), alpha ** 2 / (4 * beta)
    ex = alpha / beta - 1
    if ex > 50:
        return np.inf, np.nan
    ds = np.exp(ex)
    return ds, beta * ds


def observed_peak(d, R):
    """Empirical peak of a measured curve. `reached` is False if the max is at the last point
    (the downturn was never observed, so the true peak is censored)."""
    k = int(np.nanargmax(R))
    reached = k < len(R) - 1
    dk = d[k]
    if 0 < k < len(R) - 1:
        # refine with a local parabola through the neighbouring points (reduces grid noise)
        lo, hi = max(0, k - 2), min(len(R), k + 3)
        c2, c1, _ = np.polyfit(d[lo:hi], R[lo:hi], 2)
        if c2 < 0:
            v = -c1 / (2 * c2)
            if d[k - 1] <= v <= d[k + 1]:
                dk = v
    return dk, R[k], reached


def value_at(d_query, d, R):
    """Gold reward you'd actually get stopping at d_query (interpolated on the measured curve;
    clipped to the measured range: you cannot stop past the planned budget)."""
    return float(np.interp(np.clip(d_query, d[0], d[-1]), d, R))


# ------------------------------------------------------------------ bootstrap
def bootstrap_prediction(curve_fn, P, form, n_boot, rng):
    """curve_fn(idx) -> (d_fit, R_fit) for a prompt resample idx. Returns arrays of
    (alpha, beta, d*, R*) over bootstrap replicates."""
    out = np.empty((n_boot, 4))
    for b in range(n_boot):
        idx = rng.integers(0, P, P)
        d, R = curve_fn(idx)
        a, be = fit(d, R, form)
        ds, rs = peak(a, be, form)
        out[b] = a, be, ds, rs
    return out


def interval(x, ci):
    """Percentile interval; inf (no predicted peak) is kept so the upper bound can be inf."""
    xs = np.sort(np.asarray(x, float))
    n = len(xs)
    lo = xs[int(np.floor((1 - ci) / 2 * (n - 1)))]
    hi = xs[int(np.ceil((1 + ci) / 2 * (n - 1)))]
    return lo, hi
