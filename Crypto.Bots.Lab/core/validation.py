"""Statistics every edge study must use, so no study can grade itself more kindly than another.

  probabilistic_sharpe   P(true SR > benchmark) given n, skew, kurtosis (Bailey & Lopez de Prado 2012)
  expected_max_sharpe    the best SR expected from N useless trials (the 'false strategy' bar)
  deflated_sharpe        PSR against that bar -- the haircut for having tried many variants
  purged_kfold           k-fold CV that drops training labels overlapping the test window,
                         plus an embargo after it (labels that span time leak otherwise)
  stationary_bootstrap   Politis-Romano block bootstrap CI for autocorrelated series
  benjamini_hochberg     false-discovery-rate control across a family of tests
  cluster_t              t-stat on per-cluster means (e.g. one number per date when many
                         coins trade the same market day)
Per-period Sharpe throughout (not annualised).
"""
import math

import numpy as np
from scipy import stats

EULER_GAMMA = 0.5772156649015329


def sharpe(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) < 2 or x.std(ddof=1) == 0:
        return 0.0
    return float(x.mean() / x.std(ddof=1))


def probabilistic_sharpe(x, sr_benchmark=0.0):
    """P(true per-period SR > sr_benchmark). Uses sample skew and (non-excess) kurtosis."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 3:
        return float("nan")
    sr = sharpe(x)
    g3 = float(stats.skew(x))
    g4 = float(stats.kurtosis(x, fisher=False))
    denom = 1 - g3 * sr + (g4 - 1) / 4 * sr ** 2
    if denom <= 0:
        return float("nan")
    return float(stats.norm.cdf((sr - sr_benchmark) * math.sqrt(n - 1) / math.sqrt(denom)))


def expected_max_sharpe(n_trials, sr_variance):
    """E[max SR] over n_trials independent zero-edge strategies whose SR estimates have variance sr_variance."""
    if n_trials <= 1:
        return 0.0
    z1 = stats.norm.ppf(1 - 1 / n_trials)
    z2 = stats.norm.ppf(1 - 1 / (n_trials * math.e))
    return float(math.sqrt(sr_variance) * ((1 - EULER_GAMMA) * z1 + EULER_GAMMA * z2))


def deflated_sharpe(x, n_trials, sr_variance=None):
    """PSR against the expected best of n_trials useless variants. sr_variance defaults to
    the sampling variance of one SR estimate, ~1/(n-1) -- conservative when the trials'
    SRs were not recorded."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if sr_variance is None:
        sr_variance = 1.0 / max(1, len(x) - 1)
    return probabilistic_sharpe(x, expected_max_sharpe(n_trials, sr_variance))


def purged_kfold(t_start, t_end, k=5, embargo_frac=0.01):
    """Yield (train_idx, test_idx). Samples are ordered by t_start; each label spans
    [t_start, t_end]. Training samples whose span overlaps the test block's span are dropped,
    as are those starting within the embargo after it."""
    t_start = np.asarray(t_start)
    t_end = np.asarray(t_end)
    order = np.argsort(t_start, kind="stable")
    n = len(order)
    folds = np.array_split(order, k)
    span = (t_end.max() - t_start.min()) if n else 0
    emb = span * embargo_frac
    for test in folds:
        if len(test) == 0:
            continue
        lo, hi = t_start[test].min(), t_end[test].max()
        overlap = (t_end >= lo) & (t_start <= hi)
        embargoed = (t_start > hi) & (t_start <= hi + emb)
        mask = ~(overlap | embargoed)
        mask[test] = False
        yield np.where(mask)[0], np.sort(test)


def stationary_bootstrap(x, stat=np.mean, mean_block=None, n_boot=2000, alpha=0.05, seed=0):
    """(low, high) percentile CI of stat(x) under the stationary bootstrap."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 5:
        return (float("nan"), float("nan"))
    b = mean_block or max(1.0, n ** (1 / 3))
    p = 1.0 / b
    rng = np.random.default_rng(seed)
    out = np.empty(n_boot)
    for i in range(n_boot):
        idx = np.empty(n, dtype=int)
        idx[0] = rng.integers(n)
        jumps = rng.random(n) < p
        starts = rng.integers(n, size=n)
        for j in range(1, n):
            idx[j] = starts[j] if jumps[j] else (idx[j - 1] + 1) % n
        out[i] = stat(x[idx])
    return (float(np.quantile(out, alpha / 2)), float(np.quantile(out, 1 - alpha / 2)))


def benjamini_hochberg(pvals, q=0.10):
    """Boolean array: which tests are discoveries at false discovery rate q."""
    p = np.asarray(pvals, float)
    n = len(p)
    if n == 0:
        return np.array([], bool)
    order = np.argsort(p)
    ranked = p[order]
    thresh = q * (np.arange(1, n + 1) / n)
    below = np.where(ranked <= thresh)[0]
    keep = np.zeros(n, bool)
    if len(below):
        keep[order[: below.max() + 1]] = True
    return keep


def cluster_t(values, clusters):
    """(mean, t, n_clusters): the t-stat is computed on per-cluster means, so many
    correlated observations on one date count as one."""
    import pandas as pd
    s = pd.Series(np.asarray(values, float)).groupby(np.asarray(clusters)).mean().dropna()
    if len(s) < 2 or s.std(ddof=1) == 0:
        return (float(s.mean()) if len(s) else float("nan"), float("nan"), len(s))
    return float(s.mean()), float(s.mean() / (s.std(ddof=1) / math.sqrt(len(s)))), len(s)


def two_sided_p(t, df):
    return float(2 * stats.t.sf(abs(t), df)) if t == t and df > 0 else float("nan")
