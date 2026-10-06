"""
================================================================
Monte Carlo Robustness Testing — trade-list significance testing
================================================================
2026-09-11: ported the CONCEPT (not the code -- Jesse is Python but this
suite has its own log formats/conventions) from researching how Jesse
(github.com/jesse-ai/jesse) validates a strategy's real edge. Confirmed
this suite had NO equivalent anywhere (16_backtesting.py has calc_metrics/
trade_stats -- Sharpe, max-DD, win-rate, profit-factor -- but nothing
that asks "could this same trade list have looked this good by chance
alone"). Real gap: this exact session made at least two small-sample
calls without it --
  - Scout's TRAILING_GRACE_HOURS change, justified off n=4 real listings
    (PONS/USELESS/CASHCAT/GRAM)
  - macro_events.py's FOMC dampener, justified off n=5 meetings (see
    project_2026_fomc_calendar memory's own "too small a sample to trust
    as a hard directional bet" caveat)
Both were flagged as "small sample" in the moment with no actual number
behind that caveat. This gives that number.

Two independent tests, same shape Jesse's docs describe (methodology
re-derived from public docs, not copied -- Jesse's own resample counts/
exact statistic choice aren't published beyond "at least 1000 scenarios"):

1. trade_order_shuffle_test() -- "does trade TIMING/SEQUENCE matter for
   how good this looks." Shuffles the ORDER of the same trades (same
   individual P&Ls, same count) many times, rebuilds the equity curve
   each time, and asks where the REAL historical sequence's max
   drawdown ranks among the shuffles. If the real sequence is way better
   (or worse) than almost every shuffle, the result is sequence-
   dependent -- a warning sign for overfitting to the exact historical
   path rather than a sequence-robust edge.

2. bootstrap_edge_significance() -- "is the edge itself distinguishable
   from zero." Resamples trades WITH replacement (same sample size) many
   times, computes total P&L for each resample, and reports what
   fraction of resamples are net-LOSING -- an approximate one-sided
   p-value for "this edge could just as easily have been flat/negative
   expectancy given how few trades back it."

Both fail open on tiny samples (returns a result with an explicit "too
few trades to say anything" verdict below MIN_TRADES_FOR_VERDICT, never
a false-confidence pass/fail).
================================================================
"""

import os
import numpy as np
import pandas as pd

MIN_TRADES_FOR_VERDICT = 10   # below this, no verdict is trustworthy enough to print as pass/fail
DEFAULT_N_RESAMPLES = 2000    # Jesse's docs say "at least 1000" -- doubled since this is cheap (pure
                                # numpy resampling of a short pnl list, not a full strategy re-run)
EXTREME_PERCENTILE = 5.0      # top/bottom 5% -- same threshold Jesse's docs use for "warning sign"


def walk_forward_windows(n_bars: int, n_splits: int = 4, min_train_frac: float = 0.4):
    """
    Yields (train_slice, test_slice) index-slice pairs for expanding-
    window walk-forward validation -- 2026-09-11, standing utility. Every
    backtest this session (pairs, 13:00 UTC fade, cascade-continuation)
    used a single train/test split at best -- one sample of "did this
    work in one regime." A real quant desk insists on multiple
    SEQUENTIAL out-of-sample windows before trusting an edge: a strategy
    that only worked in one stretch of the data is much weaker evidence
    than one that held up across several independent stretches.

    Expanding-window: split 1 trains on the first `min_train_frac` of the
    data and tests on the next chunk; split 2 trains on everything up
    through the end of split 1's test period and tests on the NEXT
    chunk; and so on. Every test window is strictly AFTER everything
    used to train it -- no overlap, no lookahead, ever.

    n_bars: total rows in the full dataset, assumed chronological.
    n_splits: how many sequential test windows to produce.
    min_train_frac: the first split's train set is at least this
    fraction of n_bars, so early windows aren't trained on almost nothing.
    """
    test_size = int(n_bars * (1 - min_train_frac) / n_splits)
    if test_size < 1:
        raise ValueError(f"Not enough bars ({n_bars}) for {n_splits} splits at min_train_frac={min_train_frac}")
    train_end = int(n_bars * min_train_frac)
    for _ in range(n_splits):
        test_start = train_end
        test_end = min(test_start + test_size, n_bars)
        if test_start >= n_bars:
            break
        yield (slice(0, test_start), slice(test_start, test_end))
        train_end = test_end


def report_walk_forward(window_pnls: list, labels: list = None) -> dict:
    """
    Prints a per-window P&L summary from walk_forward_windows() (one
    list of realized pnls per OUT-OF-SAMPLE test window), then runs the
    normal bootstrap significance check against every window's trades
    POOLED together -- valid because every trade in every window is
    genuinely out-of-sample relative to what trained it, so pooling them
    doesn't reintroduce any lookahead, it just gives one combined,
    larger-sample significance read across every regime tested instead
    of per-window samples usually too small to say much alone.
    """
    labels = labels or [f"window {i+1}" for i in range(len(window_pnls))]
    print(f"\n=== Walk-forward: {len(window_pnls)} sequential out-of-sample windows ===")
    n_positive_windows = 0
    for label, pnls in zip(labels, window_pnls):
        pnls = np.asarray(pnls, dtype=float)
        if len(pnls) == 0:
            print(f"  {label}: no trades")
            continue
        total = float(pnls.sum())
        n_positive_windows += total > 0
        print(f"  {label}: n={len(pnls)}  total_pnl={total:+.4f}  win_rate={(pnls>0).mean():.1%}")
    print(f"  {n_positive_windows} of {len([w for w in window_pnls if len(w)])} windows were net positive "
          f"-- a real edge should win in MOST windows, not just the aggregate.")

    pooled = np.concatenate([np.asarray(w, dtype=float) for w in window_pnls if len(w)])
    print(f"\n  Pooled across all out-of-sample windows (n={len(pooled)}):")
    return report(pooled, label="pooled walk-forward out-of-sample trades")


def _max_drawdown(pnls: np.ndarray) -> float:
    equity = np.cumsum(pnls)
    peak = np.maximum.accumulate(equity)
    dd = equity - peak   # <= 0 everywhere by construction
    return float(dd.min())   # most negative point -- worst drawdown, as a negative number


def trade_order_shuffle_test(pnls, n_shuffles: int = DEFAULT_N_RESAMPLES, seed: int = 0) -> dict:
    """
    pnls: array-like of per-trade realized P&L IN CHRONOLOGICAL ORDER.
    Returns {"n_trades", "real_max_dd", "shuffle_percentile", "verdict",
    "warning"}. `shuffle_percentile` is where the REAL sequence's max
    drawdown ranks among the shuffled ones (0 = real dd was the single
    worst of all shuffles, 100 = real dd was the single best/mildest).
    `warning=True` when the real sequence lands in the extreme
    EXTREME_PERCENTILE tail either direction -- exactly as good or as
    bad as it looks depends heavily on the exact order trades happened
    in, not just which trades happened.
    """
    pnls = np.asarray(pnls, dtype=float)
    pnls = pnls[~np.isnan(pnls)]
    n = len(pnls)
    if n < MIN_TRADES_FOR_VERDICT:
        return {"n_trades": n, "real_max_dd": _max_drawdown(pnls) if n else float("nan"),
                "shuffle_percentile": None, "warning": None,
                "verdict": f"only {n} trades -- too few for a trustworthy verdict "
                           f"(need >= {MIN_TRADES_FOR_VERDICT})"}

    rng = np.random.default_rng(seed)
    real_dd = _max_drawdown(pnls)
    shuffled_dds = np.empty(n_shuffles)
    for i in range(n_shuffles):
        shuffled_dds[i] = _max_drawdown(rng.permutation(pnls))

    percentile = float((shuffled_dds <= real_dd).mean() * 100)   # dd is negative -- "<=" ranks worst-first
    warning = percentile <= EXTREME_PERCENTILE or percentile >= (100 - EXTREME_PERCENTILE)
    if warning and percentile <= EXTREME_PERCENTILE:
        verdict = (f"real trade ORDER produced a WORSE drawdown (${real_dd:,.2f}) than "
                   f"{100 - percentile:.1f}% of {n_shuffles} random reorderings of the SAME trades -- "
                   f"got unlucky with sequencing (losses clustered), not necessarily a bad edge.")
    elif warning:
        verdict = (f"real trade ORDER produced a BETTER drawdown (${real_dd:,.2f}) than "
                   f"{percentile:.1f}% of {n_shuffles} random reorderings of the SAME trades -- "
                   f"the smooth equity curve may be sequence-luck, not a sequence-robust edge.")
    else:
        verdict = (f"real trade order's drawdown (${real_dd:,.2f}) sits at the {percentile:.0f}th "
                   f"percentile of {n_shuffles} random reorderings -- unremarkable, sequencing "
                   f"doesn't look like it's doing the work here.")
    return {"n_trades": n, "real_max_dd": real_dd, "shuffle_percentile": percentile,
            "warning": warning, "verdict": verdict}


def bootstrap_edge_significance(pnls, n_resamples: int = DEFAULT_N_RESAMPLES, seed: int = 0) -> dict:
    """
    pnls: array-like of per-trade realized P&L (order doesn't matter here).
    Returns {"n_trades", "real_total_pnl", "pct_resamples_losing",
    "ci_low_90", "ci_high_90", "verdict"}. `pct_resamples_losing` is the
    fraction of bootstrap resamples (same size, WITH replacement) whose
    TOTAL pnl came out <= 0 -- an approximate one-sided p-value for "this
    edge is indistinguishable from zero/negative expectancy given how few
    trades back it." Not a rigorous frequentist p-value (trades aren't
    iid in reality -- regime effects, correlated entries), but a real,
    honest lower bound on confidence that beats asserting "n=4, take it
    or leave it" with nothing behind the caveat.
    """
    pnls = np.asarray(pnls, dtype=float)
    pnls = pnls[~np.isnan(pnls)]
    n = len(pnls)
    if n < MIN_TRADES_FOR_VERDICT:
        return {"n_trades": n, "real_total_pnl": float(pnls.sum()) if n else float("nan"),
                "pct_resamples_losing": None, "ci_low_90": None, "ci_high_90": None,
                "verdict": f"only {n} trades -- too few for a trustworthy verdict "
                           f"(need >= {MIN_TRADES_FOR_VERDICT}); treat any edge claim as unverified."}

    rng = np.random.default_rng(seed)
    totals = np.empty(n_resamples)
    for i in range(n_resamples):
        totals[i] = rng.choice(pnls, size=n, replace=True).sum()

    real_total = float(pnls.sum())
    pct_losing = float((totals <= 0).mean() * 100)
    ci_low, ci_high = np.percentile(totals, [5, 95])

    # Which tail is "could this just be luck" depends on which side the
    # REAL total landed on -- a positive-looking total is undermined by a
    # high pct_losing (the apparent win might be a fluke); a negative-
    # looking total is CONFIRMED (not undermined) by a high pct_losing --
    # that means almost no resample managed to look better, i.e. the bad
    # result is a robust, real negative edge, not bad luck. Conflating
    # these two directions under one "high pct_losing = noise" verdict
    # (2026-09-11 bug, caught immediately on real data: this bot's own
    # -$875.92/158-trade live track record showed 95% of resamples losing,
    # which is actually the STRONGEST possible confirmation the negative
    # result is real, not the "can't tell" reading the first version of
    # this verdict text implied) would have said the exact opposite of
    # what the numbers mean.
    if real_total > 0:
        if pct_losing >= 30:
            verdict = (f"{pct_losing:.0f}% of {n_resamples} resamples of these {n} trades came out net "
                       f"LOSING despite the real total being positive (${real_total:+,.2f}) -- this "
                       f"apparent edge is NOT reliably distinguishable from noise at this sample size.")
        elif pct_losing >= 10:
            verdict = (f"{pct_losing:.0f}% of resamples came out net losing -- a real but not "
                       f"overwhelming positive edge at this sample size (${real_total:+,.2f} actual); "
                       f"more trades would sharpen this.")
        else:
            verdict = (f"only {pct_losing:.0f}% of resamples came out net losing -- reasonably "
                       f"confident this is a real POSITIVE edge, not noise (${real_total:+,.2f}, n={n}).")
    else:
        pct_winning = 100 - pct_losing
        if pct_winning >= 30:
            verdict = (f"the real total is negative (${real_total:+,.2f}), but {pct_winning:.0f}% of "
                       f"resamples came out net POSITIVE -- plausibly bad luck at this sample size, not "
                       f"yet strong evidence of a real negative edge.")
        elif pct_winning >= 10:
            verdict = (f"only {pct_winning:.0f}% of resamples came out net positive -- likely a real "
                       f"negative edge (${real_total:+,.2f}, n={n}), some chance this was bad luck.")
        else:
            verdict = (f"only {pct_winning:.0f}% of {n_resamples} resamples came out net positive -- "
                       f"CONFIDENT this is a real negative edge (${real_total:+,.2f}, n={n}), not bad luck.")
    return {"n_trades": n, "real_total_pnl": real_total, "pct_resamples_losing": pct_losing,
            "ci_low_90": float(ci_low), "ci_high_90": float(ci_high), "verdict": verdict}


def multiple_testing_correction(pvalues, labels=None, alpha: float = 0.05, method: str = "fdr_bh") -> "pd.DataFrame":
    """
    Benjamini-Hochberg FDR correction -- a standing utility, not a one-off
    fix. Real incident this formalizes (2026-09-11): a cointegration pairs
    scan tested 2,556 pairs at a raw p<0.05 threshold and found 308
    "significant" pairs -- but testing that many things at once manufactures
    false positives by construction (expected ~128 by chance alone from
    pure noise). After this exact correction, only 13 survived. That fix
    was applied ad hoc, after the fact, because it happened to look
    suspicious. Any future script that tests many hypotheses at once
    (a pairs scan, an hour-of-day seasonality scan, a parameter sweep)
    should call this on the FULL set of p-values BEFORE reporting which
    ones "worked" -- not just the ones that already cleared a raw
    threshold, which is meaningless without this.

    pvalues: every p-value from the FULL set of tests run (not just the
    ones that already passed some threshold -- the correction needs the
    total number of tests to be honest).
    labels: optional parallel list/array naming each test (e.g. "BTC/ETH"),
    included in the returned frame if given.

    Returns a DataFrame sorted by q_value with columns [label?, p_value,
    q_value, survives_correction]. Prints a one-line summary contrasting
    raw-threshold hits vs corrected survivors so the gap is never silently
    lost.
    """
    from statsmodels.stats.multitest import multipletests
    pvalues = np.asarray(pvalues, dtype=float)
    reject, qvalues, _, _ = multipletests(pvalues, alpha=alpha, method=method)
    n_raw = int((pvalues < alpha).sum())
    n_survive = int(reject.sum())
    result = pd.DataFrame({"p_value": pvalues, "q_value": qvalues, "survives_correction": reject})
    if labels is not None:
        result.insert(0, "label", list(labels))
    result = result.sort_values("q_value").reset_index(drop=True)
    print(f"  {n_survive} of {len(pvalues)} tests survive {method} correction at alpha={alpha} "
          f"(vs {n_raw} that passed the raw, UNCORRECTED p<{alpha} threshold -- "
          f"the other {n_raw - n_survive} of those were most likely false positives from "
          f"testing this many things at once, not real effects).")
    return result


def report(pnls, label: str = "trades"):
    """Prints both tests for a pnl list -- the CLI/ad-hoc-script entry point."""
    print(f"\n=== Monte Carlo robustness check: {label} ===")
    sig = bootstrap_edge_significance(pnls)
    order = trade_order_shuffle_test(pnls)
    print(f"  n={sig['n_trades']}  total_pnl=${sig.get('real_total_pnl', float('nan')):+,.2f}")
    print(f"  [bootstrap significance] {sig['verdict']}")
    print(f"  [trade-order shuffle]    {order['verdict']}")
    return {"bootstrap": sig, "shuffle": order}


def _load_pnls_from_csv(path: str, pnl_col: str = "realized_pnl",
                          closed_col: str = "closed") -> np.ndarray:
    df = pd.read_csv(path)
    if closed_col in df.columns:
        df = df[df[closed_col].fillna(False).astype(bool)]
    return df[pnl_col].dropna().astype(float).values


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description="Monte Carlo trade-list robustness/significance testing")
    p.add_argument("csv_path", help="Path to a trade log CSV (e.g. live_orders_log.csv)")
    p.add_argument("--pnl-col", default="realized_pnl")
    p.add_argument("--closed-col", default="closed")
    p.add_argument("--label", default=None)
    args = p.parse_args()
    pnls = _load_pnls_from_csv(args.csv_path, args.pnl_col, args.closed_col)
    report(pnls, label=args.label or os.path.basename(args.csv_path))
