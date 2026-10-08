"""
================================================================
Script 56 — Regime Detection Method Comparison (KMeans vs HMM)
================================================================
15_regime_detection.py's detect_regime() was always WRITTEN assuming
hmmlearn's GaussianHMM as the primary method, falling back to a manual
KMeans clustering only if hmmlearn wasn't installed. It turned out
hmmlearn was never actually installed in this environment until
2026-07-29 -- meaning every live decision generate_plan() ever made
(which strategy branch a ticker gets routed to: trending/mean-revert/
crisis) was computed off the KMeans fallback, not the intended model,
with nobody having verified the fallback was actually any good.

Confirmed same-day: on identical current price data, ~42% of the
universe (21/50 tickers) gets a DIFFERENT regime label depending on
which method is used -- not a rounding difference, a different
strategy branch entirely (regime_id gates generate_plan()'s
trending/mean-revert/crisis logic directly).

This script settles which method actually produces better trading
outcomes historically, instead of assuming "the intended one" or "the
one we've always run" is better. Reuses 16_backtesting.py's existing
strat_trade_planner() (walk-forward wrapper around the real
generate_plan(), same lookahead guard) UNCHANGED -- the only thing
that varies between the two runs is which regime-fitting function
15_regime_detection.fit_hmm() is monkey-patched to during that
ticker's backtest. Same convention as every other honestly-reported,
NOT-wired-into-anything-live comparison in this session (Scripts 51,
55): report the real numbers, don't assume the "obviously correct"
answer wins.
"""

import argparse
import time
import warnings
warnings.filterwarnings("ignore")

import numpy as np
from importlib import import_module as _im

import data_loader as dl

_r15 = _im("15_regime_detection")
_r16 = _im("16_backtesting")

if not getattr(_r15, "HMM_AVAILABLE", False):
    HMM_INSTALLED = False
else:
    HMM_INSTALLED = True


def _force_kmeans(features, n_states=None):
    n_states = n_states if n_states is not None else _r15.N_REGIMES
    return _r15._fit_manual(features, n_states)


def _force_hmm(features, n_states=None):
    n_states = n_states if n_states is not None else _r15.N_REGIMES
    return _r15._fit_hmmlearn(features, n_states)


def _force_gmm(features, n_states=None):
    n_states = n_states if n_states is not None else _r15.N_REGIMES
    return _r15._fit_gmm(features, n_states)


def run_one(ticker, df, method_fn, return_equity=False):
    """Runs 16_backtesting.py's own strat_trade_planner (real generate_plan(),
    real lookahead guard) with fit_hmm monkey-patched for the duration of
    this call only -- nothing outside this function is affected.

    return_equity=True also returns the raw equity curve (2026-07-29, added
    for 57_regime_method_selector.py's paired per-ticker significance test,
    which needs the daily-return series, not just the aggregate metrics
    dict this function already produced for the universe-wide comparison
    above)."""
    original, original_forced = _r15.fit_hmm, _r15.FORCED_FIT_FN
    _r15.fit_hmm = method_fn
    # 2026-10-08: also force via FORCED_FIT_FN -- detect_regime() bypasses
    # fit_hmm for tickers cached as KMeans, so patching fit_hmm alone let the
    # per-ticker cache leak into the very comparison that builds the cache.
    _r15.FORCED_FIT_FN = method_fn
    try:
        sig = _r16.strat_trade_planner(df, ticker=ticker)
    finally:
        _r15.fit_hmm, _r15.FORCED_FIT_FN = original, original_forced
    equity, trades = _r16.backtest(df, sig)
    metrics = _r16.calc_metrics(equity, df)
    stats = _r16.trade_stats(trades)
    result = {**metrics, **stats}
    return (result, equity) if return_equity else result


def main():
    p = argparse.ArgumentParser(description="Script 56 — KMeans vs HMM regime-method comparison")
    p.add_argument("--tickers", nargs="*", default=None, metavar="T",
                   help="Restrict to a subset (e.g. --tickers BTC ETH SOL). Default: full universe.")
    args = p.parse_args()

    print("=" * 70)
    print("REGIME DETECTION METHOD COMPARISON: KMeans fallback vs hmmlearn HMM")
    print("=" * 70)

    if not HMM_INSTALLED:
        print("\n  hmmlearn not installed in this environment -- cannot run the HMM side "
              "of this comparison. Install it first (pip install hmmlearn).")
        return
    if not _r16.TRADE_PLANNER_AVAILABLE:
        print("\n  17_trade_planner.py not importable -- cannot run this comparison.")
        return

    universe = dl.SYMBOLS or dl.COMMON_SYMBOLS
    if args.tickers:
        universe = {t: universe[t] for t in args.tickers if t in universe}

    print(f"\n  Universe: {len(universe)} ticker(s). This calls the real generate_plan() "
          f"walk-forward, twice per ticker (once per method) -- expect ~15-20s/ticker.\n")

    kmeans_rows, hmm_rows = [], []
    skipped = []
    t_start = time.time()
    for i, (ticker, symbol) in enumerate(universe.items(), 1):
        df = dl.fetch_ohlcv(symbol)
        if df is None or len(df) < _r16.TRADE_PLANNER_CONFIG["min_history"]:
            skipped.append((ticker, "insufficient data"))
            continue
        try:
            t0 = time.time()
            km = run_one(ticker, df, _force_kmeans)
            hm = run_one(ticker, df, _force_hmm)
            dt = time.time() - t0
        except Exception as e:
            skipped.append((ticker, str(e)))
            continue

        km["ticker"] = hm["ticker"] = ticker
        kmeans_rows.append(km)
        hmm_rows.append(hm)
        sharpe_winner = "HMM" if hm["sharpe"] > km["sharpe"] else ("KMeans" if km["sharpe"] > hm["sharpe"] else "tie")
        print(f"  [{i}/{len(universe)}] {ticker:8s} ({dt:5.1f}s)  "
              f"KMeans: ret={km['total_return']:+7.2f}% sharpe={km['sharpe']:+5.2f} "
              f"trades={km['n_trades']:3d} wr={km['win_rate']:5.1f}%   |   "
              f"HMM: ret={hm['total_return']:+7.2f}% sharpe={hm['sharpe']:+5.2f} "
              f"trades={hm['n_trades']:3d} wr={hm['win_rate']:5.1f}%   "
              f"-> {sharpe_winner}")

    print(f"\n  Done in {time.time() - t_start:.0f}s. {len(kmeans_rows)} ticker(s) scored, "
          f"{len(skipped)} skipped.")
    if skipped:
        print(f"  Skipped: {skipped[:10]}{' ...' if len(skipped) > 10 else ''}")

    print("\n" + "=" * 70)
    print("HONEST RESULT")
    print("=" * 70)
    if not kmeans_rows:
        print("  No tickers scored -- no evidence either way.")
        return

    n = len(kmeans_rows)
    km_sharpe = np.array([r["sharpe"] for r in kmeans_rows])
    hmm_sharpe = np.array([r["sharpe"] for r in hmm_rows])
    km_ret = np.array([r["total_return"] for r in kmeans_rows])
    hmm_ret = np.array([r["total_return"] for r in hmm_rows])
    km_wr = np.array([r["win_rate"] for r in kmeans_rows])
    hmm_wr = np.array([r["win_rate"] for r in hmm_rows])

    hmm_wins_sharpe = int(np.sum(hmm_sharpe > km_sharpe))
    km_wins_sharpe = int(np.sum(km_sharpe > hmm_sharpe))
    ties_sharpe = n - hmm_wins_sharpe - km_wins_sharpe

    print(f"  Sharpe:      HMM better on {hmm_wins_sharpe}/{n}, KMeans better on {km_wins_sharpe}/{n}, "
          f"{ties_sharpe} tie(s)")
    print(f"  Avg Sharpe:  HMM={hmm_sharpe.mean():+.3f}   KMeans={km_sharpe.mean():+.3f}")
    print(f"  Avg Return:  HMM={hmm_ret.mean():+.2f}%   KMeans={km_ret.mean():+.2f}%")
    print(f"  Avg WinRate: HMM={hmm_wr.mean():.1f}%   KMeans={km_wr.mean():.1f}%")

    # Paired sign test on Sharpe as the primary risk-adjusted metric --
    # simple, honest, no assumption of a particular return distribution.
    if hmm_wins_sharpe + km_wins_sharpe > 0:
        from scipy import stats as _stats
        pval = _stats.binomtest(hmm_wins_sharpe, hmm_wins_sharpe + km_wins_sharpe, 0.5).pvalue
        print(f"  Paired sign test (HMM wins vs KMeans wins, excl. ties): p={pval:.3f}")
    else:
        pval = 1.0

    print()
    if hmm_wins_sharpe > km_wins_sharpe and pval < 0.10 and hmm_sharpe.mean() > km_sharpe.mean():
        print("  HMM meaningfully outperforms the KMeans fallback on this universe/window --")
        print("  keep running HMM live, this is a real improvement, not just 'the intended default'.")
    elif km_wins_sharpe > hmm_wins_sharpe and pval < 0.10 and km_sharpe.mean() > hmm_sharpe.mean():
        print("  KMeans fallback actually outperforms HMM on this universe/window -- counterintuitive,")
        print("  but the honest result. Worth investigating why before reverting anything live.")
    else:
        print("  No statistically clear winner on this single historical window/universe --")
        print("  the two methods are roughly a wash here. Not strong enough evidence to justify")
        print("  reverting off the intended-design HMM path, but also not strong evidence HMM is")
        print("  definitively better -- worth re-running after more live history accumulates.")

    print("\nRegime method comparison complete.")


if __name__ == "__main__":
    main()
