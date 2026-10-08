"""
================================================================
Script 57 — Per-Ticker Regime Method Selector (KMeans vs HMM)
================================================================
56_regime_method_comparison.py answers "which method wins on average
across the universe" -- but that same run showed the two methods
disagree on ~42% of tickers' regime label, so a single global pick
throws away real information: some tickers likely genuinely favor
KMeans, some genuinely favor HMM, and forcing one choice on all of
them leaves edge on the table either way.

This picks a winner PER TICKER instead, using the exact same
significance-tested selection convention 26_walkforward_validation.py
already uses for forecast-model selection (get_cached_best_model):
walk-forward backtest both candidates, bootstrap the PAIRED daily
return difference (not two independent point estimates -- the two
equity curves share the same underlying price path and trade timing,
so they're correlated; an unpaired test would understate that and
overstate confidence), and only deviate from the safe default if the
edge survives a moving-block bootstrap CI. Cached per ticker via the
same get_or_refresh_cache TTL pattern every other per-ticker selection
in this codebase uses (16's quantile-timeframe cache, 25's ML-timeframe
cache, 26's best-model cache).

Default (when untested or not significant): HMM -- that's the
as-designed path (15_regime_detection.py always intended hmmlearn as
primary; KMeans was only ever an unvalidated fallback for a missing
dependency), so the burden of proof is on KMeans to prove it's better
for a given ticker, not the other way around.

CORRECTION (2026-09-13, found stale while auditing this docstring against
the actual code): this WAS wired in, on 2026-07-30 -- 15_regime_detection.
detect_regime(df, ticker=...) reads this script's cache via its own
_cached_regime_method(ticker) helper (READ-ONLY: it calls
is_regime_method_cached()/load_json_cache() directly, never triggers a
live recompute), and 17_trade_planner.py's real generate_plan() call
(line ~846) already passes ticker through. So the live bots DO use this
cache today, automatically, whenever a fresh entry exists -- this
module's own claim of being untouched, and its main()'s matching
"NOT wired into..." print below, were both wrong and left uncorrected
for 45+ days.

THE REAL GAP THIS SESSION FOUND INSTEAD: nothing in this repo ever
refreshes that cache on a schedule -- it only updates when a human runs
`python 57_regime_method_selector.py` by hand. Checked directly
(2026-09-13): .cache/regime_method_selection.json's 49 entries were all
~1100 hours (~46 days) old against a 7-day TTL, so is_regime_method_cached()
had been returning False for EVERY ticker for over a month -- the live
bots have silently been running HMM-only (the safe fallback) this whole
time, not because HMM was re-confirmed best, but because the cache simply
went stale and nothing noticed. The wiring works; the thing that's
missing is a recurring trigger to keep the cache worth consulting.
"""

import argparse
import os
import time
import warnings
warnings.filterwarnings("ignore")

import numpy as np
from importlib import import_module as _im

import clock
import data_loader as dl
from data_loader import CACHE_DIR, get_or_refresh_cache, load_json_cache

_r15 = _im("15_regime_detection")
_r16 = _im("16_backtesting")
_r26 = _im("26_walkforward_validation")
_r56 = _im("56_regime_method_comparison")

moving_block_bootstrap_ci = _r26.moving_block_bootstrap_ci

REGIME_METHOD_CACHE_PATH = os.path.join(CACHE_DIR, "regime_method_selection.json")
REGIME_METHOD_CACHE_TTL_HOURS = 24.0 * 7   # weekly -- which method wins per ticker is a
                                             # slow-moving property (same TTL class as
                                             # 26's best-model cache, just longer since this
                                             # backtest is far more expensive per ticker
                                             # (real generate_plan() walk-forward, ~50-80s)
                                             # than Script 26's Kalman refit loop.
SIGNIFICANCE_CI = 0.90   # same bootstrap CI level as 26_walkforward_validation's own gate
DEFAULT_METHOD = "HMM"   # as-designed default; see module docstring


CHALLENGERS = {"KMeans": "_force_kmeans", "GMM": "_force_gmm"}   # each challenges DEFAULT_METHOD
# Two challengers per ticker = two tests -> each runs at a stricter CI so the
# chance of a false switch stays about where the single 90% test had it
# (2026-10-08, GMM added from 36_mixture_models_regime.py).
CHALLENGER_CI = 1 - (1 - SIGNIFICANCE_CI) / len(CHALLENGERS)


def best_regime_method_for_ticker(ticker, df):
    """Returns (method, significance_dict). method is 'HMM', 'KMeans' or 'GMM'.
    Each challenger is compared to HMM (the default) on a paired daily-return
    difference over the SAME walk-forward backtest; a challenger is adopted
    only if its moving-block-bootstrap CI vs HMM excludes zero on the
    positive side (at CHALLENGER_CI). If several qualify, highest Sharpe wins.
    HMM also stays when the test can't run. significance_dict keeps the old
    keys (km_sharpe, hmm_sharpe, edge_ci = KMeans-vs-HMM) plus gmm_sharpe and
    per-challenger "edges"."""
    min_history = _r16.TRADE_PLANNER_CONFIG["min_history"]
    significance = {"tested": False, "significant": None, "edge_ci": None,
                     "km_sharpe": None, "hmm_sharpe": None, "gmm_sharpe": None, "edges": {}}
    if df is None or len(df) < min_history:
        return DEFAULT_METHOD, significance

    try:
        hm_metrics, hm_equity = _r56.run_one(ticker, df, _r56._force_hmm, return_equity=True)
    except Exception:
        return DEFAULT_METHOD, significance
    significance["hmm_sharpe"] = hm_metrics["sharpe"]
    hm_ret = np.diff(hm_equity) / hm_equity[:-1]

    winners = []
    for name, fn_name in CHALLENGERS.items():
        try:
            metrics, equity = _r56.run_one(ticker, df, getattr(_r56, fn_name), return_equity=True)
        except Exception:
            continue
        significance["km_sharpe" if name == "KMeans" else "gmm_sharpe"] = metrics["sharpe"]
        ret = np.diff(equity) / equity[:-1]
        n = min(len(ret), len(hm_ret))
        if n < 10:
            continue
        diff = ret[-n:] - hm_ret[-n:]   # challenger - HMM
        lo, hi, _ = moving_block_bootstrap_ci(diff, ci=CHALLENGER_CI)
        significance["tested"] = True
        significance["edges"][name] = [lo, hi]
        if name == "KMeans":
            significance["edge_ci"] = [-hi, -lo]   # legacy orientation: HMM - KMeans
        if np.isfinite(lo) and lo > 0:
            winners.append((metrics["sharpe"], name))

    if not significance["tested"]:
        return DEFAULT_METHOD, significance
    if winners:
        significance["significant"] = True
        return max(winners)[1], significance
    significance["significant"] = False
    return DEFAULT_METHOD, significance


def get_cached_regime_method(ticker: str, df, ttl_hours: float = REGIME_METHOD_CACHE_TTL_HOURS) -> str:
    """Cached wrapper -- re-validated at most once per ttl_hours per ticker.
    NOT called anywhere live yet; exists so a future, EXPLICIT wiring step
    (if/when a human decides to do it) doesn't have to also design the
    caching layer under time pressure."""
    def _compute():
        method, _ = best_regime_method_for_ticker(ticker, df)
        return method
    return get_or_refresh_cache(REGIME_METHOD_CACHE_PATH, ttl_hours, _compute, key=ticker)


def is_regime_method_cached(ticker: str, ttl_hours: float = REGIME_METHOD_CACHE_TTL_HOURS) -> bool:
    try:
        cache = load_json_cache(REGIME_METHOD_CACHE_PATH)
        entry = cache.get(ticker)
        if not entry:
            return False
        # 2026-09-16: was pd.Timestamp.now().timestamp() -- same bug data_loader.py's
        # own cache already had fixed. See clock.py's own docstring.
        return (clock.utc_now_epoch() - entry.get("ts", 0)) / 3600 < ttl_hours
    except Exception:
        return False


def main():
    p = argparse.ArgumentParser(description="Script 57 — per-ticker KMeans vs HMM regime method selector")
    p.add_argument("--tickers", nargs="*", default=None, metavar="T",
                   help="Restrict to a subset. Default: full universe.")
    p.add_argument("--no-cache", action="store_true",
                   help="Force recompute even if a fresh cache entry exists.")
    args = p.parse_args()

    print("=" * 70)
    print("PER-TICKER REGIME METHOD SELECTION (KMeans vs HMM, significance-tested)")
    print("=" * 70)

    if not getattr(_r15, "HMM_AVAILABLE", False):
        print("\n  hmmlearn not installed -- cannot run this comparison.")
        return

    universe = dl.SYMBOLS or dl.COMMON_SYMBOLS
    if args.tickers:
        universe = {t: universe[t] for t in args.tickers if t in universe}

    print(f"\n  Universe: {len(universe)} ticker(s). Default (untested/not significant): "
          f"{DEFAULT_METHOD}.\n")

    results = {}
    t_start = time.time()
    for i, (ticker, symbol) in enumerate(universe.items(), 1):
        if not args.no_cache and is_regime_method_cached(ticker):
            cache = load_json_cache(REGIME_METHOD_CACHE_PATH)
            method = cache[ticker]["value"]
            print(f"  [{i}/{len(universe)}] {ticker:8s} -> {method:7s} (cached)")
            results[ticker] = method
            continue

        df = dl.fetch_ohlcv(symbol)
        t0 = time.time()
        method, sig = best_regime_method_for_ticker(ticker, df)
        get_or_refresh_cache(REGIME_METHOD_CACHE_PATH, REGIME_METHOD_CACHE_TTL_HOURS,
                              lambda m=method: m, key=ticker)
        results[ticker] = method
        dt = time.time() - t0
        if sig["tested"]:
            edges = ", ".join(f"{k}-HMM=[{lo:+.5f}, {hi:+.5f}]" for k, (lo, hi) in sig["edges"].items())
            sharpes = ", ".join(f"{k}={v:+.2f}" for k, v in (("HMM", sig["hmm_sharpe"]), ("KMeans", sig["km_sharpe"]),
                                                           ("GMM", sig["gmm_sharpe"])) if v is not None)
            print(f"  [{i}/{len(universe)}] {ticker:8s} -> {method:7s}  "
                  f"(significant={sig['significant']}, {edges}; sharpe {sharpes})  ({dt:.0f}s)")
        else:
            print(f"  [{i}/{len(universe)}] {ticker:8s} -> {method:7s}  (untested -- insufficient data)  ({dt:.0f}s)")

    print(f"\n  Done in {time.time() - t_start:.0f}s.")
    n_hmm = sum(1 for m in results.values() if m == "HMM")
    n_km = sum(1 for m in results.values() if m == "KMeans")
    n_gmm = sum(1 for m in results.values() if m == "GMM")
    print(f"\n  Final split: HMM={n_hmm}, KMeans={n_km}, GMM={n_gmm}, out of {len(results)} ticker(s).")
    print(f"  Cached to {REGIME_METHOD_CACHE_PATH} (TTL {REGIME_METHOD_CACHE_TTL_HOURS/24:.0f} days).")
    print("\n  This cache IS live: 15_regime_detection.detect_regime(df, ticker=...) reads it")
    print("  automatically (read-only, never triggers a recompute itself) whenever an entry is")
    print("  fresh. There is no automatic refresh, though -- run this script again before the")
    print("  TTL lapses (weekly) to keep the live bots using current per-ticker choices instead")
    print("  of silently falling back to HMM everywhere once every entry goes stale.")
    print("\nPer-ticker regime method selection complete.")


if __name__ == "__main__":
    main()
