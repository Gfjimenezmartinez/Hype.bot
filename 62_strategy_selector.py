"""
================================================================
Script 62 — Per-Ticker Trading-Strategy Selector (7-way, validated)
================================================================
2026-09-12, explicit user request after reading 16_backtesting.py's own
raw per-ticker output (ATOM's biggest full-sample return came from
RegimeCond, SOL's from MA_Cross, AVAX's from TradePlanner, etc.) and
asking whether each coin should just run its own best-backtested
strategy.

Checked before building anything: 16_backtesting.py's own main() picks
"best" via a bare `max(results.items(), key=lambda x: x[1][2]
["total_return"])` -- one full-sample, IN-SAMPLE number, zero
significance testing, across 7 strategies. Tested against ~20-75
tickers, that's 140-525 uncorrected comparisons -- textbook multiple-
comparison exposure, the exact class of finding
monte_carlo_robustness.multiple_testing_correction() exists to catch
(and did catch, the same session: 4/8 Hawkes-cascade results looked
"significant" raw, 0/8 survived correction). "ATOM does best with
RegimeCond" from that table is not evidence on its own -- it's exactly
the pattern pure noise would produce too.

This is the properly-validated version, mirroring
57_regime_method_selector.py's already-built-and-trusted architecture
exactly (same author, same session, same paired-bootstrap discipline)
generalized from a 2-way (HMM vs KMeans) to a 7-way choice:
  1. Run ALL of 16_backtesting.py's own STRATEGIES (unchanged, not
     reimplemented) on the ticker's real daily history.
  2. Paired daily-return difference (candidate - TradePlanner, the
     current live default) on the SAME price path -- correlated series,
     not independent samples, same reasoning 57's own docstring gives.
  3. Moving-block bootstrap CI per candidate, same
     26_walkforward_validation.moving_block_bootstrap_ci() 57 already
     uses -- but Bonferroni-adjusted for testing 6 candidates against
     the default per ticker (raises the required CI level per
     comparison rather than needing per-p-value plumbing added to that
     shared function). A candidate only wins if ITS CI clears the
     ADJUSTED bar, not the base 90%.
  4. If more than one candidate clears the bar for the same ticker
     (can happen -- these aren't mutually exclusive tests), the one
     with the highest CI LOWER BOUND wins (most robust margin, not
     just highest point estimate).
  5. Default (TradePlanner, i.e. today's actual live meanrevert engine)
     wins on any tie, insufficient data, or no significant candidate --
     same "burden of proof is on the challenger" philosophy as 57.

Momentum is explicitly OUT OF SCOPE here -- it isn't one of
16_backtesting.py's 7 strategies (it's a separate cross-sectional
screener, 27_momentum_screener.py, with no equivalent single-ticker
equity-curve backtest to compare against these 7 on equal footing).
This only ever speaks to what would replace/confirm the MEANREVERT
engine's per-ticker choice.

CORRECTION (2026-09-13, found stale while auditing this claim against the
actual code -- same class of error found in 57_regime_method_selector.py's
own docstring the same session): this IS read by 17_trade_planner.py --
generate_plan()'s own _get_strategy_override(ticker) (line ~1010) reads
STRATEGY_OVERRIDE_CACHE_PATH (this exact cache file) directly and applies
a validated non-default engine + its scaled conviction live, read-only,
whenever a fresh entry exists. Checked 2026-09-13: .cache/strategy_
selection.json had 64 entries, all 30-41h old against a 7-day TTL --
genuinely fresh right now, unlike 57's cache (which had gone ~46 days
stale, silently, with nothing to notice). Same structural risk applies
here too, just not yet materialized: nothing in this repo refreshes this
cache on a schedule either -- it only updates when a human runs
`python 62_strategy_selector.py` by hand, so it can go stale the exact
same silent way if that stops happening regularly.
================================================================
"""

import argparse
import os
import time
import warnings
warnings.filterwarnings("ignore")

import matplotlib
matplotlib.use("Agg")   # non-interactive backend -- lets plot_backtest()'s own blocking
                          # plt.show() run as a no-op so this script can savefig instead,
                          # same trick used for the earlier one-off gallery script. Must be
                          # set before 16_backtesting.py's own `import matplotlib.pyplot`
                          # triggers with a different backend already active.
import matplotlib.pyplot as plt
import numpy as np
from importlib import import_module as _im

import clock
import data_loader as dl
from data_loader import CACHE_DIR, get_or_refresh_cache, load_json_cache

_r16 = _im("16_backtesting")
_r26 = _im("26_walkforward_validation")
_mc = _im("monte_carlo_robustness")
moving_block_bootstrap_ci = _r26.moving_block_bootstrap_ci
walk_forward_windows = _mc.walk_forward_windows

STRATEGY_CACHE_PATH = os.path.join(CACHE_DIR, "strategy_selection.json")
STRATEGY_CACHE_TTL_HOURS = 24.0 * 7   # weekly -- same cost-based reasoning as 57's own cache
                                        # (7 real backtests/ticker here vs 57's 2, even
                                        # more expensive to recompute casually)
SIGNIFICANCE_CI = 0.90   # base familywise level; each candidate's pooled OOS test runs at
                           # 1 - 0.10/len(candidates) (Bonferroni, restored 2026-10-08 on top
                           # of the window gate -- see best_strategy_for_ticker)
DEFAULT_STRATEGY = "TradePlanner"   # today's actual live meanrevert engine -- see module
                                      # docstring for why the burden of proof is on every
                                      # other candidate, not on this one
N_WALKFORWARD_SPLITS = 4     # same split count the cascade-continuation/majors_breakout
                               # walk-forward check used earlier this session
WALKFORWARD_MIN_TRAIN_FRAC = 0.25   # same convention as that check -- test windows cover
                                      # the trailing 75% of history, split into N_WALKFORWARD_SPLITS
WINDOW_MAJORITY_FRACTION = 0.75   # a candidate must beat the default in at least this
                                    # fraction of separate sequential windows (3 of 4 at the
                                    # defaults above) before its pooled OOS edge even gets
                                    # bootstrap-tested. FIXED 2026-09-12 (real methodology
                                    # bug, found live): the original version pooled the WHOLE
                                    # year into one bootstrap and Bonferroni-inflated the CI
                                    # requirement -- tested against real BTC/SOL/ETH data (a
                                    # user's own 16_backtesting.py runs), that setup
                                    # systematically failed trend-following strategies
                                    # (MA_Cross, TradePlannerFade) whose entire edge is
                                    # legitimately concentrated in a handful of big trending
                                    # days (positive skew, "many small losses, a few big
                                    # wins" -- the textbook trend-following payoff shape, not
                                    # noise). A MEAN-based test over one pooled year can't
                                    # tell "one lucky stretch" from "caught 3 separate real
                                    # trends" apart; requiring a real majority of INDEPENDENT
                                    # sequential windows to each individually favor the
                                    # candidate does exactly that, and does the same
                                    # false-positive-control job the Bonferroni inflation
                                    # was doing (demanding cross-period reproducibility is at
                                    # least as strict as demanding a wider single-window CI).


GALLERY_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "strategy_gallery")


def _run_strategy(name, df, ticker):
    """Exactly mirrors 16_backtesting.py main()'s own calling convention
    for each strategy name (see that function -- not duplicated logic,
    just the same dispatch rule) so results here are directly comparable
    to what a human reading that script's own output already saw.
    Returns (equity, trades) -- trades kept too (2026-09-12) so a caller
    can build 16_backtesting.py's own plot_backtest() dashboard from data
    already computed here, without a second backtest run."""
    strat_fn = _r16.STRATEGIES[name]
    if name in ("MLForecast", "TradePlanner", "TradePlannerFade"):
        signals = strat_fn(df, ticker)
    else:
        signals = strat_fn(df)
    return _r16.backtest(df, signals)


def save_dashboard_png(ticker, df, equity_curves):
    """equity_curves: {name: (equity, trades)}. Builds the SAME results
    dict shape 16_backtesting.py's own plot_backtest() expects and saves
    it as a PNG into GALLERY_DIR instead of that function's normal
    blocking plt.show() (see the matplotlib.use("Agg") import-time
    setting above for how). Best-effort -- a plotting failure should
    never take down the actual strategy-selection run."""
    try:
        os.makedirs(GALLERY_DIR, exist_ok=True)
        results = {}
        for name, (equity, trades) in equity_curves.items():
            metrics = _r16.calc_metrics(equity, df)
            tstats = _r16.trade_stats(trades)
            results[name] = (equity, trades, metrics, tstats)
        _r16.plot_backtest(ticker, df, results)
        fig = plt.gcf()
        out_path = os.path.join(GALLERY_DIR, f"{ticker}_backtest_dashboard.png")
        fig.savefig(out_path, dpi=120, bbox_inches="tight")
        plt.close(fig)
        return out_path
    except Exception as e:
        print(f"  {ticker}: dashboard PNG failed (non-fatal): {e}")
        return None


def best_strategy_for_ticker(ticker, df):
    """Returns (strategy_name, significance_dict). significance_dict:
    {"tested": bool, "candidates": {name: {"tested": bool, "significant":
    bool, "edge_ci": [lo, hi], "windows_won": "3/4"}}, "naive_returns":
    {name: total_return%}, "naive_winner": name}.

    Methodology (rewritten 2026-09-12 -- see WINDOW_MAJORITY_FRACTION's
    own comment for the real bug this replaces): a candidate must beat
    the default in a real majority of N_WALKFORWARD_SPLITS separate
    sequential windows (not just once, pooled over the whole sample)
    before its pooled out-of-sample edge even gets bootstrap-tested at
    the base (not further-inflated) SIGNIFICANCE_CI. This is what
    correctly separates "one lucky trending stretch" from "a genuinely
    repeatable edge" -- the exact distinction a single pooled test
    cannot make, proven wrong live against real BTC/SOL/ETH data.

    naive_returns/naive_winner: the SAME number 16_backtesting.py's own
    main() would print and naively max() over -- one full-sample,
    uncorrected total_return% per strategy, INCLUDING the default --
    computed off the exact same equity curves already built for the
    real test below, so this costs nothing extra (no second backtest
    run) and lets a human see directly, ticker by ticker, why the naive
    table said what it said versus what actually survived validation."""
    min_history = _r16.TRADE_PLANNER_CONFIG["min_history"]
    significance = {"tested": False, "candidates": {}, "naive_returns": {}, "naive_winner": None,
                     "equity_curves": {}}
    if df is None or len(df) < min_history:
        return DEFAULT_STRATEGY, significance

    candidates = [n for n in _r16.STRATEGIES if n != DEFAULT_STRATEGY]

    try:
        default_equity, default_trades = _run_strategy(DEFAULT_STRATEGY, df, ticker)
    except Exception:
        return DEFAULT_STRATEGY, significance
    significance["equity_curves"][DEFAULT_STRATEGY] = (default_equity, default_trades)
    default_ret = np.diff(default_equity) / default_equity[:-1]
    significance["naive_returns"][DEFAULT_STRATEGY] = _r16.calc_metrics(default_equity, df)["total_return"]

    try:
        windows = list(walk_forward_windows(len(default_ret), n_splits=N_WALKFORWARD_SPLITS,
                                             min_train_frac=WALKFORWARD_MIN_TRAIN_FRAC))
    except ValueError:
        windows = []   # too little history for this many splits -- every candidate untested below

    winners = []   # (name, lo, hi)
    for name in candidates:
        cand_sig = {"tested": False, "significant": False, "edge_ci": None, "windows_won": None}
        try:
            cand_equity, cand_trades = _run_strategy(name, df, ticker)
            significance["equity_curves"][name] = (cand_equity, cand_trades)
            significance["naive_returns"][name] = _r16.calc_metrics(cand_equity, df)["total_return"]
            cand_ret = np.diff(cand_equity) / cand_equity[:-1]
            n = min(len(cand_ret), len(default_ret))
            if n < 10 or not windows:
                significance["candidates"][name] = cand_sig
                continue
            diff = cand_ret[-n:] - default_ret[-n:]   # candidate - default; CI excludes 0 => real edge

            oos_chunks, wins = [], 0
            for _, test_slice in windows:
                chunk = diff[test_slice.start:min(test_slice.stop, len(diff))]
                if len(chunk) == 0:
                    continue
                oos_chunks.append(chunk)
                if np.mean(chunk) > 0:
                    wins += 1
            cand_sig["windows_won"] = f"{wins}/{len(oos_chunks)}"
            if not oos_chunks or wins < WINDOW_MAJORITY_FRACTION * len(oos_chunks):
                significance["candidates"][name] = cand_sig
                continue   # failed the cross-period consistency check -- never even
                            # reaches the bootstrap, regardless of the pooled mean

            pooled = np.concatenate(oos_chunks)
            # Bonferroni across candidates, ON TOP of the window-majority gate
            # (2026-10-08). The gate alone did not control false switches: a
            # simulation with this exact gate + bootstrap and 6 no-edge
            # candidates switched 30.3% of coins away from the default (power
            # for a real 0.15%/day edge: 30.0% -- most switches were noise).
            # With 1 - 0.10/K: 9.3% false, 12.3% power. The 2026-09-12 concern
            # (trend-followers' edge concentrated in few big days) stays
            # addressed by the window gate, which is unchanged.
            lo, hi, _ = moving_block_bootstrap_ci(pooled, ci=1 - (1 - SIGNIFICANCE_CI) / max(1, len(candidates)))
            if np.isfinite(lo) and np.isfinite(hi):
                cand_sig["tested"] = True
                cand_sig["edge_ci"] = [float(lo), float(hi)]
                if lo > 0:
                    cand_sig["significant"] = True
                    winners.append((name, lo, hi, wins / len(oos_chunks)))
        except Exception:
            pass
        significance["candidates"][name] = cand_sig

    if significance["naive_returns"]:
        significance["naive_winner"] = max(significance["naive_returns"], key=significance["naive_returns"].get)

    significance["tested"] = True
    if not winners:
        return DEFAULT_STRATEGY, significance

    # Most robust margin (highest CI lower bound), not highest point estimate.
    winners.sort(key=lambda w: w[1], reverse=True)
    significance["winner_windows_won_frac"] = winners[0][3]
    return winners[0][0], significance


def get_cached_strategy(ticker: str, df, ttl_hours: float = STRATEGY_CACHE_TTL_HOURS) -> str:
    """Cached wrapper -- re-validated at most once per ttl_hours per
    ticker. NOT called anywhere live yet; see module docstring. Returns
    just the strategy name (unwraps the {"strategy", "windows_won_frac"}
    dict main()'s own writes use -- see that function's own comment for
    why the richer shape exists) for whichever caller eventually wants
    the simple form."""
    def _compute():
        name, sig = best_strategy_for_ticker(ticker, df)
        frac = sig.get("winner_windows_won_frac") if name != DEFAULT_STRATEGY else None
        return {"strategy": name, "windows_won_frac": frac}
    return get_or_refresh_cache(STRATEGY_CACHE_PATH, ttl_hours, _compute, key=ticker)["strategy"]


def is_strategy_cached(ticker: str, ttl_hours: float = STRATEGY_CACHE_TTL_HOURS) -> bool:
    try:
        cache = load_json_cache(STRATEGY_CACHE_PATH)
        entry = cache.get(ticker)
        if not entry:
            return False
        # 2026-09-16: was pd.Timestamp.now().timestamp() -- same bug data_loader.py's
        # own cache already had fixed. See clock.py's own docstring.
        return (clock.utc_now_epoch() - entry.get("ts", 0)) / 3600 < ttl_hours
    except Exception:
        return False


def main():
    p = argparse.ArgumentParser(description="Script 62 — per-ticker trading-strategy selector "
                                              "(7-way, walk-forward paired-bootstrap validated)")
    p.add_argument("--tickers", nargs="*", default=None, metavar="T",
                   help="Restrict to a subset. Default: full universe.")
    p.add_argument("--no-cache", action="store_true",
                   help="Force recompute even if a fresh cache entry exists.")
    p.add_argument("--no-png", action="store_true",
                   help="Skip saving a dashboard PNG per freshly-computed ticker to "
                        f"{GALLERY_DIR} (2026-09-12, on by default -- explicit user request "
                        "to review results visually). Cached tickers never get a PNG "
                        "regenerated regardless of this flag (no equity curves to plot without "
                        "re-running the backtest, which defeats the point of the cache).")
    args = p.parse_args()

    print("=" * 70)
    print("PER-TICKER STRATEGY SELECTION (7-way, Bonferroni-bootstrap validated)")
    print("=" * 70)

    if not _r16.TRADE_PLANNER_AVAILABLE:
        print("\n  17_trade_planner.py not importable -- cannot run this comparison "
              "(TradePlanner is the required default).")
        return

    universe = dl.SYMBOLS or dl.COMMON_SYMBOLS
    if args.tickers:
        # FIXED 2026-09-12 (real gap, hit live repeatedly today): explicitly-named
        # tickers used to require already being a key in the dynamic top-N-liquidity
        # universe dict, silently dropping anything that had rotated out that day
        # (ATOM specifically, more than once) even though the user asked for it by
        # name. Falls back to the same f"{t}/USDC:USDC" convention every other
        # direct-fetch call site in this suite already uses when a ticker isn't in
        # COMMON_SYMBOLS either -- an explicit ask should be resolved, not silently
        # filtered against a liquidity list that changes day to day.
        universe = {t: (universe.get(t) or dl.COMMON_SYMBOLS.get(t) or f"{t}/USDC:USDC")
                    for t in args.tickers}

    n_candidates = len(_r16.STRATEGIES) - 1
    print(f"\n  Universe: {len(universe)} ticker(s). Default (untested/not significant): "
          f"{DEFAULT_STRATEGY}.")
    print(f"  {n_candidates} candidate(s) vs default. A candidate must win >= "
          f"{WINDOW_MAJORITY_FRACTION:.0%} of {N_WALKFORWARD_SPLITS} separate sequential "
          f"windows before its pooled edge is even bootstrap-tested (base CI {SIGNIFICANCE_CI:.0%}).\n")

    results = {}
    t_start = time.time()
    for i, (ticker, symbol) in enumerate(universe.items(), 1):
        if not args.no_cache and is_strategy_cached(ticker):
            cache = load_json_cache(STRATEGY_CACHE_PATH)
            name = cache[ticker]["value"]["strategy"]
            print(f"  [{i}/{len(universe)}] {ticker:8s} -> {name:16s} (cached)")
            results[ticker] = name
            continue

        df = dl.fetch_ohlcv(symbol)
        t0 = time.time()
        name, sig = best_strategy_for_ticker(ticker, df)
        # windows_won_frac (2026-09-12, evidence-based follow-up): how
        # cleanly the winner cleared the cross-period consistency check --
        # 0.75 (barely, at the WINDOW_MAJORITY_FRACTION floor) to 1.0
        # (won every window). Persisted now, not just printed, so
        # 17_trade_planner.py's live override can size conviction off how
        # STRONG the evidence actually was instead of one flat number
        # for every validated switch regardless of margin. None for the
        # default (nothing to scale -- it's not an "override" at all).
        frac = sig.get("winner_windows_won_frac") if name != DEFAULT_STRATEGY else None
        cache_value = {"strategy": name, "windows_won_frac": frac}
        get_or_refresh_cache(STRATEGY_CACHE_PATH, STRATEGY_CACHE_TTL_HOURS,
                              lambda v=cache_value: v, key=ticker)
        results[ticker] = name
        if not args.no_png and sig.get("equity_curves"):
            save_dashboard_png(ticker, df, sig["equity_curves"])
        dt = time.time() - t0
        if sig["tested"]:
            sig_winners = [f"{n} (won {c['windows_won']} windows) [{c['edge_ci'][0]:+.5f},{c['edge_ci'][1]:+.5f}]"
                           for n, c in sig["candidates"].items() if c["significant"]]
            extra = f"  significant: {', '.join(sig_winners)}" if sig_winners else "  no candidate beat the default"
            naive_name = sig.get("naive_winner")
            naive_ret = sig["naive_returns"].get(naive_name) if naive_name else None
            agree = " (agrees with validated)" if naive_name == name else " (does NOT survive correction)"
            naive_str = (f"  |  naive backtest table would say: {naive_name} ({naive_ret:+.1f}%){agree}"
                         if naive_name else "")
            print(f"  [{i}/{len(universe)}] {ticker:8s} -> {name:16s}{extra}  ({dt:.0f}s){naive_str}")
        else:
            print(f"  [{i}/{len(universe)}] {ticker:8s} -> {name:16s}  (untested -- insufficient data)  ({dt:.0f}s)")

    print(f"\n  Done in {time.time() - t_start:.0f}s.")
    from collections import Counter
    counts = Counter(results.values())
    print(f"\n  Final split: {dict(counts)}, out of {len(results)} ticker(s).")
    n_default = counts.get(DEFAULT_STRATEGY, 0)
    print(f"  {n_default}/{len(results)} stayed on the default ({DEFAULT_STRATEGY}) -- "
          f"no other strategy proved a validated edge for them.")
    print(f"  Cached to {STRATEGY_CACHE_PATH} (TTL {STRATEGY_CACHE_TTL_HOURS/24:.0f} days).")
    print("\n  This cache IS live: 17_trade_planner.generate_plan()'s _get_strategy_override()")
    print("  reads it automatically (read-only) for the MEANREVERT engine whenever an entry is")
    print("  fresh. Momentum is out of scope entirely (see module docstring). There is no")
    print("  automatic refresh -- run this script again before the TTL lapses (weekly) or the")
    print("  live bot silently falls back to the default (TradePlanner) for every ticker once")
    print("  every entry goes stale.")
    print("\nPer-ticker strategy selection complete.")


if __name__ == "__main__":
    main()
