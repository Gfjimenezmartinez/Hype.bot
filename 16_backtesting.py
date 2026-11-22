"""
================================================================
Script 16 — Backtesting Engine
================================================================
Event-driven backtester that tests multiple strategies on each
asset and compares vs buy-and-hold.

Strategies:
  1. MA Crossover (trend-following)
  2. Mean-Reversion (Bollinger Band bounce)
  3. Quantile Breakout (distribution-based)
  4. Regime-Conditioned (uses Script 15's regime labels)
  5. ML Forecast (walk-forward wrapper around Script 25's confidence-
     gated logistic regression -- puts its signal through the same
     commission/slippage/Sharpe/drawdown gauntlet as the other 4)

Metrics: total return, Sharpe, max drawdown, win rate, profit
factor, trade count.  Equity curve + drawdown plot.
================================================================
"""

import functools
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from contextlib import contextmanager
import warnings
warnings.filterwarnings("ignore")

import clock
from data_loader import (load_all_assets, LOOKBACK_DAYS, format_price,
                          fetch_intraday, fetch_ohlcv, SYMBOLS, COMMON_SYMBOLS,
                          get_or_refresh_cache, load_json_cache, CACHE_DIR)

from importlib import import_module as _im

try:
    _r15 = _im("15_regime_detection")
    detect_regime = _r15.detect_regime
    REGIME_NAMES = _r15.REGIME_NAMES
    REGIME_AVAILABLE = True
except Exception:
    REGIME_AVAILABLE = False
    REGIME_NAMES = {0: "Low-Vol Trend", 1: "Mean-Revert", 2: "Crisis"}

try:
    _r25 = _im("25_ml_forecast_signal")
    get_ml_signal = _r25.get_ml_signal
    ML_AVAILABLE = True
except Exception:
    ML_AVAILABLE = False

try:
    _r17 = _im("17_trade_planner")
    generate_plan = _r17.generate_plan
    TRADE_PLANNER_AVAILABLE = True
except Exception:
    TRADE_PLANNER_AVAILABLE = False

PLOT_STYLE = "seaborn-v0_8-darkgrid"

COMMISSION  = 0.00045   # Hyperliquid base taker (2026-10-28; was 0.001, ~2x real, which biased
SLIPPAGE    = 0.0002    # the strategy selector against higher-turnover strategies). Slippage
                        # matches the research studies' COST_PER_SIDE = 0.00045 + 0.0002.
INITIAL_CAP = 100_000

# The ML strategy calibrates on its OWN bars rather than the daily `df` every
# other strategy in this file trades on -- LOOKBACK_DAYS' ~300 daily rows left
# several tickers stuck at 0-3 trades for the whole backtest (not enough
# history to calibrate a confidence threshold reliably). Which bar interval
# is actually best varies by asset category (majors like BTC/ETH/XRP skewed
# toward weekly in a live sweep, younger/more volatile alts toward hourly) --
# see Script 25's select_best_timeframe/get_cached_best_timeframe, cached
# once/day since it's a slow-moving property, not recomputed per call.
# Execution/measurement still happen on the daily timeline (see
# strat_ml_forecast) so backtest()'s and calc_metrics()' sqrt(365)
# annualization stays valid for every strategy regardless of what interval
# the ML strategy itself calibrated on.
ML_STRATEGY_CONFIG = {
    "1h": {"window": 1500, "refit_every": 120, "min_history": 300},   # ~62-day
                                                                        # window, refit
                                                                        # every 5 days
    "1d": {"window": 400,  "refit_every": 5,   "min_history": 150},   # ~13-month
                                                                        # window, refit
                                                                        # every 5 days
    "1w": {"window": 150,  "refit_every": 2,   "min_history": 130},   # ~2.9-year
                                                                        # window, refit
                                                                        # every 2 weeks
}
# refit_every above is a FLOOR, not the actual cadence -- a fixed "every 5 days"
# on a "1d"-selected major with ~2000 raw rows (BTC/ETH/AAVE/SOL all have that
# much daily history) means ~370 refits/ticker, each running ~7 internal
# logistic fits (get_ml_signal's confidence-threshold CV) -- this was the
# actual cause of a 12.7-minute full-suite run. Scaling refit_every to the
# available history keeps a hard ceiling per ticker regardless of how much
# data it has, so runtime stays well inside the ~10-minute budget an
# automated/scheduled run needs.
ML_MAX_REFITS_PER_TICKER = 20   # was 40 -- halved again once the full suite grew to 34
                                 # scripts (this strategy alone was ~237s of Script 16's
                                 # 277s); still enough refit checkpoints for a meaningful
                                 # walk-forward evaluation, just a coarser cadence

# Timeframe testing (2026-07-27): which of STRATEGIES is safe to run on
# non-daily bars. MLForecast/TradePlanner both have daily-tuned internals
# well beyond just annualization (GARCH/Kalman/regime-HMM/LQR hyperparameters
# throughout 17_trade_planner.py and its sub-modules) that would need their
# own separate audit before a 1h/4h backtest of either could be trusted --
# out of scope here. The other four only use bar-count windows (fast/slow/
# lookback/vol_window), which are already interval-agnostic by construction.
BAR_AGNOSTIC_STRATEGIES = ("MA_Cross", "MeanRevert", "Quantile", "RegimeCond")

PERIODS_PER_YEAR = {"1h": 365 * 24, "4h": 365 * 6, "1d": 365}   # for calc_metrics()

QUANTILE_STRATEGY_CONFIG = {   # strat_quantile's refit_every per interval -- same
    "1h": {"refit_every": 4},   # refit-cadence-with-a-ceiling idea as ML_STRATEGY_CONFIG/
    "4h": {"refit_every": 2},   # TRADE_PLANNER_CONFIG above, tuned separately since the
    "1d": {"refit_every": 1},   # quantile fit itself is much cheaper than either of those.
}


# ============================================================
# Strategy Signals — each returns array of +1 / -1 / 0
# ============================================================
def strat_ma_crossover(df, fast=10, slow=30):
    close = df["close"].values
    ma_f  = pd.Series(close).rolling(fast).mean().values
    ma_s  = pd.Series(close).rolling(slow).mean().values
    sig   = np.zeros(len(close))
    for i in range(slow, len(close)):
        if ma_f[i] > ma_s[i]:
            sig[i] = 1
        elif ma_f[i] < ma_s[i]:
            sig[i] = -1
    return sig


def strat_mean_reversion(df, window=20, n_std=2.0):
    close = df["close"].values
    ma    = pd.Series(close).rolling(window).mean().values
    std   = pd.Series(close).rolling(window).std().values
    sig   = np.zeros(len(close))
    for i in range(window, len(close)):
        upper = ma[i] + n_std * std[i]
        lower = ma[i] - n_std * std[i]
        if close[i] < lower:
            sig[i] = 1
        elif close[i] > upper:
            sig[i] = -1
        else:
            sig[i] = sig[i - 1] * 0.5
    sig = np.sign(sig)
    return sig


QUANTILE_FULL_EVAL_MAX_SPAN = 500     # up to this many bars: evaluate every bar (see strat_quantile)
QUANTILE_MAX_REFITS_PER_TICKER = 50   # same refit-cadence-with-a-ceiling idea as
                                        # TRADE_PLANNER_MAX_REFITS_PER_TICKER/ML_MAX_REFITS_
                                        # PER_TICKER above -- a fixed small refit_every on a
                                        # long intraday history (e.g. 2000+ 4h bars) would
                                        # otherwise take minutes PER TICKER. 50 refits/ticker
                                        # keeps this strategy's contribution bounded regardless
                                        # of history length. See _quantile_backtest_speed_guard()
                                        # just below for the bigger cost this is paired with.


@contextmanager
def _quantile_backtest_speed_guard():
    """Temporarily disables 17_trade_planner.py's DENSITY_FIT_AVAILABLE
    for a strat_quantile() backtest run. NOT a lookahead concern like
    trade_planner_lookahead_guard() above (Script 1's fit_distributions()
    only ever uses the historical window already passed to it, exactly
    like the narrow 4-distribution fallback fit does) -- purely a runtime
    one: measured 299 4h bars at refit_every=2 taking 17-30s with the
    richer 8-distribution fit enabled, entirely from repeated scipy MLE
    fits (a couple of the extra candidates, GenPareto/ExpWeibull, converge
    slowly and unpredictably on noisy return windows) -- multiplies into
    minutes per ticker across a real intraday history even with
    QUANTILE_MAX_REFITS_PER_TICKER capping the refit count. The live path
    (generate_plan(), refit once per --loop cycle) pays this cost gladly
    for the better quantile estimate; a tight per-bar backtest loop can't."""
    original = _r17.DENSITY_FIT_AVAILABLE
    _r17.DENSITY_FIT_AVAILABLE = False
    try:
        yield
    finally:
        _r17.DENSITY_FIT_AVAILABLE = original


def strat_quantile(df, lookback=60, refit_every=1, full_eval=False):
    """Bar-agnostic backtest of Script 17's actual LIVE quantile-extreme
    mean-reversion rule (17_trade_planner.py's generate_plan(),
    regime_id==1 branch: this bar's REALIZED return at/beyond the
    10th/90th percentile of the recent return distribution, vetoed by
    detect_trend()). Reuses 17_trade_planner.py's own
    quantile_extreme_signal() (fixed 2026-07-27: the version this replaced
    compared PRICE against a price level built from that same price --
    circular, structurally almost-never-true; quantile_extreme_signal()
    compares realized return to return quantile directly, same unit both
    sides) and detect_trend() directly rather than reimplementing either.
    Also picks up Script 1's richer AIC/BIC distribution fit automatically
    (inside quantile_extreme_signal() itself), same as the live path.

    refit_every: FLOOR on bars between re-fitting the distribution/trend
    (default 1 = every bar, matching today's exact granularity for existing
    daily callers, which have far fewer bars than an intraday history) --
    actual cadence scales up to respect QUANTILE_MAX_REFITS_PER_TICKER on
    longer histories, same pattern as strat_trade_planner()'s
    TRADE_PLANNER_CONFIG/TRADE_PLANNER_MAX_REFITS_PER_TICKER above."""
    if not TRADE_PLANNER_AVAILABLE:
        return np.zeros(len(df))
    close   = df["close"].values
    returns = df["log_return"].dropna()
    n       = len(close)
    sig     = np.zeros(n)
    current = 0.0

    span = n - lookback
    # Only thin out refits on long (intraday) histories. The rule fires on ONE
    # bar's realized return, so sampling every k-th bar decides which extremes
    # are even seen: on 1y of daily bars (k=6) shifting the window start by one
    # day swung HYPE -46%..+3% and BTC -21%..+11% (2026-11-22). Every-bar
    # evaluation is stable (BTC -3.1% all shifts) at ~50s/ticker. Opt-in via
    # full_eval so the LIVE bot's daily timeframe selection
    # (get_cached_quantile_timeframe, ~56 coins) keeps its old speed.
    if span > 0 and not (full_eval and span <= QUANTILE_FULL_EVAL_MAX_SPAN):
        refit_every = max(refit_every, span // QUANTILE_MAX_REFITS_PER_TICKER)

    with _quantile_backtest_speed_guard():
        for i in range(lookback, n):
            if (i - lookback) % refit_every == 0:
                window_returns = returns[returns.index <= df.index[i]]   # up to and including bar i -- no lookahead
                current = 0.0
                try:
                    qsig = _r17.quantile_extreme_signal(window_returns, lookback=lookback)
                    trend, _ = _r17.detect_trend(close[:i + 1])
                except Exception:
                    qsig, trend = {"direction": None}, "NEUTRAL"
                if qsig["direction"] == "LONG" and trend != "BEARISH":
                    current = 1.0
                elif qsig["direction"] == "SHORT" and trend != "BULLISH":
                    current = -1.0
            sig[i] = current
    return sig


# ============================================================
# Quantile rule: auto-pick each ticker's best interval (2026-07-27)
# ============================================================
# Mirrors 25_ml_forecast_signal.py's get_cached_best_timeframe pattern
# exactly (same generic data_loader.get_or_refresh_cache helper, same 24h
# TTL, same per-symbol JSON cache, same "fall back to 1d" contract) -- kept
# HERE rather than in 17_trade_planner.py because this module already owns
# strat_quantile/backtest/calc_metrics AND already imports 17_trade_planner
# (_r17 above); the reverse import would be circular. Unlike Script 25's
# evaluator (held-out classification accuracy, no backtest involved), this
# one scores each candidate interval by actual walk-forward Sharpe -- this
# rule already has a direct P&L simulation available via strat_quantile/
# backtest/calc_metrics, so there's no need for an accuracy proxy.
QUANTILE_TIMEFRAME_CANDIDATES = ("1h", "4h", "1d")
QUANTILE_TIMEFRAME_MIN_TRADES = 5   # a Sharpe from 1-2 trades isn't trustworthy enough to crown a winner


def evaluate_quantile_timeframe(symbol, interval):
    """Backtest strat_quantile at one candidate interval and report its
    walk-forward Sharpe/trade count. Returns {"available": False} on
    insufficient data rather than raising -- same contract as Script 25's
    evaluate_timeframe."""
    df = fetch_ohlcv(symbol, LOOKBACK_DAYS) if interval == "1d" else fetch_intraday(symbol, interval=interval)
    if df is None or len(df) < 90:
        return {"available": False, "sharpe": None, "n_trades": 0}

    cfg = QUANTILE_STRATEGY_CONFIG.get(interval, {"refit_every": 1})
    sig = strat_quantile(df, refit_every=cfg["refit_every"])
    equity, trades = backtest(df, sig)
    metrics = calc_metrics(equity, df, periods_per_year=PERIODS_PER_YEAR.get(interval, 365))
    return {"available": True, "sharpe": metrics["sharpe"], "n_trades": len(trades)}


def select_best_quantile_timeframe(symbol, candidates=QUANTILE_TIMEFRAME_CANDIDATES,
                                    min_trades=QUANTILE_TIMEFRAME_MIN_TRADES):
    """Evaluates every candidate interval for `symbol` and returns
    (best_interval_or_None, {interval: evaluate_quantile_timeframe(...) result}).
    A candidate is only eligible to win if it's available, cleared
    min_trades (same small-sample guard as Script 25's coverage check,
    applied here to trade count instead of prediction coverage), AND has a
    POSITIVE Sharpe (2026-07-31 fix, see below) -- `max()` over eligible
    candidates only picks the best of what's left, it was never checking
    whether that "best" was actually good.

    2026-07-31 fix, confirmed on real data (64-ticker sweep): the
    min_trades filter alone let a candidate "win" purely by being the ONLY
    one with enough trades, regardless of whether it was actually
    profitable -- e.g. NEAR's 4h candidate won with Sharpe -1.67 (a real
    historical loser) simply because 1h/1d didn't clear 5 trades. 10/37
    tickers with an active (non-1d) override had this exact problem.

    First attempt at a fix (requiring the winner to beat 1d's OWN Sharpe,
    not just clear min_trades) was tried and rejected after the same
    sweep: 1d bars are much coarser than 1h/4h over the same lookback
    window, so 1d itself almost never clears min_trades either --
    baseline_1d_sharpe came back unmeasurable for ALL 37 overrides, so
    that rule would have reverted the 27 genuinely good overrides (e.g.
    ETHFI +3.45, BOME +2.21, KAITO +1.94) right along with the 10 bad
    ones. A plain `sharpe > 0` floor -- no dependency on 1d's own trade
    count -- catches exactly the 10 real problems and leaves the 27 good
    overrides untouched."""
    results = {}
    for interval in candidates:
        try:
            results[interval] = evaluate_quantile_timeframe(symbol, interval)
        except Exception as e:
            results[interval] = {"available": False, "sharpe": None, "n_trades": 0, "error": str(e)}

    eligible = {tf: r for tf, r in results.items()
                if r.get("available") and r.get("n_trades", 0) >= min_trades
                and r.get("sharpe") is not None and r["sharpe"] > 0}
    best = max(eligible, key=lambda tf: eligible[tf]["sharpe"]) if eligible else None
    return best, results


QUANTILE_TIMEFRAME_CACHE_PATH = os.path.join(CACHE_DIR, "quantile_best_timeframe.json")
QUANTILE_TIMEFRAME_CACHE_TTL_HOURS = 24.0


def get_cached_quantile_timeframe(symbol: str, ttl_hours: float = QUANTILE_TIMEFRAME_CACHE_TTL_HOURS) -> str:
    """Cached wrapper around select_best_quantile_timeframe(). Falls back
    to "1d" if no candidate clears the eligibility bar -- daily bars are
    the suite's original, most-tested default. Which interval works best
    for a ticker is a slow-moving property (driven by typical vol/listing
    age, not today's price action), so a 24h TTL avoids re-running the
    full 3-interval backtest sweep on every call."""
    def _compute():
        best, _ = select_best_quantile_timeframe(symbol)
        return best or "1d"
    return get_or_refresh_cache(QUANTILE_TIMEFRAME_CACHE_PATH, ttl_hours, _compute, key=symbol)


def is_quantile_timeframe_cached(symbol: str, ttl_hours: float = QUANTILE_TIMEFRAME_CACHE_TTL_HOURS) -> bool:
    """True if get_cached_quantile_timeframe(symbol) would return instantly
    (a fresh cache hit) rather than trigger the full 3-interval backtest
    sweep (measured 2026-07-28: ~15-60s per ticker). 30_live_executor.py
    uses this to bound how many NEW (cache-miss) sweeps run per --loop
    cycle -- caught for real: a cold cache across a ~57-ticker universe
    blocked a live cycle for 15+ minutes before this existed, since the
    per-ticker loop was calling get_cached_quantile_timeframe() for every
    ticker unconditionally. Never raises -- a corrupt/missing cache file
    just means "not cached," same as a genuine miss."""
    try:
        cache = load_json_cache(QUANTILE_TIMEFRAME_CACHE_PATH)
        entry = cache.get(symbol)
        if not entry:
            return False
        # 2026-09-16: was pd.Timestamp.now().timestamp() -- same bug data_loader.py's
        # own cache already had fixed (treats local wall-clock as if it were UTC,
        # making a stale cache look fresher than it is). See clock.py's own docstring.
        return (clock.utc_now_epoch() - entry.get("ts", 0)) / 3600 < ttl_hours
    except Exception:
        return False


def strat_regime_conditioned(df, fast=10, slow=30, vol_window=20):
    """MA crossover in low-vol, mean-revert in high-vol, flat in crisis."""
    close   = df["close"].values
    returns = df["log_return"].values
    vol     = pd.Series(returns).rolling(vol_window).std().values
    vol_q   = pd.Series(vol).rolling(120).rank(pct=True).values

    ma_sig  = strat_ma_crossover(df, fast, slow)
    mr_sig  = strat_mean_reversion(df, vol_window, 2.0)

    sig = np.zeros(len(close))
    for i in range(max(120, slow), len(close)):
        if np.isnan(vol_q[i]):
            continue
        if vol_q[i] > 0.85:
            sig[i] = 0
        elif vol_q[i] < 0.35:
            sig[i] = ma_sig[i]
        else:
            sig[i] = mr_sig[i]
    return sig


def strat_ml_forecast(df, ticker=None):
    """
    Walk-forward wrapper around Script 25's confidence-gated logistic
    regression. Resolves `ticker`'s empirically-best bar interval (1h/1d/1w
    -- Script 25's get_cached_best_timeframe, cached once/day) rather than
    assuming one interval fits every crypto category, fetches ITS OWN bars
    at that interval (not the daily `df` every other strategy trades on),
    then refits every ML_STRATEGY_CONFIG[interval]["refit_every"] bars on a
    sliding window (data through that bar only -- no lookahead), holding the
    signal between refits. The resulting signal is forward-filled onto
    `df`'s daily index, so execution/PnL/Sharpe/drawdown still run on the
    same daily timeline as the other 4 strategies -- only the signal's
    calibration data/interval changes.
    """
    n   = len(df)
    sig = np.zeros(n)
    if not ML_AVAILABLE or ticker is None:
        return sig

    symbol = SYMBOLS.get(ticker) or COMMON_SYMBOLS.get(ticker)
    if not symbol:
        return sig

    interval = _r25.get_cached_best_timeframe(symbol)
    cfg      = ML_STRATEGY_CONFIG.get(interval, ML_STRATEGY_CONFIG["1d"])
    limit    = _r25.TIMEFRAME_CANDIDATES.get(interval, 2000)

    bars = fetch_intraday(symbol, interval=interval, limit=limit)
    if bars is None or len(bars) < cfg["min_history"]:
        return sig

    n_b = len(bars)
    span = n_b - cfg["min_history"]
    refit_every = max(cfg["refit_every"], span // ML_MAX_REFITS_PER_TICKER) if span > 0 else cfg["refit_every"]

    signal_map = {"LONG": 1, "SHORT": -1, "FLAT": 0}
    bar_sig = np.zeros(n_b)
    current = 0.0
    for i in range(cfg["min_history"], n_b):
        if (i - cfg["min_history"]) % refit_every == 0:
            window = bars.iloc[max(0, i + 1 - cfg["window"]):i + 1]
            try:
                result  = get_ml_signal(window)
                current = signal_map.get(result["signal"], 0)
            except Exception:
                current = 0.0
        bar_sig[i] = current

    bar_series   = pd.Series(bar_sig, index=bars.index)
    daily_series = bar_series.reindex(df.index, method="ffill").fillna(0.0)
    return daily_series.values


# generate_plan() itself runs a GARCH fit + Kalman/ARIMA forecast + regime
# HMM + 10k-path Monte Carlo + LQR per call -- comparable cost to a single
# ML strategy refit above, before even counting the (disabled, see below)
# ML step. Same refit-cadence-with-a-ceiling pattern as ML_STRATEGY_CONFIG,
# tuned separately since the per-call cost profile differs.
TRADE_PLANNER_CONFIG = {"refit_every": 5, "min_history": 120}
TRADE_PLANNER_MAX_REFITS_PER_TICKER = 40   # measured ~8.5s/ticker at this cap (no ML
                                             # network fetch, unlike strat_ml_forecast) --
                                             # ~1-2min added across the full universe


@contextmanager
def trade_planner_lookahead_guard():
    """Disables the four 17_trade_planner.py globals that leak live/wall-
    clock state into a historical generate_plan() call, restoring them
    in a finally block -- extracted 2026-07-22 out of strat_trade_planner()
    below so 50_replay_engine.py's walk-forward loop applies the IDENTICAL
    fix instead of a second, independently-maintained copy (exactly the
    kind of drift that let bugs linger before). See strat_trade_planner()'s
    own docstring for why each of the four specifically leaks lookahead:
    ML_AVAILABLE (get_best_ml_signal() always live-fetches by symbol),
    ADAPTIVE_SIGNAL_WEIGHTS (reflects TODAY's predictions_log.csv track
    record), WALKFORWARD_MODEL_SELECTION / CONTROLLER_WALKFORWARD_SELECTION
    (both reflect TODAY's walk-forward-validated cache, not what was
    knowable at any historical bar)."""
    # 2026-10-05: per-THREAD override, not a module-global flip. This guard
    # also runs inside 30_live_executor's ThreadPoolExecutor (17's
    # generate_plan() calls STRATEGIES["TradePlanner"] for a per-ticker
    # strategy override), where flipping _r17's globals switched these off
    # for every concurrently-planning ticker and could race-restore them to
    # False permanently. See 17_trade_planner.override_flags().
    with _r17.override_flags(ML_AVAILABLE=False, ADAPTIVE_SIGNAL_WEIGHTS=False,
                             WALKFORWARD_MODEL_SELECTION=False,
                             CONTROLLER_WALKFORWARD_SELECTION=False):
        yield


def strat_trade_planner(df, ticker=None):
    """
    Walk-forward wrapper around Script 17's actual generate_plan() --
    the same regime + trend + quantile + forecast + LQR-leverage decision
    Script 30 executes live. Only the resulting DIRECTION (+1/-1/0) feeds
    the shared backtest() engine below, same as every other strategy here
    -- this measures whether the entry/exit LOGIC has historical edge, not
    Script 17's leverage or position sizing (this backtester always trades
    a fixed 95%-of-cash allocation, no strategy here gets to use leverage).

    Script 25's ML confirmation step is deliberately DISABLED for this
    walk-forward test: get_best_ml_signal() fetches CURRENT intraday data
    by symbol regardless of what historical window it's handed (see
    25_ml_forecast_signal.py's get_best_ml_signal -- it only falls back to
    the caller's df if the live fetch comes up short), so calling it at a
    historical bar would leak today's actual price action into that bar's
    signal. strat_ml_forecast() above already solved this the honest way
    for the ML strategy itself (manually fetching once and slicing
    historical windows); reusing generate_plan() wholesale here would
    silently reintroduce the same leak through Script 17's internal ML
    call, so it's switched off via ML_AVAILABLE instead -- this backtests
    the regime/trend/quantile/forecast/LQR core, not the ML-sharpened
    conviction on top of it.
    """
    n   = len(df)
    sig = np.zeros(n)
    if not TRADE_PLANNER_AVAILABLE or ticker is None:
        return sig

    min_history = TRADE_PLANNER_CONFIG["min_history"]
    if n < min_history:
        return sig

    span = n - min_history
    refit_every = (max(TRADE_PLANNER_CONFIG["refit_every"], span // TRADE_PLANNER_MAX_REFITS_PER_TICKER)
                   if span > 0 else TRADE_PLANNER_CONFIG["refit_every"])

    direction_map = {"LONG": 1, "SHORT": -1, "NO TRADE": 0}
    with trade_planner_lookahead_guard():
        current = 0.0
        for i in range(min_history, n):
            if (i - min_history) % refit_every == 0:
                window = df.iloc[:i + 1]   # bars up to and including i only -- no lookahead
                try:
                    plan = generate_plan(ticker, window)
                    current = direction_map.get(plan["direction"], 0)
                except Exception:
                    current = 0.0
            sig[i] = current

    return sig


def strat_trade_planner_fade(df, ticker=None):
    """2026-08-07, explicit user ask ("make me a bot that does the opposite
    of your sl tp and entry") after the live automated book showed a real
    -$76.98/19-trade record: literally the same walk-forward
    generate_plan() direction call as strat_trade_planner() above (same
    lookahead guard, same refit cadence, zero duplicated signal logic --
    only ever diverges by a sign flip), just negated. LONG plans become
    SHORT and vice versa; NO TRADE (0) stays flat either way. This is
    "trade the opposite of Script 17's own direction call" in the sense
    that actually means something testable -- entering the other side at
    the SAME signal-change bar this engine already trades on -- not a
    naive sign-flip of realized historical PnL (which just relabels the
    same fills and proves nothing about a real inverted position's own,
    different exit path). Feeding this through the SAME backtest() engine
    as every other strategy here (same commission/slippage, same hold-
    until-next-flip exit rule) is what makes this a fair, apples-to-apples
    comparison against TradePlanner rather than a hand-waved guess."""
    return -strat_trade_planner(df, ticker)


STRATEGIES = {
    "MA_Cross":   strat_ma_crossover,
    "MeanRevert": strat_mean_reversion,
    "Quantile":   functools.partial(strat_quantile, full_eval=True),   # research backtest: every bar
    "RegimeCond": strat_regime_conditioned,
}
if ML_AVAILABLE:
    STRATEGIES["MLForecast"] = strat_ml_forecast
if TRADE_PLANNER_AVAILABLE:
    STRATEGIES["TradePlanner"] = strat_trade_planner
    STRATEGIES["TradePlannerFade"] = strat_trade_planner_fade


# ============================================================
# Backtester Core
# ============================================================
def backtest(df, signals, initial_cap=INITIAL_CAP,
             commission=COMMISSION, slippage=SLIPPAGE):
    close    = df["close"].values
    n        = len(close)
    cash     = initial_cap
    position = 0.0
    equity   = np.zeros(n)
    trades   = []
    entry_price_rec = 0.0
    entry_cost_rec = 0.0
    entry_equity_rec = initial_cap

    for i in range(n):
        port_val = cash + position * close[i]
        equity[i] = max(port_val, 0.01)

        if i == 0:
            continue

        target = signals[i]
        current_pos = 1 if position > 0 else (-1 if position < 0 else 0)

        if target != current_pos:
            if position != 0:
                sell_price = close[i] * (1 - slippage * np.sign(position))
                proceeds   = position * sell_price
                cost       = abs(proceeds) * commission
                pnl        = proceeds - cost - position * entry_price_rec - entry_cost_rec   # both sides' fees
                cash      += proceeds - cost
                position   = 0.0
                trades.append({"pnl": pnl})

            if target != 0 and cash > 100:
                entry_equity_rec = cash   # flat here, so cash == account value
                alloc       = cash * 0.95
                entry_price = close[i] * (1 + slippage * target)
                shares      = (alloc / abs(entry_price)) * target
                cost        = abs(shares * entry_price) * commission
                cash       -= shares * entry_price + cost
                position    = shares
                entry_price_rec = entry_price
                entry_cost_rec  = cost

        equity[i] = cash + position * close[i]

        # Liquidation: an unlevered account can't lose more than it has. A
        # 95%-of-cash short loses everything once price roughly doubles; without
        # this the account went negative and kept trading (ZEC -139.5%, HYPE
        # maxDD -107% in the 2026-11-21 monthly digest). Wipe out and stop.
        if equity[i] <= 0:
            if position != 0:
                trades.append({"pnl": -entry_equity_rec})   # the whole account at entry is gone
            equity[i:] = 0.0
            return equity, trades

    # Close final position
    if position != 0:
        proceeds = position * close[-1] * (1 - slippage * np.sign(position))
        cost = abs(proceeds) * commission   # the forced final close pays fees too
        trades.append({"pnl": proceeds - cost - position * entry_price_rec - entry_cost_rec})
        cash += proceeds - cost
        position = 0
    equity[-1] = cash

    return equity, trades


# ============================================================
# Performance Metrics
# ============================================================
def calc_metrics(equity, df, periods_per_year=365):
    """periods_per_year defaults to 365 (crypto trades 24/7, one bar = one
    day) -- every existing daily caller is unaffected. A non-daily backtest
    (see PERIODS_PER_YEAR below) passes the bar-equivalent count instead,
    so Sharpe/vol/annualized-return stay correct at that interval instead
    of silently assuming daily bars."""
    returns  = np.diff(equity) / equity[:-1]
    returns  = returns[np.isfinite(returns)]
    total_r  = (equity[-1] / equity[0] - 1) * 100
    ann_r    = ((equity[-1] / equity[0]) ** (periods_per_year / max(len(equity) - 1, 1)) - 1) * 100   # n-1 returns
    vol      = float(np.std(returns) * np.sqrt(periods_per_year) * 100) if len(returns) > 1 else 0
    sharpe   = float(np.mean(returns) / np.std(returns) * np.sqrt(periods_per_year)) if np.std(returns) > 0 else 0

    peak     = np.maximum.accumulate(equity)
    dd       = (equity - peak) / peak
    max_dd   = float(dd.min() * 100)

    # Buy and hold comparison
    close    = df["close"].values
    bh_ret   = (close[-1] / close[0] - 1) * 100

    return {
        "total_return": total_r,
        "ann_return":   ann_r,
        "ann_vol":      vol,
        "sharpe":       sharpe,
        "max_drawdown": max_dd,
        "buy_hold":     bh_ret,
        "alpha":        total_r - bh_ret,
    }


def trade_stats(trades):
    if not trades:
        return {"n_trades": 0, "win_rate": 0, "profit_factor": 0}
    pnls    = [t.get("pnl", 0) for t in trades if "pnl" in t]
    wins    = [p for p in pnls if p > 0]
    losses  = [p for p in pnls if p < 0]
    n       = len(pnls)
    wr      = len(wins) / n * 100 if n > 0 else 0
    pf      = sum(wins) / abs(sum(losses)) if losses else float("inf")
    return {"n_trades": n, "win_rate": wr, "profit_factor": round(pf, 2)}


# ============================================================
# Plotting
# ============================================================
def plot_backtest(ticker, df, results):
    plt.style.use(PLOT_STYLE)
    fig = plt.figure(figsize=(16, 10))
    gs  = GridSpec(3, 2, figure=fig, hspace=0.40, wspace=0.30)

    colors = {"MA_Cross": "royalblue", "MeanRevert": "darkorange",
              "Quantile": "teal", "RegimeCond": "purple", "MLForecast": "crimson",
              "TradePlanner": "forestgreen", "TradePlannerFade": "firebrick"}

    # [0,0:1] Equity curves
    ax0 = fig.add_subplot(gs[0, :])
    bh  = df["close"].values / df["close"].values[0] * INITIAL_CAP
    ax0.plot(df.index, bh, color="gray", lw=1, alpha=0.6, label="Buy & Hold")
    for name, res_tuple in results.items():
        equity = res_tuple[0]
        ax0.plot(df.index, equity, color=colors.get(name, "black"),
                 lw=1.5, label=name)
    ax0.set_ylabel("Portfolio Value ($)")
    ax0.legend(fontsize=8)
    ax0.set_title(f"{ticker} — Strategy Equity Curves", fontsize=11)
    ax0.grid(alpha=0.3)

    # [1,0] Drawdown
    ax1 = fig.add_subplot(gs[1, 0])
    for name, res_tuple in results.items():
        equity = res_tuple[0]
        peak = np.maximum.accumulate(equity)
        dd   = (equity - peak) / peak * 100
        ax1.plot(df.index, dd, color=colors.get(name, "black"), lw=1, label=name)
    ax1.set_ylabel("Drawdown (%)")
    ax1.legend(fontsize=7)
    ax1.set_title("Drawdown", fontsize=10)
    ax1.grid(alpha=0.3)

    # [1,1] Returns bar chart
    ax2    = fig.add_subplot(gs[1, 1])
    names  = list(results.keys())
    rets   = [results[n][2]["total_return"] for n in names]
    bh_r   = results[names[0]][2]["buy_hold"]
    all_n  = names + ["Buy&Hold"]
    all_r  = rets + [bh_r]
    bars_c = [colors.get(n, "gray") for n in names] + ["gray"]
    y_pos  = range(len(all_n))
    ax2.barh(y_pos, all_r, color=bars_c, alpha=0.8)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(all_n, fontsize=8)
    for i, v in enumerate(all_r):
        ax2.text(v + 0.5, i, f"{v:+.1f}%", va="center", fontsize=7)
    ax2.set_xlabel("Total Return (%)")
    ax2.set_title("Strategy Comparison", fontsize=10)
    ax2.grid(axis="x", alpha=0.3)

    # [2,0:1] Metrics table
    ax3 = fig.add_subplot(gs[2, :])
    ax3.axis("off")
    rows = []
    for name in names:
        m  = results[name][2]
        ts = results[name][3] if len(results[name]) > 3 else {}
        rows.append([
            name,
            f"{m['total_return']:+.1f}%",
            f"{m['ann_return']:+.1f}%",
            f"{m['ann_vol']:.1f}%",
            f"{m['sharpe']:.2f}",
            f"{m['max_drawdown']:.1f}%",
            f"{m['alpha']:+.1f}%",
            f"{ts.get('n_trades', '?')}",
            f"{ts.get('win_rate', 0):.0f}%",
        ])
    rows.append([
        "Buy & Hold",
        f"{bh_r:+.1f}%", "-", "-", "-", "-", "-", "-", "-",
    ])
    table = ax3.table(
        cellText=rows,
        colLabels=["Strategy", "Return", "Ann.Ret", "Ann.Vol",
                   "Sharpe", "MaxDD", "Alpha", "Trades", "Win%"],
        loc="center", cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(8)
    table.scale(1.0, 1.5)
    ax3.set_title(f"{ticker} — Performance Metrics", fontsize=10, pad=15)

    fig.suptitle(f"{ticker} — Backtesting Dashboard", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.show()


# ============================================================
# Main
# ============================================================
def main(interval="1d", plot=True):
    """interval: "1d" (default, today's exact behavior, unchanged) or a
    non-daily ccxt timeframe string ("1h"/"4h"/...) for timeframe testing
    (2026-07-27) -- fetches via data_loader.fetch_intraday() instead of the
    daily load_all_assets(), and restricts to BAR_AGNOSTIC_STRATEGIES (see
    that constant's comment for why MLForecast/TradePlanner are excluded).
    plot=False skips the blocking plt.show() per ticker -- useful when
    comparing several intervals back to back rather than reviewing one
    interactively."""
    active_strategies = (STRATEGIES if interval == "1d"
                          else {k: v for k, v in STRATEGIES.items() if k in BAR_AGNOSTIC_STRATEGIES})
    periods_per_year = PERIODS_PER_YEAR.get(interval, 365)
    quantile_refit_every = QUANTILE_STRATEGY_CONFIG.get(interval, {}).get("refit_every", 1)

    print("=" * 65)
    print("BACKTESTING ENGINE")
    print(f"Interval: {interval}")
    print(f"Strategies: {', '.join(active_strategies.keys())}")
    if interval != "1d":
        skipped = [k for k in STRATEGIES if k not in active_strategies]
        if skipped:
            print(f"Skipped (daily-tuned internals, not audited for non-daily bars): {', '.join(skipped)}")
    print(f"Commission: {COMMISSION*100:.2f}%  Slippage: {SLIPPAGE*100:.2f}%")
    print(f"Initial Capital: ${INITIAL_CAP:,.0f}")
    print("=" * 65)

    if interval == "1d":
        assets_data = load_all_assets(period_days=LOOKBACK_DAYS)
    else:
        print(f"\nFETCHING INTRADAY MARKET DATA  ({interval}, Hyperliquid / ccxt)")
        symbols = SYMBOLS or COMMON_SYMBOLS
        assets_data = {}
        for name, symbol in symbols.items():
            df = fetch_intraday(symbol, interval=interval)
            if df is not None and len(df) >= 60:
                assets_data[name] = df
                print(f"  ✓ {name:<10} {symbol:<18} {len(df):>5} bars  close={format_price(df['close'].iloc[-1])}")
            else:
                print(f"  ✗ {name:<10} {symbol:<18} insufficient bars — skipped")
        print(f"\n  Loaded {len(assets_data)} / {len(symbols)} assets.\n")

    all_summary = []

    for ticker, df in assets_data.items():
        print(f"\n{'─'*50}")
        regime_str = ""
        if REGIME_AVAILABLE:
            try:
                rid, rname, _ = detect_regime(df, ticker=ticker)
                regime_str = f"  [{rname}]"
            except Exception:
                pass
        print(f"  {ticker}   {format_price(df['close'].iloc[-1])}{regime_str}")
        print(f"{'─'*50}")

        try:
            results = {}
            for name, strat_fn in active_strategies.items():
                if name in ("MLForecast", "TradePlanner", "TradePlannerFade"):
                    signals = strat_fn(df, ticker)
                elif name == "Quantile" and interval != "1d":
                    signals = strat_fn(df, refit_every=quantile_refit_every)
                else:
                    signals = strat_fn(df)
                equity, trades = backtest(df, signals)
                metrics = calc_metrics(equity, df, periods_per_year=periods_per_year)
                tstats  = trade_stats(trades)

                results[name] = (equity, trades, metrics, tstats)

                alpha_str = f"{metrics['alpha']:+.1f}%"
                print(f"  {name:<12}: ret={metrics['total_return']:+.1f}%  "
                      f"sharpe={metrics['sharpe']:.2f}  "
                      f"maxDD={metrics['max_drawdown']:.1f}%  "
                      f"alpha={alpha_str}  "
                      f"trades={tstats['n_trades']}")

            bh = (df["close"].iloc[-1] / df["close"].iloc[0] - 1) * 100
            print(f"  {'Buy&Hold':<12}: ret={bh:+.1f}%")

            best = max(results.items(), key=lambda x: x[1][2]["total_return"])
            all_summary.append({
                "Ticker": ticker,
                "Best": best[0],
                "Return%": f"{best[1][2]['total_return']:+.1f}",
                "Sharpe": f"{best[1][2]['sharpe']:.2f}",
                "MaxDD%": f"{best[1][2]['max_drawdown']:.1f}",
                "Alpha%": f"{best[1][2]['alpha']:+.1f}",
                "BuyHold%": f"{bh:+.1f}",
            })

            if plot:
                plot_backtest(ticker, df, results)

        except Exception as e:
            print(f"  Error: {e}")

    if all_summary:
        print("\n" + "=" * 65)
        print("BACKTESTING SUMMARY — BEST STRATEGY PER ASSET")
        print("=" * 65)
        print(pd.DataFrame(all_summary).to_string(index=False))

        strat_wins = {}
        for s in all_summary:
            b = s["Best"]
            strat_wins[b] = strat_wins.get(b, 0) + 1
        print(f"\n  Strategy win count:")
        for s, c in sorted(strat_wins.items(), key=lambda x: -x[1]):
            print(f"    {s}: {c}/{len(all_summary)} assets")

    print("\nBacktesting complete.")


if __name__ == "__main__":
    main()
