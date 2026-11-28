"""
================================================================
Script 29 — Live Accuracy Check (Paper-Trade + Prediction Log)
================================================================
Every other script in this suite operates on yesterday's close and
stops at "here's the plan" -- there was no way to see whether the
suite's calls actually hold up once real time passes. This script
closes that loop, acting as the paper-trading layer for an AI bot that
would otherwise place these trades for real:

  1. PREDICTION LOG: every run appends today's ML signal call (Script
     25's get_best_ml_signal -- a clean, single-bar-ahead, easy-to-grade
     claim) to predictions_log.csv, keyed to the close it was made from.
     The next time this script runs (once that ticker's next close is
     in the cache), it grades yesterday's logged calls against the
     realized close-to-close return and reports a running hit rate --
     an actual, growing track record instead of a one-off in-sample
     accuracy number.

  2. PAPER TRADE LOG: every actionable (LONG/SHORT) plan from Script 17
     gets logged to trade_outcomes_log.csv as an OPEN paper position
     (entry/SL1/SL2/TP1/TP2, no real capital). Each run walks forward
     through newly-available daily High/Low and resolves any trade
     whose stop or target has been touched (SL checked before TP on a
     day both could plausibly have hit -- daily OHLC can't tell us the
     intraday order, so the conservative assumption is the worse
     outcome), or times out after Script 17's HORIZON_DAYS.

  3. LIVE SNAPSHOT: fetches each ticker's current price (Hyperliquid
     ticker last/close, not a full OHLCV bar -- Hyperliquid's ticker
     endpoint doesn't populate intraday open/high/low the way a
     yfinance-style equities quote does) and checks it against today's
     plan.

No real orders are ever placed -- this is a paper-trading / track-
record tool, not an execution layer. There is no live-order-placement
code anywhere in this suite.
================================================================
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")   # this script saves charts to disk, never shows an
                         # interactive window -- it's meant to be run
                         # repeatedly/unattended, and a blocking plt.show()
                         # would hang that
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from datetime import datetime
from importlib import import_module as _im

import clock
from risk_guards import net_pnl
import warnings
warnings.filterwarnings("ignore")

from data_loader import (load_all_assets, LOOKBACK_DAYS, SYMBOLS, COMMON_SYMBOLS, get_all_tickers, format_price,
                         drop_forming_bar)

_r17 = _im("17_trade_planner")
generate_plan = _r17.generate_plan
HORIZON_DAYS = _r17.HORIZON_DAYS

try:
    _r28 = _im("28_pairs_trading")
    get_cached_live_pairs_signals = _r28.get_cached_live_pairs_signals
    EXIT_Z_PAIRS = _r28.EXIT_Z
    PAIRS_AVAILABLE = True
except Exception:
    PAIRS_AVAILABLE = False

SUITE_DIR = os.path.dirname(os.path.abspath(__file__))
LOG_PATH  = os.path.join(SUITE_DIR, "predictions_log.csv")
LOG_COLS  = ["date", "ticker", "ml_signal", "ml_confidence", "close_at_call",
             "plan_direction", "next_close", "realized_return", "ml_correct",
             "bayes_signal", "bayes_confidence", "bayes_correct",
             "quantile_signal", "quantile_correct",
             "max_psi", "drift_flag"]   # PSI drift monitoring (2026-07-23, see
                                          # 25_ml_forecast_signal.py::check_feature_drift) --
                                          # the only place in the repo that logs any drift
                                          # signal at all; still just the model's OUTPUT
                                          # (a summary statistic), not raw feature values
# ML track record (2026-11-24): ml_correct only grades LONG/SHORT calls, and the
# permutation-test gate in Script 25 turns almost every call FLAT, so it can't
# show whether the model is improving. These columns log the model's raw lean
# every day for ML_TRACK_TICKERS -- even on NO TRADE days, which never reach
# Script 17's ML block -- and grade it. ml_correct keeps its old meaning: Script
# 17's signal_modulator_weight("ml_correct") reads it.
LOG_COLS += ["ml_proba_up", "ml_model", "ml_test_acc", "ml_significant", "ml_interval", "ml_lean_correct"]
ML_TRACK_TICKERS = ("BTC", "ETH", "SOL", "XRP", "HYPE", "ZEC", "PAXG")   # the 7 traded assets

TRADE_LOG_PATH = os.path.join(SUITE_DIR, "trade_outcomes_log.csv")
TRADE_LOG_COLS = ["ticker", "entry_date", "direction", "entry_price", "sl1", "sl2", "tp1", "tp2",
                   "status", "exit_date", "exit_price", "return_pct", "days_held",
                   "regime", "crisis_pilot", "mfe_pct", "mae_pct"]

LIVE_LOG_PATH       = os.path.join(SUITE_DIR, "live_orders_log.csv")   # written by Script 30
LIVE_PERF_PLOT_PATH = os.path.join(SUITE_DIR, "reports", "live_performance.png")


# ============================================================
# Live Price Fetch (Hyperliquid ticker snapshot, not a full OHLCV bar)
# ============================================================
def fetch_live_price(symbol):
    """Best-effort current price via Hyperliquid's ticker endpoint
    (data_loader.get_all_tickers, ~90s in-memory cache). Returns None if
    the symbol isn't in today's snapshot."""
    try:
        tickers = get_all_tickers()
        t = tickers.get(symbol)
        if t is None:
            return None
        last = t.get("last") or t.get("close")
        return float(last) if last is not None else None
    except Exception:
        return None


def _load_csv_log(path, cols=None):
    """Shared load pattern behind every CSV log this script owns
    (predictions/trade/pairs/live) -- read if present, else an empty
    frame (typed by `cols` when the caller expects specific columns)."""
    if os.path.exists(path):
        return pd.read_csv(path)
    return pd.DataFrame(columns=cols) if cols is not None else pd.DataFrame()


# ============================================================
# Prediction Log
# ============================================================
def _load_log():
    return _load_csv_log(LOG_PATH, LOG_COLS)


def grade_pending(log_df, assets_data):
    """Fill in realized_return/ml_correct (and bayes_correct, if that call
    had a Bayesian-detection signal) for any logged rows whose next bar's
    close is now available in the cached history."""
    if log_df.empty:
        return log_df
    for c in ("ml_proba_up", "ml_lean_correct"):
        if c not in log_df.columns:
            log_df[c] = np.nan
    log_df["ml_lean_correct"] = log_df["ml_lean_correct"].astype(object)
    if "bayes_correct" not in log_df.columns:
        log_df["bayes_correct"] = np.nan
    if "quantile_correct" not in log_df.columns:
        log_df["quantile_correct"] = np.nan
    pending = log_df["realized_return"].isna()
    for idx in log_df[pending].index:
        row = log_df.loc[idx]
        ticker = row["ticker"]
        if ticker not in assets_data:
            continue
        # closed bars only (2026-11-26): the next bar is usually still forming
        # when this runs, and a partial close graded once was never revisited.
        df = drop_forming_bar(assets_data[ticker])
        call_date = pd.Timestamp(row["date"])
        after = df.index[df.index > call_date]
        if len(after) == 0:
            continue   # next close not in cache yet -- grade on a later run
        next_close = float(df.loc[after[0], "close"])
        ret = next_close / row["close_at_call"] - 1
        log_df.loc[idx, "next_close"] = next_close
        log_df.loc[idx, "realized_return"] = ret
        if row["ml_signal"] == "LONG":
            correct = ret > 0
        elif row["ml_signal"] == "SHORT":
            correct = ret < 0
        else:
            correct = np.nan   # FLAT calls aren't directional -- not gradeable
        log_df.loc[idx, "ml_correct"] = correct

        # Raw model lean (proba_up vs 0.5), graded whether or not the call
        # cleared Script 25's confidence/permutation gate -- this is the
        # number that shows if the model itself is getting better.
        p_up = pd.to_numeric(row.get("ml_proba_up"), errors="coerce")
        if pd.notna(p_up) and p_up != 0.5 and ret != 0:
            log_df.loc[idx, "ml_lean_correct"] = bool((p_up > 0.5) == (ret > 0))

        bayes_signal = row.get("bayes_signal")
        if bayes_signal == "LONG":
            log_df.loc[idx, "bayes_correct"] = ret > 0
        elif bayes_signal == "SHORT":
            log_df.loc[idx, "bayes_correct"] = ret < 0
        # else: no Bayesian-detection signal was logged for this call -- leave NaN

        quantile_signal = row.get("quantile_signal")
        if quantile_signal == "LONG":
            log_df.loc[idx, "quantile_correct"] = ret > 0
        elif quantile_signal == "SHORT":
            log_df.loc[idx, "quantile_correct"] = ret < 0
        # else: this call didn't come from the quantile-extreme branch -- leave NaN
    return log_df


def append_todays_calls(log_df, plans_with_date):
    existing_keys = (set(zip(log_df["date"].astype(str), log_df["ticker"]))
                      if not log_df.empty else set())
    new_rows = []
    for plan, bar_date in plans_with_date:
        ml = plan.get("ml") or plan.get("ml_tracked")
        if ml is None:
            continue   # NO TRADE tickers never reach Script 17's ML block (ML_TRACK_TICKERS get ml_tracked in main())
        date_str = str(pd.Timestamp(bar_date).date())
        if (date_str, plan["ticker"]) in existing_keys:
            continue
        bd = plan.get("bayes_detect")
        new_rows.append({
            "date": date_str, "ticker": plan["ticker"], "ml_signal": ml["signal"],
            "ml_confidence": ml["confidence"], "close_at_call": plan.get("close_at_call", plan["price"]),
            "plan_direction": plan["direction"], "next_close": np.nan,
            "realized_return": np.nan, "ml_correct": np.nan,
            "bayes_signal": bd["signal"] if bd else np.nan,
            "bayes_confidence": bd["confidence"] if bd else np.nan,
            "bayes_correct": np.nan,
            "quantile_signal": plan["direction"] if plan.get("quantile_signal") else np.nan,
            "quantile_correct": np.nan,
            "max_psi": ml.get("max_psi", np.nan), "drift_flag": ml.get("drift_flag", np.nan),
            "ml_proba_up": ml.get("proba_up", np.nan), "ml_model": ml.get("model_used"),
            "ml_test_acc": ml.get("recent_test_acc", np.nan), "ml_significant": ml.get("perm_significant"),
            "ml_interval": ml.get("interval_used"), "ml_lean_correct": np.nan,
        })
    if new_rows:
        log_df = pd.concat([log_df, pd.DataFrame(new_rows)], ignore_index=True)
    return log_df


# ============================================================
# Full SL/TP Paper Trade Log
# ============================================================
def _load_trade_log():
    return _load_csv_log(TRADE_LOG_PATH, TRADE_LOG_COLS)


def log_new_trades(trade_log, plans_with_date):
    existing_keys = (set(zip(trade_log["ticker"], trade_log["entry_date"].astype(str)))
                      if not trade_log.empty else set())
    new_rows = []
    for plan, bar_date in plans_with_date:
        if plan["direction"] not in ("LONG", "SHORT"):
            continue
        date_str = str(pd.Timestamp(bar_date).date())
        if (plan["ticker"], date_str) in existing_keys:
            continue
        new_rows.append({
            "ticker": plan["ticker"], "entry_date": date_str, "direction": plan["direction"],
            "entry_price": plan["entry"], "sl1": plan["sl1"], "sl2": plan["sl2"],
            "tp1": plan["tp1"], "tp2": plan["tp2"], "status": "OPEN",
            "exit_date": np.nan, "exit_price": np.nan, "return_pct": np.nan, "days_held": np.nan,
            "regime": plan.get("regime"), "crisis_pilot": plan.get("crisis_pilot", False),
        })
    if new_rows:
        trade_log = pd.concat([trade_log, pd.DataFrame(new_rows)], ignore_index=True)
    return trade_log


def resolve_open_trades(trade_log, assets_data, max_hold_days=HORIZON_DAYS):
    """
    Walks forward day-by-day through cached daily High/Low after each OPEN
    paper trade's entry_date. On any day both a stop and a target could
    plausibly have been touched, checks SL first (daily OHLC can't tell us
    the intraday order, so the conservative assumption is the worse
    outcome). Resolves to SL1_HIT/SL2_HIT/TP1_HIT/TP2_HIT, or TIMEOUT after
    max_hold_days (exit at that day's close), or leaves the row OPEN if
    not enough bars have elapsed yet.

    Also tracks MFE/MAE (Maximum Favorable/Adverse Excursion, 2026-07-29)
    along the same walk -- the best and worst price the trade reached in
    each direction before resolving (or so far, if still OPEN), as a % of
    entry price. Recomputed from entry_date every call (same as the rest of
    this function -- no incremental state), over every elapsed daily bar,
    not just the bar that ultimately resolved the trade. This is what
    actually answers "are our stops/targets sized right": MAE consistently
    running much deeper than sl1 before recovering means sl1 is too tight
    and cutting winners; MFE consistently running well past tp1 before
    pulling back means tp1 is leaving money on the table.
    """
    if trade_log.empty:
        return trade_log
    for col in ("mfe_pct", "mae_pct"):
        if col not in trade_log.columns:
            trade_log[col] = np.nan
    open_mask = trade_log["status"] == "OPEN"
    for idx in trade_log[open_mask].index:
        row = trade_log.loc[idx]
        ticker = row["ticker"]
        if ticker not in assets_data:
            continue
        df = assets_data[ticker]
        entry_date = pd.Timestamp(row["entry_date"])
        after = df.index[df.index > entry_date]
        if len(after) == 0:
            continue   # no new bars since entry yet

        direction = row["direction"]
        entry_price = float(row["entry_price"])
        sl1, sl2, tp1, tp2 = float(row["sl1"]), float(row["sl2"]), float(row["tp1"]), float(row["tp2"])

        resolved = False
        best_favorable = worst_adverse = entry_price
        for days_held, dt in enumerate(after[:max_hold_days], start=1):
            hi, lo = float(df.loc[dt, "high"]), float(df.loc[dt, "low"])
            if direction == "LONG":
                best_favorable = max(best_favorable, hi)
                worst_adverse = min(worst_adverse, lo)
            else:
                best_favorable = min(best_favorable, lo)
                worst_adverse = max(worst_adverse, hi)

            if direction == "LONG":
                if lo <= sl2:
                    status, exit_price = "SL2_HIT", sl2
                elif lo <= sl1:
                    status, exit_price = "SL1_HIT", sl1
                elif hi >= tp2:
                    status, exit_price = "TP2_HIT", tp2
                elif hi >= tp1:
                    status, exit_price = "TP1_HIT", tp1
                else:
                    continue
            else:  # SHORT
                if hi >= sl2:
                    status, exit_price = "SL2_HIT", sl2
                elif hi >= sl1:
                    status, exit_price = "SL1_HIT", sl1
                elif lo <= tp2:
                    status, exit_price = "TP2_HIT", tp2
                elif lo <= tp1:
                    status, exit_price = "TP1_HIT", tp1
                else:
                    continue

            ret = ((exit_price - entry_price) / entry_price if direction == "LONG"
                   else (entry_price - exit_price) / entry_price)
            trade_log.loc[idx, ["status", "exit_date", "exit_price", "return_pct", "days_held"]] = \
                [status, str(dt.date()), exit_price, ret, days_held]
            resolved = True
            break

        if not resolved and len(after) >= max_hold_days:
            dt = after[max_hold_days - 1]
            exit_price = float(df.loc[dt, "close"])
            ret = ((exit_price - entry_price) / entry_price if direction == "LONG"
                   else (entry_price - exit_price) / entry_price)
            trade_log.loc[idx, ["status", "exit_date", "exit_price", "return_pct", "days_held"]] = \
                ["TIMEOUT", str(dt.date()), exit_price, ret, max_hold_days]

        mfe_pct = ((best_favorable - entry_price) / entry_price if direction == "LONG"
                   else (entry_price - best_favorable) / entry_price)
        mae_pct = ((entry_price - worst_adverse) / entry_price if direction == "LONG"
                   else (worst_adverse - entry_price) / entry_price)
        trade_log.loc[idx, "mfe_pct"] = mfe_pct
        trade_log.loc[idx, "mae_pct"] = mae_pct

    return trade_log


# ============================================================
# Pairs Trading Paper Log (Script 28) — same paper-trade-lifecycle
# pattern as trade_outcomes_log.csv above, but for a market-neutral
# two-leg spread position instead of a single-asset directional one.
# Not wired into Script 30 -- nothing here places or sizes a real
# order. Structurally different from Script 17's trades (two
# correlated legs, a hedge ratio that can drift, no live SL/TP), so it
# gets its own log rather than being forced into TRADE_LOG_COLS.
# ============================================================
PAIRS_LOG_PATH = os.path.join(SUITE_DIR, "pairs_outcomes_log.csv")
PAIRS_LOG_COLS = ["pair", "ticker_a", "ticker_b", "entry_date", "direction",
                   "entry_z", "alpha", "beta", "window", "pvalue",
                   "status", "exit_date", "exit_z", "return_pct", "days_held"]
PAIRS_MAX_HOLD_MULTIPLE = 4   # timeout at window * this many days if EXIT_Z is never reached


def _load_pairs_log() -> pd.DataFrame:
    return _load_csv_log(PAIRS_LOG_PATH, PAIRS_LOG_COLS)


def log_new_pairs_trades(pairs_log, live_pairs_signals, assets_data):
    """Opens a new OPEN paper row for each screened pair with an
    actionable signal that doesn't already have an OPEN row -- same
    dedup-by-key pattern as log_new_trades, keyed on the pair name
    rather than (ticker, date) since a pairs position can span many
    days before its window-scaled timeout."""
    existing_open_pairs = (set(pairs_log.loc[pairs_log["status"] == "OPEN", "pair"])
                            if not pairs_log.empty else set())
    new_rows = []
    for sig in live_pairs_signals:
        if sig["signal"] == "FLAT" or sig["pair"] in existing_open_pairs:
            continue
        ta = sig["ticker_a"]
        # 2026-09-16: fallback was pd.Timestamp.now() -- naive LOCAL time -- risked
        # mislabeling entry_date by a day right at the UTC midnight boundary.
        bar_date = assets_data[ta].index[-1] if ta in assets_data else clock.utc_now_naive()
        new_rows.append({
            "pair": sig["pair"], "ticker_a": sig["ticker_a"], "ticker_b": sig["ticker_b"],
            "entry_date": str(pd.Timestamp(bar_date).date()), "direction": sig["signal"],
            "entry_z": sig["z_today"], "alpha": sig["alpha"], "beta": sig["beta"],
            "window": sig["window"], "pvalue": sig["pvalue"], "status": "OPEN",
            "exit_date": np.nan, "exit_z": np.nan, "return_pct": np.nan, "days_held": np.nan,
        })
    if new_rows:
        pairs_log = pd.concat([pairs_log, pd.DataFrame(new_rows)], ignore_index=True)
    return pairs_log


def resolve_open_pairs_trades(pairs_log, assets_data, max_hold_multiple=PAIRS_MAX_HOLD_MULTIPLE):
    """
    Walks forward through OPEN pairs positions using the alpha/beta/
    window FROZEN at entry (not re-estimated) -- re-estimating the
    hedge ratio after entry would silently change what position is
    being held and isn't something Script 28's own backtest does
    either. Exits on |z| < EXIT_Z (mean-reversion realized) or after
    window * max_hold_multiple days (the spread never reverted in a
    plausible multiple of its own estimated cycle -- treat as a
    failed/decoupled call rather than holding indefinitely).
    """
    if not PAIRS_AVAILABLE or pairs_log.empty:
        return pairs_log
    open_mask = pairs_log["status"] == "OPEN"
    for idx in pairs_log[open_mask].index:
        row = pairs_log.loc[idx]
        ta, tb = row["ticker_a"], row["ticker_b"]
        if ta not in assets_data or tb not in assets_data:
            continue
        dfa, dfb = assets_data[ta], assets_data[tb]
        common_idx = dfa.index.intersection(dfb.index)
        entry_date = pd.Timestamp(row["entry_date"])
        if len(common_idx) < 10 or common_idx.max() <= entry_date:
            continue   # no new bars since entry yet

        alpha, beta, window = float(row["alpha"]), float(row["beta"]), int(row["window"])
        pa = np.log(dfa.loc[common_idx, "close"].values)
        pb = np.log(dfb.loc[common_idx, "close"].values)
        spread = pd.Series(pa - (alpha + beta * pb), index=common_idx)
        roll_mean = spread.rolling(window).mean()
        roll_std = spread.rolling(window).std().replace(0, np.nan)
        z = (spread - roll_mean) / roll_std

        direction = 1 if row["direction"] == "LONG_SPREAD" else -1
        entry_spread = spread.asof(entry_date)
        after = common_idx[common_idx > entry_date]
        for dt in after:
            days_held = (dt - entry_date).days
            zt = z.loc[dt]
            exit_now, reason = False, None
            if np.isfinite(zt) and abs(zt) < EXIT_Z_PAIRS:
                exit_now, reason = True, "EXIT_Z"
            elif days_held >= window * max_hold_multiple:
                exit_now, reason = True, "TIMEOUT"
            if exit_now:
                return_pct = direction * (spread.loc[dt] - entry_spread)   # spread units
                pairs_log.loc[idx, ["status", "exit_date", "exit_z", "return_pct", "days_held"]] = \
                    [reason, str(dt.date()), zt, return_pct, days_held]
                break
    return pairs_log


# ============================================================
# Live Snapshot vs Trade Plan
# ============================================================
def snapshot_status(plan, live_price):
    if plan["direction"] == "NO TRADE" or live_price is None:
        return "-"
    d, px = plan["direction"], live_price
    if d == "LONG":
        if px <= plan["sl2"]: return "SL2 HIT (disaster)"
        if px <= plan["sl1"]: return "SL1 HIT"
        if px >= plan["tp2"]: return "TP2 HIT (full target)"
        if px >= plan["tp1"]: return "TP1 HIT"
        return "ON TRACK" if px >= plan["entry"] else "OPEN (below entry)"
    else:  # SHORT
        if px >= plan["sl2"]: return "SL2 HIT (disaster)"
        if px >= plan["sl1"]: return "SL1 HIT"
        if px <= plan["tp2"]: return "TP2 HIT (full target)"
        if px <= plan["tp1"]: return "TP1 HIT"
        return "ON TRACK" if px <= plan["entry"] else "OPEN (above entry)"


# ============================================================
# Live Trading Performance (Script 30's live_orders_log.csv -- real
# money only. Separate from the paper-trade/prediction tracking above,
# which is simulated). This is the report to check "how are we
# actually doing" and "what needs fixing" -- everything else in this
# suite is signal generation or paper simulation, nothing else reads
# real fills back into a performance summary.
# ============================================================
def _load_live_log():
    return _load_csv_log(LIVE_LOG_PATH)


def summarize_live_performance(live_log):
    """Win rate / P&L / per-ticker breakdown from Script 30's real fills,
    plus counts of anything that needs attention (UNPROTECTED positions,
    entry errors, still-open positions). Returns None if there's no live
    trading history yet."""
    if live_log.empty or "mode" not in live_log.columns:
        return None
    live = live_log[live_log["mode"] == "LIVE"].copy()
    if live.empty or "closed" not in live.columns:
        return None

    live["closed"] = live["closed"].fillna(False).astype(bool)
    # `closed=True` alone isn't sufficient evidence of a real, P&L-bearing
    # trade -- 2026-07-31: rows corrected to closed=True for a bookkeeping
    # reason (e.g. "this coin actually belongs to a sibling profile, stop
    # tracking it here") have no realized_pnl at all, and NaN > 0 silently
    # counted them as losing trades, inflating n_closed and corrupting
    # win_rate. Require a real realized_pnl value too.
    closed = live[live["closed"] & live["realized_pnl"].notna()].copy()
    if len(closed):
        # Net of fees where fees_paid is known (2026-10-28) -- same figure the
        # executor's printed track record uses; this summary feeds the
        # dashboard and this script's own report. The CSV itself stays gross.
        closed["realized_pnl"] = net_pnl(closed)
    # TP_FAILED included: a real, SL-protected position with no profit target
    # attached is still an open position -- omitting it here would make it
    # invisible to this report even while it's live on Hyperliquid.
    open_positions = live[live["status"].isin(["PLACED", "SL_ONLY", "TP_FAILED"]) & (~live["closed"])]
    unprotected = live[live["status"] == "UNPROTECTED"]
    errors = live[live["status"] == "ERROR"]

    summary = {
        "n_closed": len(closed), "n_open": len(open_positions),
        "n_unprotected": len(unprotected), "n_errors": len(errors),
    }
    if len(closed):
        wins = closed["realized_pnl"] > 0
        summary["win_rate"]   = float(wins.mean())
        summary["total_pnl"]  = float(closed["realized_pnl"].sum())
        summary["avg_pnl"]    = float(closed["realized_pnl"].mean())
        summary["best"]       = closed.loc[closed["realized_pnl"].idxmax()]
        summary["worst"]      = closed.loc[closed["realized_pnl"].idxmin()]
        summary["per_ticker"] = (closed.groupby("ticker")["realized_pnl"]
                                  .agg(trades="count", total_pnl="sum", avg_pnl="mean")
                                  .sort_values("total_pnl"))

    return summary, closed, open_positions, unprotected, errors


def plot_live_performance(closed):
    """Equity curve + drawdown + per-ticker P&L, saved to disk (see the
    matplotlib.use('Agg') note at the top of this file -- never a
    blocking plt.show(), this needs to survive an unattended run)."""
    if closed.empty:
        return
    plt.style.use("seaborn-v0_8-darkgrid")
    closed = closed.sort_values("exit_time")
    cum_pnl = closed["realized_pnl"].cumsum()
    drawdown = cum_pnl - cum_pnl.cummax()

    fig = plt.figure(figsize=(14, 8))
    gs = GridSpec(2, 2, figure=fig, hspace=0.35, wspace=0.28)

    ax0 = fig.add_subplot(gs[0, :])
    ax0.plot(range(len(cum_pnl)), cum_pnl.values, lw=1.8, color="steelblue")
    ax0.axhline(0, color="gray", lw=1, ls="--")
    ax0.set_title("Live Trading — Cumulative Realized P&L ($)", fontsize=11)
    ax0.set_xlabel("Closed trade #")
    ax0.grid(alpha=0.3)

    ax1 = fig.add_subplot(gs[1, 0])
    ax1.fill_between(range(len(drawdown)), drawdown.values, 0, color="crimson", alpha=0.4)
    ax1.set_title("Drawdown ($)", fontsize=10)
    ax1.grid(alpha=0.3)

    ax2 = fig.add_subplot(gs[1, 1])
    per_ticker = closed.groupby("ticker")["realized_pnl"].sum().sort_values()
    colors = ["crimson" if v < 0 else "seagreen" for v in per_ticker.values]
    ax2.barh(per_ticker.index, per_ticker.values, color=colors, alpha=0.85)
    ax2.set_title("P&L by Ticker ($)", fontsize=10)
    ax2.grid(axis="x", alpha=0.3)

    fig.suptitle("Live Trading Performance", fontsize=13, fontweight="bold")
    plt.tight_layout()
    os.makedirs(os.path.dirname(LIVE_PERF_PLOT_PATH), exist_ok=True)
    plt.savefig(LIVE_PERF_PLOT_PATH, dpi=120)
    plt.close(fig)


# ============================================================
# Main
# ============================================================
def main():
    print("=" * 70)
    print("  LIVE ACCURACY CHECK -- Paper-Trade + Prediction Log")
    print(f"  {datetime.now():%Y-%m-%d %H:%M}")  # naive-ok: cosmetic console header only
    print("  (Paper trades only -- no real orders are placed anywhere in this suite)")
    print("=" * 70)

    assets_data = load_all_assets(period_days=LOOKBACK_DAYS)
    log_df = _load_log()

    print("\n  Grading prior predictions against realized closes...")
    log_df = grade_pending(log_df, assets_data)
    graded = log_df.dropna(subset=["ml_correct"]) if not log_df.empty else log_df
    if len(graded):
        hit_rate = graded["ml_correct"].astype(bool).mean()
        print(f"  Running ML signal hit rate: {hit_rate:.1%}  "
              f"({int(graded['ml_correct'].astype(bool).sum())}/{len(graded)} graded calls)")
    else:
        print("  No graded predictions yet -- run this again after the next close.")

    lean_graded = (log_df.dropna(subset=["ml_lean_correct"])
                   if not log_df.empty and "ml_lean_correct" in log_df.columns else pd.DataFrame())
    if len(lean_graded):
        lean = lean_graded["ml_lean_correct"].astype(bool)
        print(f"  ML model lean (proba_up vs 50%, every tracked day, gated or not): {lean.mean():.1%}  "
              f"({int(lean.sum())}/{len(lean)} graded)")
        dated = lean_graded.assign(d=pd.to_datetime(lean_graded["date"]), ok=lean.values).sort_values("d")
        last7 = dated[dated["d"] >= dated["d"].max() - pd.Timedelta(days=6)]
        if len(last7) < len(dated):
            print(f"    last 7 days: {last7['ok'].mean():.1%} (n={len(last7)})  vs before: "
                  f"{dated.loc[~dated.index.isin(last7.index), 'ok'].mean():.1%} "
                  f"(n={len(dated) - len(last7)})")

    bayes_graded = log_df.dropna(subset=["bayes_correct"]) if not log_df.empty else log_df
    if len(bayes_graded):
        bayes_hit_rate = bayes_graded["bayes_correct"].astype(bool).mean()
        print(f"  Running Bayes-detect signal hit rate: {bayes_hit_rate:.1%}  "
              f"({int(bayes_graded['bayes_correct'].astype(bool).sum())}/{len(bayes_graded)} graded calls)")

    quantile_graded = log_df.dropna(subset=["quantile_correct"]) if not log_df.empty else log_df
    if len(quantile_graded):
        quantile_hit_rate = quantile_graded["quantile_correct"].astype(bool).mean()
        print(f"  Running Quantile mean-reversion signal hit rate: {quantile_hit_rate:.1%}  "
              f"({int(quantile_graded['quantile_correct'].astype(bool).sum())}/{len(quantile_graded)} graded calls)")

    trade_log = _load_trade_log()
    print("\n  Resolving open paper trades against realized daily High/Low...")
    trade_log = resolve_open_trades(trade_log, assets_data)
    resolved = trade_log[trade_log["status"] != "OPEN"] if not trade_log.empty else trade_log
    if len(resolved):
        wins = resolved["status"].isin(["TP1_HIT", "TP2_HIT"])
        win_rate = wins.mean()
        avg_return = resolved["return_pct"].astype(float).mean()
        print(f"  Running paper trade win rate: {win_rate:.1%}  "
              f"({int(wins.sum())}/{len(resolved)} resolved trades)  "
              f"avg return={avg_return:+.2%}")
    else:
        print("  No resolved paper trades yet -- run this again after SL/TP has time to hit.")

    if len(resolved) and "mfe_pct" in resolved.columns:
        mfe = resolved["mfe_pct"].dropna().astype(float)
        mae = resolved["mae_pct"].dropna().astype(float)
        if len(mfe) and len(mae):
            wins_mask = resolved["status"].isin(["TP1_HIT", "TP2_HIT"])
            losses_mask = resolved["status"].isin(["SL1_HIT", "SL2_HIT"])
            print(f"  MFE/MAE (all resolved, n={len(mfe)}): "
                  f"avg MFE={mfe.mean():+.2%} (best-in-favor before exit)  "
                  f"avg MAE={mae.mean():+.2%} (worst-against before exit)")
            if wins_mask.any():
                w_mfe = resolved.loc[wins_mask, "mfe_pct"].dropna().astype(float)
                w_mae = resolved.loc[wins_mask, "mae_pct"].dropna().astype(float)
                print(f"    Winners (n={wins_mask.sum()}): avg MFE={w_mfe.mean():+.2%}  "
                      f"avg MAE={w_mae.mean():+.2%}  -- large MAE on winners means sl1 could be "
                      f"cutting some of these short before they recover")
            if losses_mask.any():
                l_mfe = resolved.loc[losses_mask, "mfe_pct"].dropna().astype(float)
                l_mae = resolved.loc[losses_mask, "mae_pct"].dropna().astype(float)
                print(f"    Losers  (n={losses_mask.sum()}): avg MFE={l_mfe.mean():+.2%}  "
                      f"avg MAE={l_mae.mean():+.2%}  -- large MFE on losers means tp1 could be "
                      f"leaving profit on the table before they reverse into a loss")

    if len(resolved) and "crisis_pilot" in resolved.columns:
        pilot_resolved = resolved[resolved["crisis_pilot"].fillna(False).astype(bool)]
        if len(pilot_resolved):
            pilot_wins = pilot_resolved["status"].isin(["TP1_HIT", "TP2_HIT"])
            pilot_avg_return = pilot_resolved["return_pct"].astype(float).mean()
            print(f"  Crisis-regime pilot (H-inf-only, paper trades): "
                  f"win rate={pilot_wins.mean():.1%} "
                  f"({int(pilot_wins.sum())}/{len(pilot_resolved)} resolved)  "
                  f"avg return={pilot_avg_return:+.2%}  "
                  f"-- review before flipping LIVE_EXECUTE_CRISIS_PILOT in Script 30")
        else:
            print("  Crisis-regime pilot: no resolved paper trades yet.")

    pairs_log = _load_pairs_log()
    if PAIRS_AVAILABLE:
        print("\n  Resolving open pairs-trading paper positions...")
        pairs_log = resolve_open_pairs_trades(pairs_log, assets_data)
        pairs_resolved = pairs_log[pairs_log["status"] != "OPEN"] if not pairs_log.empty else pairs_log
        if len(pairs_resolved):
            pairs_wins = pairs_resolved["return_pct"].astype(float) > 0
            print(f"  Pairs-trading pilot (paper trades, not in Script 30): "
                  f"win rate={pairs_wins.mean():.1%} "
                  f"({int(pairs_wins.sum())}/{len(pairs_resolved)} resolved)  "
                  f"avg return={pairs_resolved['return_pct'].astype(float).mean():+.4f} spread units "
                  f"-- paper-track only until reviewed")
        else:
            print("  Pairs-trading pilot: no resolved paper trades yet.")

    print("\n" + "=" * 70)
    print("  LIVE TRADING PERFORMANCE (real orders only -- Script 30)")
    print("=" * 70)
    live_result = summarize_live_performance(_load_live_log())
    if live_result is None:
        print("  No live trades yet -- nothing to report until Script 30 runs with --live.")
    else:
        live_summary, live_closed, live_open, live_unprotected, live_errors = live_result
        if live_summary["n_closed"]:
            print(f"  Closed trades: {live_summary['n_closed']}  win rate={live_summary['win_rate']:.1%}  "
                  f"total P&L=${live_summary['total_pnl']:+,.2f}  avg P&L=${live_summary['avg_pnl']:+,.2f}")
            print(f"  Best:  {live_summary['best']['ticker']}  ${live_summary['best']['realized_pnl']:+,.2f}")
            print(f"  Worst: {live_summary['worst']['ticker']}  ${live_summary['worst']['realized_pnl']:+,.2f}")
            print("\n  Per-ticker:")
            print(live_summary["per_ticker"].to_string())
            if "mfe_pct" in live_closed.columns and "mae_pct" in live_closed.columns:
                mfe = live_closed["mfe_pct"].dropna().astype(float)
                mae = live_closed["mae_pct"].dropna().astype(float)
                if len(mfe) and len(mae):
                    wins_mask = live_closed["realized_pnl"].astype(float) > 0
                    print(f"\n  MFE/MAE (real closed trades, n={len(mfe)}, 1h-bar intraday walk): "
                          f"avg MFE={mfe.mean():+.2%}  avg MAE={mae.mean():+.2%}")
                    if wins_mask.any() and live_closed.loc[wins_mask, "mae_pct"].notna().any():
                        w_mae = live_closed.loc[wins_mask, "mae_pct"].dropna().astype(float)
                        print(f"    Winners (n={len(w_mae)}): avg MAE={w_mae.mean():+.2%}  "
                              f"-- large values mean sl1 could be cutting real winners short")
                    if (~wins_mask).any() and live_closed.loc[~wins_mask, "mfe_pct"].notna().any():
                        l_mfe = live_closed.loc[~wins_mask, "mfe_pct"].dropna().astype(float)
                        print(f"    Losers  (n={len(l_mfe)}): avg MFE={l_mfe.mean():+.2%}  "
                              f"-- large values mean tp1 could be leaving real profit on the table")
            plot_live_performance(live_closed)
            print(f"\n  Chart saved to {LIVE_PERF_PLOT_PATH}")
        else:
            print("  No closed live trades yet -- positions are still open or none have been placed.")
        if live_summary["n_open"]:
            print(f"\n  Currently open live positions: {live_summary['n_open']} "
                  f"({', '.join(live_open['ticker'].tolist())})")
        if live_summary["n_unprotected"]:
            print(f"\n  !! {live_summary['n_unprotected']} UNPROTECTED row(s) in live_orders_log.csv "
                  f"-- check Hyperliquid directly, these may have no live stop-loss.")
        if live_summary["n_errors"]:
            print(f"  {live_summary['n_errors']} ERROR row(s) logged -- entries that failed to place.")

    print("\n  Building today's trade plan + fetching live prices...")
    rows, plans_with_date = [], []
    for ticker, df in assets_data.items():
        try:
            plan = generate_plan(ticker, df)
        except Exception as e:
            print(f"  {ticker}: plan error -- {e}")
            continue
        symbol = SYMBOLS.get(ticker) or COMMON_SYMBOLS.get(ticker)
        if ticker in ML_TRACK_TICKERS and plan.get("ml") is None and symbol:
            try:
                plan["ml_tracked"] = _r17.get_best_ml_signal(symbol, ticker_df=df)
            except Exception as e:
                print(f"  {ticker}: ML track-record call failed -- {e}")
        # Key the call to the last CLOSED bar its signals were judged on
        # (generate_plan drops today's forming bar, 2026-11-26) and grade
        # close-to-close from that bar's close, not the partial live price.
        closed = drop_forming_bar(df)
        plan["close_at_call"] = float(closed["close"].iloc[-1])
        plans_with_date.append((plan, closed.index[-1]))

        live_price = fetch_live_price(symbol) if symbol else None
        if live_price is None:
            rows.append({"Ticker": ticker, "Dir": plan["direction"],
                         "PrevClose": format_price(plan["price"]), "Live": "n/a",
                         "Chg%": "n/a", "Status": "no live price"})
            continue
        chg = (live_price / plan["price"] - 1) * 100
        rows.append({
            "Ticker": ticker, "Dir": plan["direction"],
            "PrevClose": format_price(plan["price"]), "Live": format_price(live_price),
            "Chg%": f"{chg:+.2f}", "Status": snapshot_status(plan, live_price),
        })

    print("\n" + pd.DataFrame(rows).to_string(index=False))

    # Drift flag (2026-11-26): the absolute PSI cutoff can't discriminate here
    # (see 25_ml_forecast_signal.PSI_SIGNIFICANT) -- 9 of 10 calls on 11/24 were
    # flagged. Rank against this run's peers like the live executor does; with
    # too few tickers to rank, record "unknown" (NaN), not a false alarm.
    _mls = [p.get("ml") or p.get("ml_tracked") for p, _ in plans_with_date]
    _mls = [m for m in _mls if m]
    try:
        _r25 = _im("25_ml_forecast_signal")
        if len(_mls) >= _r25.PSI_MIN_UNIVERSE_FOR_CALIBRATION:
            _r25.calibrate_drift_flags(_mls)
        else:
            for m in _mls:
                m["drift_flag"] = np.nan
    except Exception:
        pass
    log_df = append_todays_calls(log_df, plans_with_date)
    log_df.to_csv(LOG_PATH, index=False)
    print(f"\n  Predictions logged to {LOG_PATH} for grading on a future run.")

    trade_log = log_new_trades(trade_log, plans_with_date)
    trade_log.to_csv(TRADE_LOG_PATH, index=False)
    print(f"  Paper trades logged to {TRADE_LOG_PATH} for SL/TP resolution on future runs.")

    if PAIRS_AVAILABLE:
        print("\n  Screening pairs-trading universe (Script 28, FFT-estimated windows)...")
        try:
            live_pairs_signals = get_cached_live_pairs_signals(assets_data)
        except Exception as e:
            print(f"  Pairs screen error -- {e}")
            live_pairs_signals = []
        actionable_pairs = [s for s in live_pairs_signals if s["signal"] != "FLAT"]
        if actionable_pairs:
            print(f"  {len(actionable_pairs)} actionable pair signal(s): " +
                  ", ".join(f"{s['pair']} {s['signal']} (z={s['z_today']:+.2f})"
                            for s in actionable_pairs))
        else:
            print("  No actionable pair signals today.")
        pairs_log = log_new_pairs_trades(pairs_log, live_pairs_signals, assets_data)
        pairs_log.to_csv(PAIRS_LOG_PATH, index=False)
        print(f"  Pairs paper trades logged to {PAIRS_LOG_PATH} -- not sent to Script 30.")

    print("\nLive accuracy check complete.")


if __name__ == "__main__":
    main()
