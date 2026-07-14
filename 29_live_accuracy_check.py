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
from datetime import datetime
from importlib import import_module as _im
import warnings
warnings.filterwarnings("ignore")

from data_loader import load_all_assets, LOOKBACK_DAYS, SYMBOLS, COMMON_SYMBOLS, get_all_tickers, format_price

_r17 = _im("17_trade_planner")
generate_plan = _r17.generate_plan
HORIZON_DAYS = _r17.HORIZON_DAYS

SUITE_DIR = os.path.dirname(os.path.abspath(__file__))
LOG_PATH  = os.path.join(SUITE_DIR, "predictions_log.csv")
LOG_COLS  = ["date", "ticker", "ml_signal", "ml_confidence", "close_at_call",
             "plan_direction", "next_close", "realized_return", "ml_correct",
             "bayes_signal", "bayes_confidence", "bayes_correct"]

TRADE_LOG_PATH = os.path.join(SUITE_DIR, "trade_outcomes_log.csv")
TRADE_LOG_COLS = ["ticker", "entry_date", "direction", "entry_price", "sl1", "sl2", "tp1", "tp2",
                   "status", "exit_date", "exit_price", "return_pct", "days_held"]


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


# ============================================================
# Prediction Log
# ============================================================
def _load_log():
    if os.path.exists(LOG_PATH):
        return pd.read_csv(LOG_PATH)
    return pd.DataFrame(columns=LOG_COLS)


def grade_pending(log_df, assets_data):
    """Fill in realized_return/ml_correct (and bayes_correct, if that call
    had a Bayesian-detection signal) for any logged rows whose next bar's
    close is now available in the cached history."""
    if log_df.empty:
        return log_df
    if "bayes_correct" not in log_df.columns:
        log_df["bayes_correct"] = np.nan
    pending = log_df["realized_return"].isna()
    for idx in log_df[pending].index:
        row = log_df.loc[idx]
        ticker = row["ticker"]
        if ticker not in assets_data:
            continue
        df = assets_data[ticker]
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

        bayes_signal = row.get("bayes_signal")
        if bayes_signal == "LONG":
            log_df.loc[idx, "bayes_correct"] = ret > 0
        elif bayes_signal == "SHORT":
            log_df.loc[idx, "bayes_correct"] = ret < 0
        # else: no Bayesian-detection signal was logged for this call -- leave NaN
    return log_df


def append_todays_calls(log_df, plans_with_date):
    existing_keys = (set(zip(log_df["date"].astype(str), log_df["ticker"]))
                      if not log_df.empty else set())
    new_rows = []
    for plan, bar_date in plans_with_date:
        ml = plan.get("ml")
        if ml is None:
            continue   # NO TRADE tickers never reach Script 17's ML block
        date_str = str(pd.Timestamp(bar_date).date())
        if (date_str, plan["ticker"]) in existing_keys:
            continue
        bd = plan.get("bayes_detect")
        new_rows.append({
            "date": date_str, "ticker": plan["ticker"], "ml_signal": ml["signal"],
            "ml_confidence": ml["confidence"], "close_at_call": plan["price"],
            "plan_direction": plan["direction"], "next_close": np.nan,
            "realized_return": np.nan, "ml_correct": np.nan,
            "bayes_signal": bd["signal"] if bd else np.nan,
            "bayes_confidence": bd["confidence"] if bd else np.nan,
            "bayes_correct": np.nan,
        })
    if new_rows:
        log_df = pd.concat([log_df, pd.DataFrame(new_rows)], ignore_index=True)
    return log_df


# ============================================================
# Full SL/TP Paper Trade Log
# ============================================================
def _load_trade_log():
    if os.path.exists(TRADE_LOG_PATH):
        return pd.read_csv(TRADE_LOG_PATH)
    return pd.DataFrame(columns=TRADE_LOG_COLS)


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
    """
    if trade_log.empty:
        return trade_log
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
        for days_held, dt in enumerate(after[:max_hold_days], start=1):
            hi, lo = float(df.loc[dt, "high"]), float(df.loc[dt, "low"])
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

    return trade_log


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
# Main
# ============================================================
def main():
    print("=" * 70)
    print("  LIVE ACCURACY CHECK -- Paper-Trade + Prediction Log")
    print(f"  {datetime.now():%Y-%m-%d %H:%M}")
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

    bayes_graded = log_df.dropna(subset=["bayes_correct"]) if not log_df.empty else log_df
    if len(bayes_graded):
        bayes_hit_rate = bayes_graded["bayes_correct"].astype(bool).mean()
        print(f"  Running Bayes-detect signal hit rate: {bayes_hit_rate:.1%}  "
              f"({int(bayes_graded['bayes_correct'].astype(bool).sum())}/{len(bayes_graded)} graded calls)")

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

    print("\n  Building today's trade plan + fetching live prices...")
    rows, plans_with_date = [], []
    for ticker, df in assets_data.items():
        try:
            plan = generate_plan(ticker, df)
        except Exception as e:
            print(f"  {ticker}: plan error -- {e}")
            continue
        plans_with_date.append((plan, df.index[-1]))

        symbol = SYMBOLS.get(ticker) or COMMON_SYMBOLS.get(ticker)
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

    log_df = append_todays_calls(log_df, plans_with_date)
    log_df.to_csv(LOG_PATH, index=False)
    print(f"\n  Predictions logged to {LOG_PATH} for grading on a future run.")

    trade_log = log_new_trades(trade_log, plans_with_date)
    trade_log.to_csv(TRADE_LOG_PATH, index=False)
    print(f"  Paper trades logged to {TRADE_LOG_PATH} for SL/TP resolution on future runs.")
    print("\nLive accuracy check complete.")


if __name__ == "__main__":
    main()
