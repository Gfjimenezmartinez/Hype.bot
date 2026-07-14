"""
================================================================
Script 30 — Live Order Execution (Hyperliquid)
================================================================
Turns Script 17's trade plans into real orders on Hyperliquid. This is
the only script in the suite that can place a live order — everything
else (including Script 29's paper-trade log) stays simulation-only.

Default mode is DRY RUN: it fetches your real account equity and open
positions, builds today's plans against that real equity, prints
exactly what it would send, and logs it — but sends nothing. Pass
--live to actually place orders.

Per run, for each actionable (LONG/SHORT) plan on a ticker that isn't
already an open position on Hyperliquid:
  1. Set leverage, then a market entry for the full computed size.
  2. A reduce-only stop-market at SL1 protecting the full position.
  3. Two reduce-only take-profit-markets, half the size each, at TP1
     and TP2 (SL2 is not placed as a live order — SL1 is already the
     real protective stop; SL2 in the plan is an informational
     Monte-Carlo disaster bound, not a second resting order).

If the entry fills but the SL/TP orders fail to place, the run prints
a CRITICAL warning and logs status UNPROTECTED — that position has no
live stop and needs a manual one immediately.

--loop runs this forever instead of once, sleeping --interval minutes
between checks. Note the underlying signals are daily-bar-based and
data_loader's parquet cache only refreshes every 12h, so polling much
faster than that just re-checks the same cached plan — the per-ticker
"already an open position" skip makes that safe (no duplicate orders),
just not more responsive than the data actually is.

Usage:
    python 30_live_executor.py                  # dry run, full universe, once
    python 30_live_executor.py --tickers BTC     # dry run, one ticker
    python 30_live_executor.py --live            # PLACES REAL ORDERS, once
    python 30_live_executor.py --live --loop     # PLACES REAL ORDERS, forever
    python 30_live_executor.py --live --loop --interval 30   # every 30 min
================================================================
"""

import argparse
import os
import time
import traceback
from datetime import datetime
from importlib import import_module as _im
import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings("ignore")

from data_loader import load_all_assets, LOOKBACK_DAYS, load_all_funding

_r17 = _im("17_trade_planner")
generate_plan = _r17.generate_plan
apply_portfolio_risk_adjustments = _r17.apply_portfolio_risk_adjustments

SUITE_DIR = os.path.dirname(os.path.abspath(__file__))
LOG_PATH = os.path.join(SUITE_DIR, "live_orders_log.csv")
LOG_COLS = ["timestamp", "mode", "ticker", "coin", "direction", "leverage",
            "entry_price", "size", "sl1", "tp1", "tp2", "status", "detail",
            "closed", "exit_price", "realized_pnl", "exit_time"]


def _load_log():
    if os.path.exists(LOG_PATH):
        return pd.read_csv(LOG_PATH)
    return pd.DataFrame(columns=LOG_COLS)


def _append_log(rows):
    if not rows:
        return
    log_df = pd.concat([_load_log(), pd.DataFrame(rows)], ignore_index=True)
    log_df.to_csv(LOG_PATH, index=False)


def reconcile_live_orders(broker):
    """
    live_orders_log.csv only records intent at entry time -- this fills in
    what actually happened. For every LIVE row that placed an entry
    (status PLACED or SL_ONLY) and isn't marked closed yet: if that coin no
    longer shows an open position on Hyperliquid, pull fills since the
    entry's timestamp and sum the closing ones (side-effect of the
    "skip tickers with an open position" rule elsewhere in this script --
    at most one logical trade per coin is ever open at a time, so every
    Close fill for that coin in the window belongs to this row) into a
    realized exit price and P&L. Mirrors Script 29's resolve_open_trades()
    for paper trades, applied to real fills instead of daily OHLC.
    """
    log_df = _load_log()
    if log_df.empty:
        return log_df, []

    for col in ("exit_price", "realized_pnl", "exit_time"):
        if col not in log_df.columns:
            log_df[col] = np.nan
    if "closed" not in log_df.columns:
        log_df["closed"] = False
    log_df["closed"] = log_df["closed"].fillna(False).astype(bool)

    open_positions = broker.get_open_positions()
    pending_mask = ((log_df["mode"] == "LIVE") & log_df["status"].isin(["PLACED", "SL_ONLY"])
                     & (~log_df["closed"]))

    newly_closed = []
    for idx in log_df[pending_mask].index:
        row = log_df.loc[idx]
        coin = row["coin"]
        if coin in open_positions:
            continue   # still open -- nothing to reconcile yet

        entry_ts_ms = int(pd.Timestamp(row["timestamp"]).timestamp() * 1000)
        try:
            fills = broker.get_fills_since(coin, entry_ts_ms)
        except Exception:
            continue   # transient API issue -- retry next run
        closes = [f for f in fills if "Close" in f.get("dir", "")]
        if not closes:
            continue   # exchange hasn't reported the closing fill(s) yet -- retry next run

        total_pnl = sum(float(f["closedPnl"]) for f in closes)
        total_sz  = sum(float(f["sz"]) for f in closes)
        exit_px   = (sum(float(f["px"]) * float(f["sz"]) for f in closes) / total_sz
                     if total_sz else None)
        exit_time = pd.Timestamp(max(f["time"] for f in closes), unit="ms").isoformat()

        log_df.loc[idx, "exit_price"]   = exit_px
        log_df.loc[idx, "realized_pnl"] = total_pnl
        log_df.loc[idx, "exit_time"]    = exit_time
        log_df.loc[idx, "closed"]       = True
        newly_closed.append({"ticker": row["ticker"], "coin": coin, "pnl": total_pnl, "exit_px": exit_px})

    log_df.to_csv(LOG_PATH, index=False)
    return log_df, newly_closed


def _retry(fn, attempts=3, delay=2):
    """A transient API hiccup shouldn't be the difference between a
    protected and an unprotected live position -- retry a few times
    before giving up."""
    last_exc = None
    for attempt in range(1, attempts + 1):
        try:
            return fn()
        except Exception as e:
            last_exc = e
            if attempt < attempts:
                time.sleep(delay)
    raise last_exc


def resolve_coin(ticker, dl):
    symbol = dl.SYMBOLS.get(ticker) or dl.COMMON_SYMBOLS.get(ticker)
    if not symbol:
        return None
    return symbol.split("/")[0]   # "BTC/USDC:USDC" -> "BTC"


def run_once(broker, dl, args, mode):
    print("=" * 70)
    print(f"  SCRIPT 30 — LIVE ORDER EXECUTION  [{mode}]")
    print(f"  {datetime.now():%Y-%m-%d %H:%M}")
    if args.live:
        print("  !! LIVE MODE — real orders will be sent to Hyperliquid.")
    else:
        print("  DRY RUN — no orders will be sent. Pass --live to actually trade.")
    print("=" * 70)

    if args.tickers:
        lookup = {**dl.COMMON_SYMBOLS, **dl.SYMBOLS}
        ov = {t: lookup[t] for t in args.tickers if t in lookup}
        if ov:
            dl.SYMBOLS = ov
            print(f"[30] Tickers restricted to: {list(dl.SYMBOLS.keys())}")
        else:
            print(f"[30] Warning: none of {args.tickers} found — using full universe.")

    equity = broker.get_equity()
    open_positions = broker.get_open_positions()
    print(f"\n  Account equity: ${equity:,.2f}")
    print(f"  Open positions on Hyperliquid: {list(open_positions.keys()) or 'none'}")

    print("\n  Reconciling prior live orders against actual fills...")
    log_df, newly_closed = reconcile_live_orders(broker)
    for t in newly_closed:
        print(f"  {t['ticker']} ({t['coin']}) closed — exit~${t['exit_px']:,.2f}  pnl=${t['pnl']:+,.2f}")
    closed = log_df[(log_df["mode"] == "LIVE") & log_df["closed"]] if not log_df.empty else log_df
    if len(closed):
        wins = (closed["realized_pnl"].astype(float) > 0)
        print(f"  Live track record: {wins.mean():.1%} win rate  "
              f"({int(wins.sum())}/{len(closed)} closed trades)  "
              f"total pnl=${closed['realized_pnl'].astype(float).sum():+,.2f}")
    else:
        print("  No closed live trades yet.")

    assets_data = load_all_assets(period_days=LOOKBACK_DAYS)
    load_all_funding(symbols={t: (dl.SYMBOLS.get(t) or dl.COMMON_SYMBOLS.get(t))
                               for t in assets_data if (dl.SYMBOLS.get(t) or dl.COMMON_SYMBOLS.get(t))})

    plans = []
    for ticker, df in assets_data.items():
        try:
            plans.append(generate_plan(ticker, df, capital=equity))
        except Exception as e:
            print(f"  {ticker}: plan error — {e}")

    trades = [pl for pl in plans if pl["direction"] != "NO TRADE"]
    apply_portfolio_risk_adjustments(trades, assets_data)

    if not trades:
        print("\n  No actionable trades this run.")
        return

    log_rows = []
    print(f"\n  {len(trades)} actionable plan(s):")
    for plan in sorted(trades, key=lambda x: -x["conviction"]):
        ticker = plan["ticker"]
        coin = resolve_coin(ticker, dl)
        base_row = {"timestamp": datetime.now().isoformat(), "mode": mode, "ticker": ticker,
                     "coin": coin, "direction": plan["direction"], "leverage": plan["leverage"],
                     "entry_price": plan["entry"], "sl1": plan["sl1"],
                     "tp1": plan["tp1"], "tp2": plan["tp2"]}

        if coin is None:
            print(f"  {ticker}: no Hyperliquid symbol mapping — skipping.")
            log_rows.append({**base_row, "size": 0, "status": "SKIPPED", "detail": "no coin mapping"})
            continue

        if coin in open_positions:
            print(f"  {ticker} ({coin}): position already open on Hyperliquid — skipping (no duplicate entry).")
            log_rows.append({**base_row, "size": 0, "status": "SKIPPED", "detail": "position already open"})
            continue

        is_buy = plan["direction"] == "LONG"
        sz = broker.round_size(coin, plan["shares"])
        if sz <= 0:
            print(f"  {ticker} ({coin}): computed size rounds to 0 — skipping.")
            log_rows.append({**base_row, "size": 0, "status": "SKIPPED", "detail": "size rounds to 0"})
            continue

        tp1_sz = broker.round_size(coin, sz / 2)
        tp2_sz = round(sz - tp1_sz, 10)   # remainder, so the two legs never exceed entry size

        print(f"\n  {ticker} ({coin})  {plan['direction']}  {plan['leverage']}x  "
              f"size={sz}  entry~${plan['entry']:,.2f}  sl1=${plan['sl1']:,.2f}  "
              f"tp1=${plan['tp1']:,.2f} ({tp1_sz})  tp2=${plan['tp2']:,.2f} ({tp2_sz})")

        status, detail = "DRY_RUN", "no order sent"
        if args.live:
            try:
                broker.set_leverage(coin, plan["leverage"])
                entry_resp = broker.market_entry(coin, is_buy, sz)
            except Exception as e:
                status, detail = "ERROR", f"entry failed: {e}"
                print(f"  -> ERROR placing entry order: {e}")
            else:
                status, detail = "PLACED", str(entry_resp)
                print(f"  -> LIVE entry placed.")
                try:
                    _retry(lambda: broker.stop_loss(coin, not is_buy, sz, plan["sl1"]))
                except Exception as e:
                    status, detail = "UNPROTECTED", f"entry filled but stop-loss failed after retries: {e}"
                    print(f"  !! CRITICAL: entry filled but stop-loss order failed — "
                          f"{ticker} ({coin}) has NO stop-loss on Hyperliquid right now. "
                          f"Set one manually immediately. Error: {e}")
                else:
                    try:
                        _retry(lambda: broker.take_profit(coin, not is_buy, tp1_sz, plan["tp1"]))
                        _retry(lambda: broker.take_profit(coin, not is_buy, tp2_sz, plan["tp2"]))
                    except Exception as e:
                        status, detail = "SL_ONLY", f"stop-loss placed but take-profit failed after retries: {e}"
                        print(f"  !! WARNING: stop-loss is in place but take-profit order(s) "
                              f"failed for {ticker} ({coin}) — position is protected but has "
                              f"no live profit target. Error: {e}")

        log_rows.append({**base_row, "size": sz, "status": status, "detail": detail})

    _append_log(log_rows)
    print(f"\n  Logged {len(log_rows)} row(s) to {LOG_PATH}")
    print("\nLive executor run complete.")


def main():
    p = argparse.ArgumentParser(description="Script 30 — Live Order Execution (Hyperliquid)")
    p.add_argument("--live", action="store_true",
                    help="Actually place orders. Without this flag, runs are "
                         "dry-run only — no orders are sent.")
    p.add_argument("--tickers", nargs="*", default=None, metavar="T",
                    help="Restrict to a subset of tickers (e.g. --tickers BTC ETH) "
                         "instead of the full dynamic universe.")
    p.add_argument("--loop", action="store_true",
                    help="Run forever, sleeping --interval minutes between checks, "
                         "instead of checking once and exiting.")
    p.add_argument("--interval", type=int, default=60, metavar="MINUTES",
                    help="Minutes between checks in --loop mode (default 60). "
                         "The underlying daily-bar data/cache doesn't change faster "
                         "than every few hours, so shorter intervals just re-check "
                         "the same plan more often.")
    args = p.parse_args()
    mode = "LIVE" if args.live else "DRY_RUN"

    from hyperliquid_broker import HyperliquidBroker
    broker = HyperliquidBroker()
    import data_loader as dl

    if not args.loop:
        run_once(broker, dl, args, mode)
        return

    print(f"[30] Continuous mode — checking every {args.interval} minute(s). Ctrl+C to stop.\n")
    while True:
        try:
            run_once(broker, dl, args, mode)
        except Exception:
            print(f"\n[30] Iteration failed, will retry next cycle:\n{traceback.format_exc()}")
        next_run = datetime.now().timestamp() + args.interval * 60
        print(f"\n[30] Sleeping {args.interval} min — next check at "
              f"{datetime.fromtimestamp(next_run):%Y-%m-%d %H:%M}")
        try:
            time.sleep(args.interval * 60)
        except KeyboardInterrupt:
            print("\n[30] Stopped.")
            break


if __name__ == "__main__":
    main()
