"""
================================================================
54_scalp_trader.py — Fast quantile mean-reversion scalp bot
================================================================
Standalone bot, own wallet (config.scalp.json), own log
(scalp_orders_log.csv), own process -- same scaffolding convention as
new_listing_sniper.py (Scout), NOT invoked from inside the systematic
bots' (Rusty/Ziggy/Pebble) or Scout's own cycles. Genuinely different from
both: unlike Scout (which only ever bets on BRAND-NEW listings) this trades
the EXISTING universe; unlike 48_momentum_executor.py (a breakout/momentum
strategy that rides a move with a trailing stop and no fixed max-hold),
this is mean-reversion on fast bars with a BOUNDED holding time -- a setup
that hasn't reverted within --max-hold-minutes has stopped being a scalp
and gets closed regardless of where SL/TP sit.

Signal: 17_trade_planner.py's quantile_extreme_signal() (fixed 2026-07-27
-- compares a bar's REALIZED return against the recent return
distribution's 10th/90th percentile directly, no price-level circularity)
computed on fast bars (default 5m, --interval), trend-vetoed via
detect_trend() -- both reused directly, not reimplemented. Deliberately
does NOT gate on 15_regime_detection's Crisis-regime HMM: that model's
hyperparameters (lookback windows, cluster count) were tuned for daily
bars and haven't been audited at 5m resolution (see 16_backtesting.py's
BAR_AGNOSTIC_STRATEGIES comment for the same caution applied there) --
safer to skip an unaudited gate than trust it blindly at a resolution it
was never validated on.

SL/TP sized off THIS bar interval's own trailing volatility (not daily) --
tight, appropriate for a fast setup, computed fresh each scan rather than
inheriting daily-bar-scaled distances from generate_plan().

Risk isolation: flat per-trade bucket cap (BET_SIZE_USD/BUCKET_CAP_USD),
not %-of-equity sizing -- mirrors Scout's bucket pattern exactly. A bot
placing many small, fast, potentially-overlapping trades doesn't fit the
systematic bots' one-trade-per-coin risk-% model; a hard-capped bucket
keeps the whole feature's worst-case loss known upfront regardless of how
many scalps fire.

No sub-minute position monitoring exists anywhere in this suite (confirmed
2026-07-27) -- like every other bot here, this polls on a --interval
cadence measured in minutes, not seconds.

Usage:
    python 54_scalp_trader.py                        # dry run, once (scalp wallet)
    python 54_scalp_trader.py --live                 # PLACES REAL ORDERS, once
    python 54_scalp_trader.py --live --loop           # forever, every 2 min
    python 54_scalp_trader.py --profile testnet --live --loop
================================================================
"""

import argparse
import os
import time
from datetime import datetime, timezone
from importlib import import_module as _im

import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings("ignore")

import data_loader as dl
from hyperliquid_broker import HyperliquidBroker

_r17 = _im("17_trade_planner")
quantile_extreme_signal = _r17.quantile_extreme_signal
detect_trend = _r17.detect_trend

# ── Sizing / bucket (mirrors new_listing_sniper.py's BET_SIZE_USD/BUCKET_CAP_USD) ──
BET_SIZE_USD = 20.0           # flat dollar size per scalp -- not risk-% sized
BUCKET_CAP_USD = 100.0        # max total notional across all concurrent scalps at once

# ── Signal ───────────────────────────────────────────────────
SCALP_INTERVAL_DEFAULT = "5m"
LOOKBACK = 60                  # bars for the return-distribution fit, same convention
                                 # generate_plan() uses (quantile_levels(..., lookback=60))
VOL_WINDOW = 20                # trailing bars for this scalp's own SL/TP vol estimate

MAX_HOLD_MINUTES_DEFAULT = 20  # close a FILLED position that hasn't resolved via SL/TP --
                                 # genuinely new mechanism, no existing bot has one (see module
                                 # docstring). Moved above the risk block below (2026-07-30) --
                                 # SL_VOL_HOLD_BARS now needs it defined first.

# ── Risk on each scalp ───────────────────────────────────────
SL_VOL_HOLD_BARS = MAX_HOLD_MINUTES_DEFAULT // 5   # = 4 bars at the default 5m interval --
                                 # 2026-07-30, same fix class as 30_live_executor.py's
                                 # MOMENTUM_SQUEEZE_SL_HOLD_BARS: `vol` below is a SINGLE-bar
                                 # return std, but a filled scalp can legitimately live for
                                 # its full MAX_HOLD_MINUTES before the max-hold close kicks
                                 # in -- up to 4 bars, not 1. A stop sized for one bar's noise
                                 # gets clipped by ordinary multi-bar drift well before that.
                                 # Confirmed real: PUMP's real closed scalps tonight held
                                 # 9-22min (1.8-4.4 bars) against a 1-bar-calibrated stop.
                                 # Unlike momentum this uses the EXACT hold ceiling (scalp has
                                 # a hard MAX_HOLD_MINUTES cutoff), not an empirical estimate.
                                 # Uses MAX_HOLD_MINUTES_DEFAULT, not args.max_hold_minutes --
                                 # this is a module-level constant read at signal-computation
                                 # time (scan_for_signal has no args access); a custom
                                 # --max-hold-minutes run will still get a reasonable-if-not-
                                 # exact multi-bar estimate rather than none at all.
SL_VOL_MULT = 1.5               # unchanged in value, but now multiplies sqrt(SL_VOL_HOLD_BARS)=2x
                                 # single-bar vol instead of raw single-bar vol -- net effect is
                                 # a 2x wider stop, matching the observed up-to-4-bar hold.
TP_VOL_MULT = 2.0              # ~1.3R -- modest, appropriate for a fast mean-reversion bounce.
                                 # Stays on raw single-bar vol on purpose -- TP is genuinely the
                                 # intended fast exit here (unlike momentum, scalp has no
                                 # ratchet), and real fills tonight show it working as designed
                                 # (small, frequent, mostly-positive quick bounces). Only the SL
                                 # needed the multi-bar rebasing.
ENTRY_PRICE_TOLERANCE = 0.003  # tight -- fast bars, a stale limit chases a much smaller move
                                 # than the daily systematic bots' 1.5% band
STALE_ENTRY_MINUTES = 10       # cancel an unfilled entry after this long -- a 5m-bar setup
                                 # fades faster than momentum's own 45min threshold

SUITE_DIR = os.path.dirname(os.path.abspath(__file__))
LOG_PATH = os.path.join(SUITE_DIR, "scalp_orders_log.csv")   # overridden per-profile -- see main()
LOG_COLS = ["timestamp", "ticker", "coin", "direction", "entry_price", "sl", "tp", "size",
            "status", "detail", "sl_oid", "tp_oid", "closed", "exit_price", "realized_pnl", "exit_time"]

# ── Telegram alerts (2026-07-29) -- this bot had NO alerting at all until
# now, unlike every other live bot in the suite (30_live_executor.py,
# new_listing_sniper.py). Running unattended meant an entry, a TP-attach
# failure, or an error was invisible unless someone was watching the
# console. Same alerts_config.json / schema those two already use, small
# self-contained copy rather than importing 30_live_executor.py (which
# would pull in its own heavier import-time setup for one function) --
# same reasoning run_all_bots.py's own copy of this already documents.
ALERTS_CONFIG_PATH = os.path.join(SUITE_DIR, "alerts_config.json")
_alerts_config_cache = None


def _load_alerts_config():
    global _alerts_config_cache
    if _alerts_config_cache is None:
        _alerts_config_cache = {}
        if os.path.exists(ALERTS_CONFIG_PATH):
            try:
                import json
                with open(ALERTS_CONFIG_PATH) as f:
                    _alerts_config_cache = json.load(f)
            except Exception:
                pass   # malformed config -- alerting stays disabled, never crashes the loop over this
    return _alerts_config_cache


def send_alert(message: str):
    """Best-effort Telegram notification -- never raises, missing/blank
    alerts_config.json is a fully supported silent no-op, same contract as
    30_live_executor.py's send_alert()."""
    cfg = _load_alerts_config()
    token = cfg.get("telegram_bot_token")
    chat_id = cfg.get("telegram_chat_id")
    if not token or not chat_id:
        return
    try:
        import requests
        requests.post(f"https://api.telegram.org/bot{token}/sendMessage",
                       json={"chat_id": chat_id, "text": f"[Script 54 - scalp] {message}"},
                       timeout=10)
    except Exception:
        pass


# ============================================================
# Persistence
# ============================================================
def _load_log() -> pd.DataFrame:
    if os.path.exists(LOG_PATH):
        return pd.read_csv(LOG_PATH)
    return pd.DataFrame(columns=LOG_COLS)


def _save_log(log_df: pd.DataFrame):
    log_df.to_csv(LOG_PATH, index=False)


def _append_log(rows):
    if not rows:
        return
    log_df = pd.concat([_load_log(), pd.DataFrame(rows)], ignore_index=True)
    _save_log(log_df)


# ============================================================
# Order response parsing -- mirrors 30_live_executor.py's _order_errors/
# _order_oids exactly (same two rejection shapes must be caught: a
# top-level {"status":"err"} string response with no ["data"]["statuses"]
# at all, AND a top-level "ok" that still rejects individual orders
# within it). Duplicated here rather than imported -- both functions are
# small and dependency-free; importing 30_live_executor.py just for these
# would pull in that whole module's own heavier import chain for two
# functions that don't need any of it.
# ============================================================
def _order_errors(response):
    if isinstance(response, dict) and response.get("status") == "err":
        return [str(response.get("response", "unknown top-level rejection"))]
    try:
        statuses = response["response"]["data"]["statuses"]
    except (KeyError, TypeError):
        return []
    return [s["error"] for s in statuses if isinstance(s, dict) and "error" in s]


def _order_oids(response) -> list:
    try:
        statuses = response["response"]["data"]["statuses"]
    except (KeyError, TypeError):
        return []
    oids = []
    for s in statuses:
        if not isinstance(s, dict):
            continue
        for key in ("resting", "filled"):
            if key in s and "oid" in s[key]:
                oids.append(s[key]["oid"])
    return oids


# ============================================================
# Bucket accounting -- mirrors new_listing_sniper.py's _bucket_used_usd()
# ============================================================
def _bucket_used_usd(log_df: pd.DataFrame) -> float:
    if log_df.empty:
        return 0.0
    # TP_FAILED included alongside PENDING/OPEN (2026-07-28 fix): a scalp
    # that filled but whose TP leg failed to attach (see reconcile()) is a
    # genuinely open, live position -- protected only by the SL -- not a
    # resolved row. Excluding it here silently understated bucket usage,
    # letting the scan below overspend past BUCKET_CAP_USD.
    open_mask = (log_df["status"].isin(["PENDING", "OPEN", "TP_FAILED"])
                 & (~log_df.get("closed", pd.Series(dtype=bool)).fillna(False)))
    open_rows = log_df[open_mask]
    if open_rows.empty:
        return 0.0
    return float((open_rows["size"].astype(float) * open_rows["entry_price"].astype(float)).sum())


# ============================================================
# Signal
# ============================================================
def scan_for_signal(symbol, interval):
    """Fetch fast bars for `symbol` and evaluate the quantile-extreme
    rule. Returns a signal dict, or None if nothing fires / data is
    insufficient. Never raises -- a bad fetch or fit for one ticker must
    not stop the scan of every other ticker this cycle."""
    try:
        df = dl.fetch_intraday(symbol, interval=interval, limit=300)
        if df is None or len(df) < LOOKBACK + VOL_WINDOW:
            return None
        returns = df["log_return"].dropna()
        qsig = quantile_extreme_signal(returns, lookback=LOOKBACK)
        if qsig["direction"] is None:
            return None
        trend, _ = detect_trend(df["close"])
        if qsig["direction"] == "LONG" and trend == "BEARISH":
            return None
        if qsig["direction"] == "SHORT" and trend == "BULLISH":
            return None

        price = float(df["close"].iloc[-1])
        vol = float(returns.tail(VOL_WINDOW).std())
        if not vol or vol <= 0:
            return None

        multi_bar_vol = vol * np.sqrt(SL_VOL_HOLD_BARS)
        if qsig["direction"] == "LONG":
            sl = price * (1 - SL_VOL_MULT * multi_bar_vol)
            tp = price * (1 + TP_VOL_MULT * vol)
        else:
            sl = price * (1 + SL_VOL_MULT * multi_bar_vol)
            tp = price * (1 - TP_VOL_MULT * vol)

        return {"direction": qsig["direction"], "price": price, "sl": sl, "tp": tp,
                "last_return": qsig["last_return"], "threshold": qsig["threshold"], "trend": trend}
    except Exception as e:
        # 2026-07-28 fix: this used to swallow silently, indistinguishable
        # from "no signal today" -- a real bug here (signature drift, a
        # data-shape change) could disable the whole bot's signal path with
        # nothing surfaced anywhere. Printed, not raised: one ticker's
        # failure must still not stop the scan of every other ticker.
        print(f"  {symbol}: scan error, skipping this ticker only — {e}")
        return None


# ============================================================
# Entry
# ============================================================
def _resolve_coin(symbol, broker):
    naive_coin = symbol.split("/")[0]
    try:
        return broker.resolve_native_coin(naive_coin)
    except KeyError:
        return None


def try_enter(broker, ticker, symbol, sig, args, log_df, open_positions=None):
    coin = _resolve_coin(symbol, broker)
    base_row = {"timestamp": datetime.now(timezone.utc).isoformat(), "ticker": ticker, "coin": coin,
                "direction": sig["direction"], "entry_price": sig["price"], "sl": sig["sl"], "tp": sig["tp"]}

    if coin is None:
        return {**base_row, "status": "SKIPPED", "detail": "no coin mapping"}

    # Real-broker-state dedup (2026-07-29) -- this script's own log only
    # knows about scalps IT placed. Nothing stopped it from also running on
    # a wallet shared with 30_live_executor.py (meanrevert/momentum) or a
    # manual position -- if any of those already hold `coin`, a fresh scalp
    # signal on the same coin would stack an uncoordinated second position
    # on top, invisible to this script's own bucket/dedup accounting.
    # Mirrors 30_live_executor.py's own `if coin in open_positions` check.
    if open_positions and coin in open_positions:
        return {**base_row, "status": "SKIPPED", "detail": "position already open on this coin (this bot or another)"}

    if not log_df.empty:
        # TP_FAILED included (2026-07-28 fix, see _bucket_used_usd) -- a
        # filled-but-TP-less scalp is a real open position on this coin;
        # without this, a fresh signal on the same coin could place a real
        # duplicate entry on top of it.
        existing = log_df[(log_df["coin"] == coin) & log_df["status"].isin(["PENDING", "OPEN", "TP_FAILED"])]
        if not existing.empty:
            return {**base_row, "status": "SKIPPED", "detail": "already has a pending/open scalp on this coin"}

    bucket_used = _bucket_used_usd(log_df)
    if bucket_used + BET_SIZE_USD > BUCKET_CAP_USD:
        print(f"  {ticker}: bucket full (${bucket_used:,.2f} + ${BET_SIZE_USD:,.2f} > "
              f"${BUCKET_CAP_USD:,.2f} cap) -- skipping.")
        return {**base_row, "status": "SKIPPED", "detail": f"bucket ${bucket_used:,.2f} would exceed cap"}

    is_buy = sig["direction"] == "LONG"
    sz = broker.round_size(coin, BET_SIZE_USD / sig["price"])
    if sz <= 0:
        return {**base_row, "status": "SKIPPED", "detail": "size rounds to 0"}

    tolerant_px = sig["price"] * (1 + ENTRY_PRICE_TOLERANCE if is_buy else 1 - ENTRY_PRICE_TOLERANCE)
    print(f"  {ticker} ({coin}) [scalp]  {sig['direction']}  size={sz} @ ~${sig['price']:,.6g}  "
          f"sl=${sig['sl']:,.6g}  tp=${sig['tp']:,.6g}  "
          f"(last_return={sig['last_return']:+.4f} vs threshold={sig['threshold']:+.4f}, trend={sig['trend']})")

    status, detail, sl_oid = "DRY_RUN", "no order sent", None
    if args.live:
        try:
            entry_resp = broker.bracket_entry(coin, is_buy, sz, tolerant_px, sig["sl"])
            errors = _order_errors(entry_resp)
            if errors:
                raise RuntimeError("; ".join(errors))
            oids = _order_oids(entry_resp)
            # bracket_entry submits [entry, SL] in that order -- the SL leg's
            # oid is whichever entry ISN'T the entry order itself. Mirrors
            # 30_live_executor.py's own bracket_entry response handling.
            sl_oid = oids[1] if len(oids) > 1 else None
            status, detail = "PENDING", str(entry_resp)
            send_alert(f"{ticker} ({coin}): {sig['direction']} scalp opened, size={sz} "
                       f"@ ~${sig['price']:,.6g}, sl=${sig['sl']:,.6g}, tp=${sig['tp']:,.6g}")
        except Exception as e:
            status, detail = "ERROR", f"entry+SL bracket failed: {e}"
            print(f"  -> ERROR: {e}")
            send_alert(f"{ticker} ({coin}): scalp entry+SL bracket FAILED to place: {e}")

    return {**base_row, "status": status, "detail": detail, "size": sz, "sl_oid": sl_oid}


# ============================================================
# Reconcile -- attach TP once filled, close on max-hold, record P&L on close
# ============================================================
def reconcile(broker, args, log_df):
    for col in ("closed", "exit_price", "realized_pnl", "exit_time", "tp_oid"):
        if col not in log_df.columns:
            log_df[col] = np.nan
    log_df["closed"] = log_df["closed"].fillna(False).astype(bool)

    if log_df.empty:
        return log_df

    open_positions = broker.get_open_positions()
    now = datetime.now(timezone.utc)

    pending_mask = (log_df["status"] == "PENDING") & (~log_df["closed"])
    for idx in log_df[pending_mask].index:
        row = log_df.loc[idx]
        coin = row["coin"]
        if coin in open_positions:
            # Filled -- attach TP now (can't go in the same atomic call as
            # entry+SL, same SDK limitation 30_live_executor.py documents).
            if args.live:
                try:
                    is_buy = row["direction"] == "LONG"
                    tp_resp = broker.take_profit(coin, not is_buy, float(row["size"]), float(row["tp"]))
                    tp_errors = _order_errors(tp_resp)
                    if tp_errors:
                        raise RuntimeError("; ".join(tp_errors))
                    tp_oids = _order_oids(tp_resp)
                    log_df.loc[idx, "tp_oid"] = tp_oids[0] if tp_oids else None
                    log_df.loc[idx, "status"] = "OPEN"
                    log_df.loc[idx, "detail"] = "filled, TP attached"
                except Exception as e:
                    log_df.loc[idx, "status"] = "TP_FAILED"
                    log_df.loc[idx, "detail"] = f"filled (SL already active), TP failed: {e}"
                    print(f"  {row['ticker']} ({coin}) [scalp]: filled, SL live, but TP FAILED: {e}")
                    send_alert(f"{row['ticker']} ({coin}): scalp filled, SL live, but TP FAILED to attach: {e}")
            else:
                log_df.loc[idx, "status"] = "OPEN"
        else:
            age_min = (now - pd.Timestamp(row["timestamp"])).total_seconds() / 60.0
            if age_min >= STALE_ENTRY_MINUTES:
                if args.live:
                    try:
                        for o in broker.get_open_orders():
                            if o.get("coin") == coin:
                                broker.cancel_order(coin, int(o["oid"]))
                    except Exception:
                        pass
                log_df.loc[idx, "status"] = "EXPIRED"
                log_df.loc[idx, "detail"] = f"cancelled unfilled after {age_min:.0f}min"

    open_mask = log_df["status"].isin(["OPEN", "TP_FAILED"]) & (~log_df["closed"])
    for idx in log_df[open_mask].index:
        row = log_df.loc[idx]
        coin = row["coin"]

        if coin not in open_positions:
            # Closed via SL/TP (or manually) -- compute realized P&L from fills.
            entry_ts_ms = int(pd.Timestamp(row["timestamp"]).timestamp() * 1000)
            try:
                fills = broker.get_fills_since(coin, entry_ts_ms)
            except Exception:
                continue
            closes = [f for f in fills if "Close" in f.get("dir", "")]
            if not closes:
                continue
            total_pnl = sum(float(f["closedPnl"]) for f in closes)
            total_sz = sum(float(f["sz"]) for f in closes)
            exit_px = (sum(float(f["px"]) * float(f["sz"]) for f in closes) / total_sz
                       if total_sz else None)
            log_df.loc[idx, "exit_price"] = exit_px
            log_df.loc[idx, "realized_pnl"] = total_pnl
            log_df.loc[idx, "exit_time"] = pd.Timestamp(max(f["time"] for f in closes), unit="ms").isoformat()
            log_df.loc[idx, "closed"] = True
            log_df.loc[idx, "status"] = "CLOSED"
            print(f"  {row['ticker']} ({coin}) [scalp]: closed -- exit~${exit_px:,.6g}  pnl=${total_pnl:+,.2f}")
            send_alert(f"{row['ticker']} ({coin}): scalp closed -- exit~${exit_px:,.6g}  pnl=${total_pnl:+,.2f}")
            continue

        # Still open -- bounded max-hold: a scalp that hasn't resolved via
        # SL/TP within max_hold_minutes has stopped being a scalp setup.
        age_min = (now - pd.Timestamp(row["timestamp"])).total_seconds() / 60.0
        if age_min >= args.max_hold_minutes:
            print(f"  {row['ticker']} ({coin}) [scalp]: max hold ({args.max_hold_minutes}min) reached, closing.")
            if args.live:
                try:
                    broker.market_close(coin)
                    log_df.loc[idx, "detail"] = f"closed at max hold ({args.max_hold_minutes}min)"
                    send_alert(f"{row['ticker']} ({coin}): scalp force-closed at max hold "
                               f"({args.max_hold_minutes}min), hadn't resolved via SL/TP.")
                except Exception as e:
                    print(f"  -> ERROR closing at max hold: {e}")
                    send_alert(f"{row['ticker']} ({coin}): scalp max-hold close FAILED: {e}")
            # Realized P&L recorded on the NEXT cycle's reconcile pass, once
            # the position no longer shows in open_positions (same pattern
            # as the SL/TP close-detection branch above).

    _save_log(log_df)
    return log_df


# ============================================================
# Main
# ============================================================
def run_once(broker, args, universe):
    print("=" * 70)
    print(f"  SCALP TRADER  [{'LIVE' if args.live else 'DRY_RUN'}]  profile={args.profile}  "
          f"bar_interval={args.bar_interval}  max_hold={args.max_hold_minutes}min")
    print(f"  {datetime.now():%Y-%m-%d %H:%M}")
    print(f"  Bucket: ${BET_SIZE_USD:,.0f}/scalp, ${BUCKET_CAP_USD:,.0f} total cap")
    print("=" * 70)

    print("\n  Reconciling open scalps (attach TP / max-hold close / closed P&L)...")
    log_df = reconcile(broker, args, _load_log())

    bucket_used = _bucket_used_usd(log_df)
    if bucket_used >= BUCKET_CAP_USD:
        print(f"\n  Bucket full (${bucket_used:,.2f}/${BUCKET_CAP_USD:,.0f}) -- skipping scan this cycle.")
        return

    # Fetched once per cycle, reused across the whole scan below -- real
    # broker state, so it catches a coin already held by ANOTHER bot/process
    # on this same wallet (e.g. 30_live_executor.py, or a manual position),
    # not just scalps this script itself placed. See try_enter()'s own
    # comment on why this matters once scalp runs on a shared wallet.
    try:
        open_positions = broker.get_open_positions()
    except Exception:
        open_positions = {}   # transient API issue -- fall back to log-only dedup rather than block the whole scan

    print(f"\n  Scanning {len(universe)} ticker(s) for a quantile-extreme scalp setup ({args.bar_interval} bars)...")
    new_rows = []
    for ticker, symbol in universe.items():
        sig = scan_for_signal(symbol, args.bar_interval)
        if sig is None:
            continue
        # log_df grows in-memory as entries are placed THIS cycle (not
        # written to disk until _append_log below) so the bucket cap and
        # per-coin dedup check stay accurate across the whole scan, not
        # just against what was already open at the start of the cycle.
        entry_row = try_enter(broker, ticker, symbol, sig, args, log_df, open_positions)
        new_rows.append(entry_row)
        log_df = pd.concat([log_df, pd.DataFrame([entry_row])], ignore_index=True)
    _append_log(new_rows)

    print("\nScalp trader run complete.")


def main():
    p = argparse.ArgumentParser(description="Fast quantile mean-reversion scalp bot, own wallet, own bucket")
    p.add_argument("--profile", choices=["scalp", "main", "aggressive", "conservative", "testnet"], default="scalp")
    p.add_argument("--live", action="store_true", help="Actually place orders. Without this, dry-run only.")
    p.add_argument("--loop", action="store_true", help="Run forever, sleeping --interval minutes between checks.")
    p.add_argument("--interval", type=int, default=2, metavar="MINUTES",
                   help="Minutes between checks in --loop mode (default 2 -- fast bars need frequent polling). "
                        "Same flag name/meaning as every other bot in this suite (Scout, momentum, Script 30) -- "
                        "NOT the signal's own bar interval, see --bar-interval for that.")
    p.add_argument("--bar-interval", dest="bar_interval", type=str, default=SCALP_INTERVAL_DEFAULT, metavar="BAR_INTERVAL",
                   help=f"Bar interval for the quantile signal itself, e.g. 1m/5m/15m (default {SCALP_INTERVAL_DEFAULT}).")
    p.add_argument("--max-hold-minutes", type=int, default=MAX_HOLD_MINUTES_DEFAULT, metavar="MINUTES",
                   help=f"Force-close a filled scalp that hasn't resolved via SL/TP within this long "
                        f"(default {MAX_HOLD_MINUTES_DEFAULT}).")
    args = p.parse_args()

    if args.profile != "scalp":
        global LOG_PATH
        LOG_PATH = os.path.join(SUITE_DIR, f"{args.profile}_scalp_orders_log.csv")

    broker = HyperliquidBroker(profile=args.profile)
    universe = dl.SYMBOLS or dl.COMMON_SYMBOLS

    if not args.loop:
        run_once(broker, args, universe)
        return

    print(f"[Scalp] Continuous mode -- checking every {args.interval} minute(s). Ctrl+C to stop.\n")
    while True:
        try:
            run_once(broker, args, universe)
        except Exception:
            import traceback
            print(f"\n[Scalp] Iteration failed, will retry next cycle:\n{traceback.format_exc()}")
        try:
            time.sleep(args.interval * 60)
        except KeyboardInterrupt:
            print("\n[Scalp] Stopped.")
            break


if __name__ == "__main__":
    main()
