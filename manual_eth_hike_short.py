"""
================================================================
manual_eth_hike_short.py — one-off discretionary ETH short
================================================================
NOT part of the automated meanrevert/momentum pipeline -- this is a
single, human-decided thesis trade, built 2026-09-16 after resimulating
the last real Fed rate hike (2023-07-26) against ETH's own real
historical price action:

  Simulated SHORT entries at every day from 2023-07-17 to 2023-08-05
  (spanning well before to well after that hike), held through
  2023-09-15. Max adverse excursion was small everywhere in that window
  (0.3%-2.5%), resolving to profitable within 1-9 days in EVERY case,
  with eventual profit of 18.4%-21.9% reached over the following ~3-4
  weeks. The real damage that cycle came in the WEEKS after the hike,
  not the announcement itself, and included an unpredictable sharp
  capitulation leg (2023-08-17, ETH wicked to $1,493) about three weeks
  out -- not on the hike day.

  Today's setup: ETH already had its own melt-up (2026-08-18/19 breakout)
  and has since retraced from range highs (~$2,550-2,666) back near range
  lows (~$2,397 as of 2026-09-16) heading into today's actual FOMC
  decision (2:00pm ET) -- with BOJ (tomorrow, 02:30 ET) and BoE (tomorrow,
  07:00 ET) still stacked right after it, each a fresh chance for a
  further leg down, same shape as 2023's Aug 17 flash crash being a
  LATER, separate catalyst rather than the hike itself.

Deliberately conservative choices given the "ride out weeks of chop"
thesis, NOT the systematic pipeline's own risk tier:
  - leverage defaults to 3.0x, NOT the 25x ceiling RISK_PROFILES["main"]
    now allows -- high leverage held through weeks of real volatility is
    a liquidation/premature-stop risk that directly contradicts this
    thesis, regardless of what the systematic book uses for its own
    daily-bar signals.
  - stop-loss defaults to 3% above entry -- the 2023 simulation's worst
    case across the ENTIRE 3-week entry window was 2.5%; 3% gives a
    small buffer above the real historical max, not a wide "give it
    room" stop (the historical pattern didn't need wide risk to work).
  - take-profit defaults to 18% below entry -- a bit conservative
    against the 18.4%-21.9% the simulation actually reached, since this
    is meant as a backstop for an unattended fill, not the primary exit
    plan. This is a THESIS trade meant to be manually monitored and
    closed by judgment as it develops, not set-and-forget.

Safety, matching this suite's own established conventions:
  - Dry run by default (prints the full plan, places nothing) --
    requires --live to actually send an order, same as 30_live_executor.py.
  - Acquires the SAME cross-process entry lock 30_live_executor.py uses
    (_acquire_entry_lock) before placing anything, so this can never race
    against the main bot's own systematic logic if it independently
    decides to trade ETH at the same moment.
  - Refuses if ETH is already open on this wallet (no duplicate entry).
  - Logged to the SAME live_orders_log.csv via _append_log(), tagged
    origin="adopted" -- the exact tag manage_open_positions() checks for
    "permanently exempt from every automated force-close" (signal-
    invalidation, stale-thesis time-stop, news-defense auto-close, all
    of it) -- correct here since a bot-generated signal reversing has
    nothing to do with this thesis being right or wrong. strategy is
    tagged "manual_thesis" for clear labeling; this buckets as "manual/
    unknown" in compute_track_record_breakdown(), which is accurate --
    it's a human decision, not a systematic signal.
  - Applies the SAME MIN_TRADE_NOTIONAL_FLOOR/MIN_TRADE_MARGIN_FLOOR
    sanity floors the rest of the suite uses, imported directly rather
    than re-declared, so a change to those later doesn't silently
    diverge from what this script enforces.

Usage:
    python manual_eth_hike_short.py                              # dry run, defaults
    python manual_eth_hike_short.py --stop-pct 0.04               # wider stop
    python manual_eth_hike_short.py --leverage 2 --max-risk-pct 0.015
    python manual_eth_hike_short.py --live                        # ACTUALLY PLACES THE ORDER
================================================================
"""
import argparse
import importlib
import time
from datetime import datetime, timezone

import pandas as pd

import daily_structure
from hyperliquid_broker import HyperliquidBroker

_r17 = importlib.import_module("17_trade_planner")
_r30 = importlib.import_module("30_live_executor")

TICKER = "ETH"
COIN = "ETH"


def build_plan(broker: HyperliquidBroker, stop_pct: float, tp_pct: float, leverage: float,
               max_risk_pct: float, max_position_pct: float) -> dict:
    """Pure planning step (no orders placed) -- fetches the live price and
    equity, computes entry/SL/TP/size, returns the full plan dict. Safe to
    call in dry-run mode; build_plan()/place() are deliberately split so
    the dry-run print path and the real placement path use the EXACT same
    numbers, never two independently-computed versions that could drift."""
    mids = broker.get_live_mids()
    if COIN not in mids:
        raise RuntimeError(f"{COIN} not in live mids -- can't price this without a live quote.")
    price = float(mids[COIN])

    entry = price
    sl = broker.round_price(COIN, entry * (1 + stop_pct))
    tp = broker.round_price(COIN, entry * (1 - tp_pct)) if tp_pct else None

    equity = broker.get_equity()
    shares, position_pct = _r17.calc_position_size(
        equity, entry, stop_pct, leverage,
        max_risk_pct=max_risk_pct, max_position_pct=max_position_pct)
    shares = broker.round_size(COIN, shares)
    notional = shares * entry
    margin = notional / leverage if leverage else 0.0

    # tp1_sz/tp2_sz split (2026-09-16, real bug found live -- the first
    # version of this script left both unset, which fell into
    # 30_live_executor.py's reconcile_pending_entries() generic "meanrevert-
    # shaped" TP-attach branch (this strategy tag isn't "momentum"/"news",
    # so it doesn't get that branch's single-full-size-leg treatment). That
    # branch always tries to place BOTH tp1 AND tp2 legs, defaulting a
    # missing size to 0.0 -- a size-0 order at the also-missing (NaN) tp2
    # price got rejected by the exchange, which raised and failed the
    # WHOLE attach including the perfectly good tp1 leg. Real result: the
    # live ETH short sat for ~40min with only its SL live, no TP at all,
    # status TP_FAILED. Fix: split into two REAL, non-zero legs at the
    # SAME price (tp2 bridges to tp1, same as the row's own tp2 field) --
    # exactly the shape meanrevert entries always use, just with both legs
    # targeting one logical level instead of two.
    tp1_sz = broker.round_size(COIN, shares / 2)
    tp2_sz = round(shares - tp1_sz, 10)

    return {
        "ticker": TICKER, "coin": COIN, "direction": "SHORT", "entry": entry,
        "sl1": sl, "tp1": tp, "leverage": leverage, "shares": shares,
        "notional": notional, "margin": margin, "equity": equity,
        "position_pct": position_pct, "stop_pct": stop_pct, "tp_pct": tp_pct,
        "tp1_sz": tp1_sz, "tp2_sz": tp2_sz,
    }


def print_plan(plan: dict):
    print("\n  === manual_eth_hike_short.py -- plan ===")
    print(f"  Direction:      SHORT {plan['ticker']} ({plan['coin']})")
    print(f"  Entry (live):   ${plan['entry']:,.2f}")
    print(f"  Stop-loss:      ${plan['sl1']:,.2f}  ({plan['stop_pct']*100:.2f}% above entry)")
    if plan["tp1"]:
        print(f"  Take-profit:    ${plan['tp1']:,.2f}  ({plan['tp_pct']*100:.2f}% below entry, "
              f"BACKSTOP ONLY -- meant to be manually managed, not the primary exit plan)")
    else:
        print("  Take-profit:    none set -- fully manual exit")
    print(f"  Leverage:       {plan['leverage']:.1f}x  (deliberately modest -- see this file's own "
          f"header comment on why NOT the systematic book's 25x ceiling)")
    print(f"  Size:           {plan['shares']} {plan['coin']}  (${plan['notional']:,.2f} notional, "
          f"${plan['margin']:,.2f} margin)")
    print(f"  Account equity: ${plan['equity']:,.2f}  ({plan['position_pct']:.1f}% of equity)")


def place(broker: HyperliquidBroker, plan: dict, live: bool) -> dict:
    """Applies the same MIN_TRADE_NOTIONAL_FLOOR/MIN_TRADE_MARGIN_FLOOR
    sanity floors the rest of the suite uses, acquires the cross-process
    entry lock, refuses a duplicate if ETH is already open, and either
    prints a dry-run summary or places the real bracket order + logs it.
    Returns a status dict; never raises on an expected refusal (duplicate
    position, floor miss, lock held) -- only on a genuine unexpected
    broker error during a --live placement."""
    if plan["notional"] < _r30.MIN_TRADE_NOTIONAL_FLOOR:
        return {"status": "REFUSED",
                "detail": f"notional ${plan['notional']:.2f} below ${_r30.MIN_TRADE_NOTIONAL_FLOOR:.0f} floor"}
    if plan["margin"] < _r30.MIN_TRADE_MARGIN_FLOOR:
        return {"status": "REFUSED",
                "detail": f"margin ${plan['margin']:.2f} below ${_r30.MIN_TRADE_MARGIN_FLOOR:.0f} floor"}

    open_positions = broker.get_open_positions()
    if COIN in open_positions:
        return {"status": "REFUSED", "detail": f"{COIN} already has an open position on this wallet"}

    if not live:
        return {"status": "DRY_RUN", "detail": "no order sent -- pass --live to actually place it"}

    if not _r30._acquire_entry_lock(COIN):
        return {"status": "REFUSED", "detail": "entry lock held by another process -- try again shortly"}
    try:
        # Re-check under the lock -- same race-closing pattern
        # 30_live_executor.py's own _process_ticker() uses.
        fresh_positions = broker.get_open_positions()
        if COIN in fresh_positions:
            return {"status": "REFUSED", "detail": f"{COIN} position opened by another process (race caught)"}

        broker.set_leverage(COIN, plan["leverage"])
        entry_resp = broker.bracket_entry(COIN, False, plan["shares"], plan["entry"], plan["sl1"])
        errors = _r30._order_errors(entry_resp)
        if errors:
            return {"status": "ERROR", "detail": "; ".join(errors)}

        entry_oids = _r30._order_oids(entry_resp)
        entry_oid = entry_oids[0] if entry_oids else None
        try:
            fresh_orders = broker.get_open_orders()
        except Exception:
            fresh_orders = []
        sl_oid = next((o.get("oid") for o in fresh_orders
                       if o.get("coin") == COIN and o.get("oid") != entry_oid), None)

        row = {
            "timestamp": datetime.now(timezone.utc).replace(tzinfo=None).isoformat(),
            "mode": "LIVE", "ticker": TICKER, "coin": COIN, "direction": "SHORT",
            "entry_price": plan["entry"], "sl1": plan["sl1"], "tp1": plan["tp1"],
            # tp2 == tp1 (2026-09-16) -- this trade only ever has one real TP
            # level, same bridge 30_live_executor.py's own momentum entries use
            # for a single-TP strategy going through tranche-averaging (see
            # that file's own comment on tp2 bridging) -- reconcile_tranches()
            # needs a real tp2 to compute a new TP2 leg IF add_critical_level()
            # below is ever used on this position later.
            "tp2": plan["tp1"],
            "tp1_sz": plan["tp1_sz"], "tp2_sz": plan["tp2_sz"],
            "leverage": plan["leverage"], "size": plan["shares"], "status": "PENDING",
            "closed": False, "sl_oid": sl_oid, "strategy": "manual_thesis", "origin": "adopted",
            "detail": "manual ETH short -- 2023 rate-hike-analog thesis, see this file's own header",
        }
        _r30._append_log([row])
        return {"status": "PLACED", "detail": str(entry_resp), "sl_oid": sl_oid}
    finally:
        _r30._release_entry_lock(COIN)


def find_open_row(log_df: pd.DataFrame):
    """Locates this script's own open position row (strategy=="manual_thesis",
    ticker==ETH, not closed) -- shared by --repair-tp and --add. Returns
    (index, row) or (None, None) if there isn't one. Deliberately keyed on
    strategy, not just coin -- if the systematic book ever independently
    opens its own ETH position, this must never touch that row."""
    if log_df.empty:
        return None, None
    mask = ((log_df["ticker"] == TICKER) & (log_df["strategy"] == "manual_thesis")
            & (~log_df["closed"].fillna(False).astype(bool)))
    matches = log_df[mask]
    if matches.empty:
        return None, None
    idx = matches.index[-1]   # most recent if somehow more than one
    return idx, log_df.loc[idx]


def repair_tp(broker: HyperliquidBroker, live: bool) -> dict:
    """Re-attempts attaching TP for this script's own open row when it's
    stuck in TP_FAILED (real incident, 2026-09-16 -- see build_plan()'s own
    comment on the tp1_sz/tp2_sz bug that caused it). Never touches SL --
    that's already live and untouched by this failure mode. Safe to call
    any time; a no-op if there's nothing to repair."""
    log_df = _r30._load_log()
    idx, row = find_open_row(log_df)
    if row is None:
        return {"status": "REFUSED", "detail": "no open manual_thesis ETH row found"}
    if row["status"] != "TP_FAILED":
        return {"status": "REFUSED", "detail": f"row status is {row['status']!r}, not TP_FAILED -- nothing to repair"}

    open_positions = broker.get_open_positions()
    if COIN not in open_positions:
        return {"status": "REFUSED", "detail": f"{COIN} has no open position on this wallet -- can't attach a TP to nothing"}
    current_sz = abs(open_positions[COIN]["szi"])
    tp_price = float(row["tp1"]) if pd.notna(row["tp1"]) else None
    if tp_price is None:
        return {"status": "REFUSED", "detail": "row has no tp1 price recorded -- nothing to attach"}

    tp1_sz = broker.round_size(COIN, current_sz / 2)
    tp2_sz = round(current_sz - tp1_sz, 10)
    print("\n  === manual_eth_hike_short.py -- TP repair ===")
    print(f"  {TICKER} ({COIN}): would attach TP1 {tp1_sz} + TP2 {tp2_sz} @ ${tp_price:,.2f} "
          f"(current position size {current_sz})")

    if not live:
        return {"status": "DRY_RUN", "detail": "no order sent -- pass --live to actually attach it"}

    is_buy = row["direction"] == "LONG"
    try:
        tp1_resp = _r30._retry(lambda: broker.take_profit(COIN, not is_buy, tp1_sz, tp_price))
        tp2_resp = _r30._retry(lambda: broker.take_profit(COIN, not is_buy, tp2_sz, tp_price))
        errors = _r30._order_errors(tp1_resp) + _r30._order_errors(tp2_resp)
        if errors:
            return {"status": "ERROR", "detail": "; ".join(errors)}
        tp1_oids, tp2_oids = _r30._order_oids(tp1_resp), _r30._order_oids(tp2_resp)
        log_df.loc[idx, "tp1_oid"] = tp1_oids[0] if tp1_oids else None
        log_df.loc[idx, "tp2_oid"] = tp2_oids[0] if tp2_oids else None
        log_df.loc[idx, "tp1_sz"] = tp1_sz
        log_df.loc[idx, "tp2_sz"] = tp2_sz
        log_df.loc[idx, "status"] = "PLACED"
        log_df.loc[idx, "detail"] = "TP repaired manually after original TP_FAILED (see manual_eth_hike_short.py --repair-tp)"
        _r30._save_log(log_df)
        return {"status": "REPAIRED", "detail": f"tp1_oid={tp1_oids}, tp2_oid={tp2_oids}"}
    except Exception as e:
        return {"status": "ERROR", "detail": str(e)}


def find_critical_add_level(broker: HyperliquidBroker, price: float, timeframe: str) -> float:
    """Picks the nearest real structural level in the direction that would
    make a SHORT add favorable (a resistance zone ABOVE current price -- if
    price rallies back up into supply and stalls there, that's a better add
    price than an arbitrary %, same logic 30_live_executor.py's own
    quantile tranche-2 target chases, just density-zone-based instead of
    distribution-quantile-based since this is a manual/discretionary add,
    not a systematic one). Raises if no zone data is available -- never
    silently falls back to an arbitrary price for a discretionary add."""
    # symbol deliberately NOT passed -- get_density_zones() derives the real
    # exchange market string itself (COMMON_SYMBOLS.get(ticker, f"{ticker}/
    # USDC:USDC")); passing symbol=COIN ("ETH") here overrode that with the
    # bare ticker, which the exchange doesn't recognize as a market symbol
    # (real bug hit live while testing this: "hyperliquid does not have
    # market symbol ETH", silently swallowed by get_density_zones()'s own
    # fail-open contract into an empty zone list -- looked like "no zones
    # found" rather than the actual fetch error).
    zones = daily_structure.get_density_zones(TICKER, price=price,
                                               timeframe=timeframe, lookback_days=90)
    candidates = zones.get("resistance_zones") or []
    if not candidates:
        raise RuntimeError(f"no {timeframe} resistance zones found above ${price:,.2f} -- "
                            f"can't pick a critical add level without real structure data")
    level_price, density = min(candidates, key=lambda z: abs(z[0] - price))
    return level_price


def place_add(broker: HyperliquidBroker, add_size_fraction: float, timeframe: str, live: bool) -> dict:
    """Adds to the existing open ETH short at a real critical (density-zone)
    level instead of an arbitrary price, reusing 30_live_executor.py's own
    ALREADY-LIVE tranche-averaging machinery (reconcile_tranches(), driven
    by the main bot's own --loop) to finalize the average entry, stop, and
    TP once/if this fills -- rather than duplicating that averaging math
    here. This function only: finds the open row, computes the critical
    level, places a GTC limit add order at it, and writes the SAME fields
    30_live_executor.py's own tranche-2 entries write (tranche2_oid,
    tranche2_trigger_px, tranche2_status="RESTING", status="SL_ONLY") so
    reconcile_tranches() picks it up and finalizes it on a later cycle
    exactly as it would for any of the bot's own tranche-2 adds."""
    log_df = _r30._load_log()
    idx, row = find_open_row(log_df)
    if row is None:
        return {"status": "REFUSED", "detail": "no open manual_thesis ETH row found -- nothing to add to"}
    if row["status"] not in ("PLACED", "TP_FAILED"):
        return {"status": "REFUSED", "detail": f"row status is {row['status']!r} -- refusing to add "
                                                f"until the original entry has fully settled (PLACED/TP_FAILED)"}
    if pd.notna(row.get("tranche2_status")) and row.get("tranche2_status") == "RESTING":
        return {"status": "REFUSED", "detail": "an add is already resting on this position (tranche2_status=RESTING)"}

    open_positions = broker.get_open_positions()
    if COIN not in open_positions:
        return {"status": "REFUSED", "detail": f"{COIN} has no open position on this wallet"}

    mids = broker.get_live_mids()
    if COIN not in mids:
        raise RuntimeError(f"{COIN} not in live mids -- can't price this without a live quote.")
    price = float(mids[COIN])

    level_price = find_critical_add_level(broker, price, timeframe)
    add_px = broker.round_price(COIN, level_price)
    original_sz = float(row["size"])
    add_sz = broker.round_size(COIN, original_sz * add_size_fraction)

    print("\n  === manual_eth_hike_short.py -- add at critical level ===")
    print(f"  {TICKER} ({COIN}) SHORT: current price ${price:,.2f}, original entry ${float(row['entry_price']):,.2f}")
    print(f"  Nearest {timeframe} resistance zone: ${add_px:,.2f}  (add {add_sz} {COIN}, "
          f"{add_size_fraction*100:.0f}% of the original {original_sz} {COIN} tranche)")
    print("  On fill: reconcile_tranches() (running inside the main bot's own --loop) will "
          "re-average entry/stop/TP across both tranches, same as any systematic tranche-2 add.")

    if add_sz <= 0:
        return {"status": "REFUSED", "detail": "add size rounds to 0 -- add_size_fraction too small for this lot size"}

    if not live:
        return {"status": "DRY_RUN", "detail": "no order sent -- pass --live to actually place it"}

    if not _r30._acquire_entry_lock(COIN):
        return {"status": "REFUSED", "detail": "entry lock held by another process -- try again shortly"}
    try:
        is_buy = row["direction"] == "LONG"
        add_resp = _r30._retry(lambda: broker.limit_entry(COIN, is_buy, add_sz, add_px))
        errors = _r30._order_errors(add_resp)
        if errors:
            return {"status": "ERROR", "detail": "; ".join(errors)}
        add_oids = _r30._order_oids(add_resp)
        add_oid = add_oids[0] if add_oids else None

        # tp2 backfill (needed by reconcile_tranches()'s finalize math,
        # which reads row["tp2"] directly) -- covers a row placed before
        # this script's own tp2==tp1 bridge fix (2026-09-16) existed.
        if pd.isna(row.get("tp2")) and pd.notna(row.get("tp1")):
            log_df.loc[idx, "tp2"] = float(row["tp1"])

        log_df.loc[idx, "status"] = "SL_ONLY"
        log_df.loc[idx, "tranche2_oid"] = add_oid
        log_df.loc[idx, "tranche2_trigger_px"] = add_px
        log_df.loc[idx, "tranche2_status"] = "RESTING" if add_oid is not None else "FAILED"
        log_df.loc[idx, "detail"] = (f"add order resting at critical {timeframe} level ${add_px:,.2f} -- "
                                      f"watching for fill (see manual_eth_hike_short.py --add)")
        _r30._save_log(log_df)
        return {"status": "RESTING", "detail": str(add_resp), "add_oid": add_oid, "add_px": add_px}
    finally:
        _r30._release_entry_lock(COIN)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--live", action="store_true", help="Actually place the order. Without this, dry run only.")
    # "aggressive" deliberately excluded -- shares main's exact wallet
    # credentials (a real, confirmed bug), permanently retired 2026-08-19
    # rather than fixed; never offer it as a choice here.
    p.add_argument("--profile", default="main",
                   choices=[p for p in _r30.RISK_PROFILES if p != "aggressive"],
                   help="Which wallet to trade on (default main).")
    p.add_argument("--stop-pct", type=float, default=0.03,
                   help="Stop-loss distance above entry, as a fraction (default 0.03 = 3%%). "
                        "See this file's own header for why 3%% -- the 2023 analog's worst case "
                        "across a 3-week entry window was 2.5%%.")
    p.add_argument("--tp-pct", type=float, default=0.18,
                   help="Backstop take-profit distance below entry, as a fraction (default 0.18 = 18%%). "
                        "Pass 0 to disable and manage the exit fully manually.")
    p.add_argument("--leverage", type=float, default=3.0,
                   help="Leverage (default 3.0x -- deliberately modest for a multi-week hold, "
                        "see this file's own header for why).")
    p.add_argument("--max-risk-pct", type=float, default=0.02,
                   help="Fraction of equity risked to the stop (default 0.02, matches the "
                        "systematic book's own Kelly-derived default).")
    p.add_argument("--max-position-pct", type=float, default=50.0,
                   help="Hard cap on this position as %% of equity (default 50).")
    p.add_argument("--repair-tp", action="store_true",
                   help="Re-attempt attaching TP to this script's own open row if it's stuck in "
                        "TP_FAILED (real incident, 2026-09-16 -- see build_plan()'s own comment). "
                        "Never touches SL. Mutually exclusive with a fresh entry / --add.")
    p.add_argument("--add", action="store_true",
                   help="Add to the existing open ETH short at the nearest real critical "
                        "(density-zone) level instead of opening a fresh entry. Reuses "
                        "30_live_executor.py's own tranche-averaging machinery to finalize the "
                        "combined position once it fills. Requires an existing open manual_thesis "
                        "ETH row.")
    p.add_argument("--add-size-fraction", type=float, default=1.0,
                   help="Add size as a fraction of the ORIGINAL tranche size (default 1.0 = same "
                        "size as the first entry, matching 30_live_executor.py's own bounded "
                        "2-tranche averaging).")
    p.add_argument("--add-timeframe", default="weekly", choices=["daily", "weekly", "monthly"],
                   help="Which density-zone timeframe to search for the critical level (default "
                        "weekly -- matches this thesis's multi-week hold horizon).")
    p.add_argument("--wait", action="store_true",
                   help="With --add: if the original entry is still PENDING (GTC bracket not yet "
                        "filled), poll every 15s until it settles (PLACED/TP_FAILED) instead of "
                        "refusing immediately, then place the add -- one run, no need to come back "
                        "and retype the command once the entry fills. Bounded by "
                        "--wait-timeout-min; still places the add exactly once, using the same "
                        "level/size logic as a plain --add -- this only removes the wait for the "
                        "entry to settle, it does NOT poll price or re-pick the level (the add "
                        "order itself is a GTC limit that rests on the exchange and fires on its "
                        "own whenever/if price reaches it -- no polling needed for that part "
                        "either, live or not).")
    p.add_argument("--wait-timeout-min", type=float, default=30.0,
                   help="Max minutes --wait polls for the entry to settle before giving up "
                        "(default 30).")
    args = p.parse_args()

    broker = HyperliquidBroker(profile=args.profile)

    if args.repair_tp:
        result = repair_tp(broker, args.live)
        print(f"\n  Status: {result['status']}  --  {result['detail']}")
        if result["status"] == "DRY_RUN":
            print("  Re-run with --live to actually attach it.")
        return

    if args.add:
        if args.wait:
            deadline = time.time() + args.wait_timeout_min * 60
            print(f"\n  --wait: polling every 15s (up to {args.wait_timeout_min:.0f}min) for the "
                  f"{TICKER} entry to settle before adding...")
            while True:
                log_df = _r30._load_log()
                _, row = find_open_row(log_df)
                if row is None:
                    print(f"  No open manual_thesis {TICKER} row found -- nothing to wait for.")
                    return
                if row["status"] in ("PLACED", "TP_FAILED"):
                    print(f"  Entry settled (status={row['status']}) -- proceeding with add.")
                    break
                if time.time() >= deadline:
                    print(f"  Timed out after {args.wait_timeout_min:.0f}min (entry still "
                          f"{row['status']}) -- no add placed. Re-run once it's filled.")
                    return
                time.sleep(15)

        result = place_add(broker, args.add_size_fraction, args.add_timeframe, args.live)
        print(f"\n  Status: {result['status']}  --  {result['detail']}")
        if result["status"] == "DRY_RUN":
            print("  Re-run with --live to actually place this order.")
        return

    plan = build_plan(broker, args.stop_pct, args.tp_pct, args.leverage,
                       args.max_risk_pct, args.max_position_pct)
    print_plan(plan)

    result = place(broker, plan, args.live)
    print(f"\n  Status: {result['status']}  --  {result['detail']}")
    if result["status"] == "DRY_RUN":
        print("  Re-run with --live to actually place this order.")


if __name__ == "__main__":
    main()
