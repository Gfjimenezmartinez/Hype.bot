"""
eth_neckline_short.py -- one-off discretionary ETH short, 2026-10-30.

Thesis (user's call, not a systematic signal): ETH put in a daily
head-and-shoulders -- left shoulder $2,666 (9/11), head $2,807 (9/21, retested
$2,777 10/2), right shoulder $2,527 (10/21), neckline ~$2,320-2,360 (lows 9/15
and 10/15) -- and closed below the neckline on 10/29 ($2,253). The textbook
target (head - neckline, projected down) is ~$1,870, the August lows.
Shorting the breakdown itself is the low-odds version (ETH funding was ~-35%
APY: crowded shorts, snap-back risk), so this only fires if price RETESTS
the neckline from below and FAILS there.

Read this before trusting it: chart_pattern_study.py (10/23) found H&S shorts
were the WORST pattern tested on 1h bars across 39 perps (-0.20R vs random
entries with the same stop). The daily version wasn't tested. Size it as a
thesis trade, not a proven edge.

Trigger, on CLOSED 1h Hyperliquid ETH bars since --since (the breakdown):
  - invalidated: two consecutive closes above ZONE_HI ($2,360) -> the
    pattern failed (failed H&S often rips up); refuses for good.
  - retest:      some bar's high reached ZONE_LO ($2,320) after the breakdown.
  - failure:     the latest closed bar, at or after that retest, closed back
                 below ZONE_LO by FAIL_BUFFER (0.5%) -> $2,308.
  - no chasing:  live price within MAX_CHASE (2%) under ZONE_LO; further
                 down the stop is too far for the reward left.

Exits: SL $2,410 (above the $2,400 area, under the right shoulder), TP1
$2,100 for half, TP2 $1,880 (pattern target) for the rest.

Leverage vs risk -- the size comes from the STOP, not the leverage:
  size = equity x --risk-pct / (stop - entry). --leverage only sets how much
  margin that size ties up (and so how far away liquidation sits). "Extra
  leverage" therefore means a bigger --risk-pct; --leverage just has to be
  high enough to afford it. Hard cap: notional <= --max-notional-x x equity.
  After the fill, the script checks the exchange's liquidation price sits
  well beyond the stop and alerts loudly if not.

Safety (same conventions as manual_eth_hike_short.py):
  - Dry run by default; --live to place. One shot -- no loop. Re-run it by
    hand to re-check the trigger.
  - Refuses while the alt book owns ETH (alt_executor.owned_coins): Hyperliquid
    nets one position per coin, so a short would offset the alt package's
    ETH leg, the alt book would see that leg "gone" and market_close ETH --
    closing this short with it.
  - Refuses if ETH already has a position or resting orders on this wallet.
  - Takes 30_live_executor's cross-process entry lock.
  - Entry is a marketable limit WITH its stop attached atomically
    (bracket_entry), so a fill is never unprotected; TP1/TP2 go on right
    after. Logged to live_orders_log.csv as origin="adopted",
    strategy="manual_thesis" -- exempt from every automated force-close.

Usage:
    python eth_neckline_short.py                     # dry run: trigger state + sized plan
    python eth_neckline_short.py --risk-pct 0.03 --leverage 5
    python eth_neckline_short.py --live              # places it IF the trigger is met now
"""
import argparse
import importlib
import time
from datetime import datetime, timezone

import pandas as pd

import alt_executor
import alt_strategy_data as data
from hyperliquid_broker import HyperliquidBroker

_r30 = importlib.import_module("30_live_executor")

COIN = "ETH"
ZONE_LO, ZONE_HI = 2320.0, 2360.0
FAIL_BUFFER = 0.005
MAX_CHASE = 0.02
STOP_PX, TP1_PX, TP2_PX = 2410.0, 2100.0, 1880.0
LIQ_MIN_BEYOND_STOP = 0.05     # liquidation must sit >= 5% above the stop


def check_trigger(bars, since, mid):
    """Pure logic on closed 1h bars (h/l/c, naive-UTC index). Returns
    (state, detail): state in {"FIRE", "WAIT", "INVALID", "MISSED"}."""
    w = bars[bars.index >= since]
    fail_px = ZONE_LO * (1 - FAIL_BUFFER)
    broke = w.index[w.c < fail_px]
    if len(broke) == 0:
        return "WAIT", f"no 1h close below ${fail_px:,.2f} since {since:%m-%d %H:%M} UTC -- no breakdown yet"
    w = w[w.index > broke[0]]   # a retest only counts AFTER the first close below the neckline
    if w.empty:
        return "WAIT", f"broke down at {broke[0]:%m-%d %H:%M} UTC; no bars since"
    above = (w.c > ZONE_HI).astype(int)
    if (above & above.shift(1, fill_value=0)).any():
        t = w.index[(above & above.shift(1, fill_value=0)).astype(bool)][0]
        return "INVALID", (f"two consecutive 1h closes above ${ZONE_HI:,.0f} (by {t:%m-%d %H:%M} UTC) -- "
                           f"the neckline was reclaimed, the pattern failed")
    touched = w.index[w.h >= ZONE_LO]
    if len(touched) == 0:
        return "WAIT", (f"broke down {broke[0]:%m-%d %H:%M} UTC; no retest yet -- highest 1h high since "
                        f"is ${w.h.max():,.2f}, "
                        f"needs ${ZONE_LO:,.0f}")
    last = w.iloc[-1]
    if not (last.c < fail_px):
        return "WAIT", (f"retested ${ZONE_LO:,.0f} at {touched[0]:%m-%d %H:%M} UTC; latest close "
                        f"${last.c:,.2f} hasn't failed back below ${fail_px:,.2f} yet")
    if mid < ZONE_LO * (1 - MAX_CHASE):
        return "MISSED", (f"the retest failed, but price ${mid:,.2f} is already more than {MAX_CHASE:.0%} "
                          f"under ${ZONE_LO:,.0f} -- too far from the ${STOP_PX:,.0f} stop to chase")
    return "FIRE", (f"retested ${ZONE_LO:,.0f} ({touched[0]:%m-%d %H:%M} UTC) and the "
                    f"{w.index[-1]:%m-%d %H:%M} bar closed back below at ${last.c:,.2f}")


def build_plan(broker, mid, risk_pct, leverage, max_notional_x):
    equity = broker.get_equity()
    entry = mid
    risk_per_unit = STOP_PX - entry
    if risk_per_unit <= 0:
        raise RuntimeError(f"price ${entry:,.2f} is at/above the ${STOP_PX:,.0f} stop")
    size = equity * risk_pct / risk_per_unit
    size = min(size, equity * max_notional_x / entry)
    lev = min(int(leverage), int(broker.get_max_leverage(COIN)))
    size = broker.round_size(COIN, size)
    tp1_sz = broker.round_size(COIN, size / 2)
    notional = size * entry
    return {"equity": equity, "entry": entry, "sl": STOP_PX, "tp1": TP1_PX, "tp2": TP2_PX,
            "size": size, "tp1_sz": tp1_sz, "tp2_sz": round(size - tp1_sz, 10),
            "notional": notional, "leverage": lev, "margin": notional / lev,
            "risk_usd": size * risk_per_unit, "reward_tp2_usd": size * (entry - TP2_PX),
            "r_tp1": (entry - TP1_PX) / risk_per_unit, "r_tp2": (entry - TP2_PX) / risk_per_unit}


def print_plan(p):
    print(f"  Entry ~${p['entry']:,.2f}   SL ${p['sl']:,.0f} ({p['sl'] / p['entry'] - 1:+.1%})   "
          f"TP1 ${p['tp1']:,.0f} ({p['r_tp1']:.1f}R, half)   TP2 ${p['tp2']:,.0f} ({p['r_tp2']:.1f}R)")
    print(f"  Size {p['size']} ETH = ${p['notional']:,.2f} notional "
          f"({p['notional'] / p['equity']:.2f}x equity ${p['equity']:,.2f})")
    print(f"  Leverage {p['leverage']}x -> ${p['margin']:,.2f} margin   "
          f"Risk to stop ${p['risk_usd']:,.2f} ({p['risk_usd'] / p['equity']:.1%} of equity)   "
          f"TP2 reward ${p['reward_tp2_usd']:,.2f}")


def place(broker, p):
    """Bracket entry (SL atomic), then TP1/TP2 on the filled size. Returns a status string."""
    if not _r30._acquire_entry_lock(COIN):
        return "REFUSED: entry lock held by another process -- re-run shortly"
    try:
        if COIN in broker.get_open_positions():
            return "REFUSED: an ETH position appeared (race caught)"
        broker.set_leverage(COIN, p["leverage"])
        # Marketable sell limit 0.3% under the mid: fills now as taker, never
        # sells more than 0.3% below the quote.
        resp = broker.bracket_entry(COIN, False, p["size"], p["entry"] * 0.997, STOP_PX)
        errors = _r30._order_errors(resp)
        if errors:
            return "ERROR: " + "; ".join(errors)
        oids = _r30._order_oids(resp)
        entry_oid, sl_oid = (oids + [None, None])[:2]
        pos = None
        for _ in range(10):
            pos = broker.get_open_positions().get(COIN)
            if pos and pos["szi"] < 0:
                break
            time.sleep(1)
        if not pos or pos["szi"] >= 0:
            try:
                broker.cancel_order(COIN, int(entry_oid))
            except Exception:
                pass
            for o in broker.get_frontend_open_orders():   # the reduce-only SL has nothing to protect
                if o.get("coin") == COIN:
                    try:
                        broker.cancel_order(COIN, int(o["oid"]))
                    except Exception:
                        pass
            return "NOT FILLED: entry cancelled, nothing open"
        filled = abs(pos["szi"])
        for o in broker.get_frontend_open_orders():       # unfilled remainder of the entry, if any
            if o.get("coin") == COIN and o.get("oid") == entry_oid:
                broker.cancel_order(COIN, int(entry_oid))
        tp1_sz = broker.round_size(COIN, filled / 2)
        tp2_sz = round(filled - tp1_sz, 10)
        status, detail, tp_oids = "PLACED", "ETH neckline-retest short, SL atomic, TP1/TP2 attached", [None, None]
        try:
            for i, (sz, px) in enumerate(((tp1_sz, TP1_PX), (tp2_sz, TP2_PX))):
                r = broker.take_profit(COIN, True, sz, px)
                if _r30._order_errors(r):
                    raise RuntimeError("; ".join(_r30._order_errors(r)))
                tp_oids[i] = (_r30._order_oids(r) or [None])[0]
        except Exception as e:
            status, detail = "TP_FAILED", f"filled, SL live, TP failed: {e}"
            _r30.send_alert(f"ETH neckline short: filled and SL live, but TP failed: {e}")
        liq = pos.get("liquidation_px")
        if liq is not None and liq < STOP_PX * (1 + LIQ_MIN_BEYOND_STOP):
            _r30.send_alert(f"ETH neckline short: liquidation ${liq:,.2f} is within "
                            f"{LIQ_MIN_BEYOND_STOP:.0%} of the ${STOP_PX:,.0f} stop -- add margin or cut size")
        _r30._append_log([{
            "timestamp": datetime.now(timezone.utc).replace(tzinfo=None).isoformat(),
            "mode": "LIVE", "ticker": COIN, "coin": COIN, "direction": "SHORT",
            "entry_price": pos.get("entry_px") or p["entry"], "sl1": STOP_PX,
            "tp1": TP1_PX, "tp2": TP2_PX, "tp1_sz": tp1_sz, "tp2_sz": tp2_sz,
            "leverage": p["leverage"], "size": filled, "status": status, "closed": False,
            "sl_oid": sl_oid, "tp1_oid": tp_oids[0], "tp2_oid": tp_oids[1],
            "strategy": "manual_thesis", "origin": "adopted", "detail": detail}])
        return (f"{status}: short {filled} ETH @ ${pos.get('entry_px') or p['entry']:,.2f}, "
                f"liquidation ${liq:,.2f}" if liq else f"{status}: short {filled} ETH")
    finally:
        _r30._release_entry_lock(COIN)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--live", action="store_true")
    ap.add_argument("--risk-pct", type=float, default=0.02, help="equity lost if the stop hits (default 2%%)")
    ap.add_argument("--leverage", type=int, default=5)
    ap.add_argument("--max-notional-x", type=float, default=2.0, help="hard cap: notional <= this x equity")
    ap.add_argument("--since", default="2026-10-29 00:00", help="breakdown time, UTC")
    args = ap.parse_args()

    broker = HyperliquidBroker()
    mid = float(broker.get_live_mids()[COIN])
    bars = data.candles(COIN, "1h", 200)
    state, why = check_trigger(bars, pd.Timestamp(args.since), mid)
    print(f"\n  ETH ${mid:,.2f} -- trigger: {state}\n  {why}")

    blockers = []
    if COIN in alt_executor.owned_coins():
        blockers.append("the alt book owns ETH (an open package has an ETH leg) -- a short would net "
                        "against it and the alt book's close-out would close this short too")
    if COIN in broker.get_open_positions():
        blockers.append("ETH already has an open position on this wallet")
    if any(o.get("coin") == COIN for o in broker.get_frontend_open_orders()):
        blockers.append("ETH has resting orders on this wallet")

    p = None
    if state in ("FIRE", "WAIT", "MISSED") and mid < STOP_PX:
        p = build_plan(broker, mid, args.risk_pct, args.leverage, args.max_notional_x)
        print(f"\n  Plan {'(if it fired now)' if state != 'FIRE' else ''}:")
        print_plan(p)
        if p["notional"] < _r30.MIN_TRADE_NOTIONAL_FLOOR:
            blockers.append(f"notional ${p['notional']:.2f} under the ${_r30.MIN_TRADE_NOTIONAL_FLOOR:.0f} floor")
    if p is None and state == "FIRE":
        blockers.append(f"price is at/above the ${STOP_PX:,.0f} stop")
    for b in blockers:
        print(f"  BLOCKED: {b}")

    if state != "FIRE" or blockers:
        print("\n  Nothing placed.")
        return
    if not args.live:
        print("\n  [DRY RUN] trigger met -- re-run with --live to place it.")
        return
    print("\n  " + place(broker, p))


if __name__ == "__main__":
    main()
