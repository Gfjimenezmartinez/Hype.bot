"""
Position theoretical-value P/L (2026-11-04) -- read-only, never places,
cancels, or modifies an order.

The exchange's unrealizedPnl marks every position at the mark price. What
you could actually realize closing NOW is less: a long sells into the bids
(a short buys the asks), a position bigger than the top level walks down
the book, and the close pays the taker fee. Per open position this reports:

  upnl_mark      exchange uPnL (mark price)
  upnl_micro     uPnL at the L1 micro-price (size-weighted fair value)
  upnl_exit      uPnL if closed now: walk the live L2 book for the full
                 size, minus taker fee -- the "liquidation value"
  exit_cost      upnl_mark - upnl_exit (spread + depth + fee)
  book_depth_ok  False if the top-20 levels can't absorb the whole size
  sl_px / to_sl  nearest resting reduce-only stop and $ P/L if it fills
                 at its trigger (minus fee; real stop fills slip further)
  tp_px / to_tp  size-weighted resting take-profits and $ P/L if all fill
  uncovered_sz   size with no take-profit order resting
  p_tp_first     probability price reaches the (size-weighted) TP before
                 the SL under a driftless random walk in log price
  liq_dist_%     distance from mid to the liquidation price

NOTE on p_tp_first: under zero drift ANY stop/target bracket has expected
value equal to the current price (optional stopping), so p x to_tp +
(1-p) x to_sl just reproduces upnl_mid. It's shown as context (how
lopsided the bracket is), not as an edge estimate.

Usage: python position_theo.py [--profile main]
"""
import argparse
import math

import pandas as pd

import alt_strategy_data as data

TAKER_FEE = 0.00045
BOOK_LEVELS = 20


def walk_book(levels, size):
    """Average fill price for `size` against one side of an L2 book
    (list of {"px","sz"} best first). Returns (avg_px, filled_fully)."""
    left, cost = size, 0.0
    for lv in levels[:BOOK_LEVELS]:
        px, sz = float(lv["px"]), float(lv["sz"])
        take = min(left, sz)
        cost += take * px
        left -= take
        if left <= 1e-12:
            return cost / size, True
    filled = size - left
    if filled <= 0:
        return None, False
    # Unfilled remainder priced at the last level seen -- optimistic, flagged.
    last = float(levels[min(len(levels), BOOK_LEVELS) - 1]["px"])
    return (cost + left * last) / size, False


def micro_price(bids, asks):
    bb, ba = float(bids[0]["px"]), float(asks[0]["px"])
    bs, as_ = float(bids[0]["sz"]), float(asks[0]["sz"])
    return (bb * as_ + ba * bs) / (bs + as_) if bs + as_ > 0 else (bb + ba) / 2


def classify_orders(coin, side, mid, orders):
    """Splits `coin`'s resting reduce-only orders into (stops, tps), each a
    list of (px, sz). Uses frontendOpenOrders fields (orderType/triggerPx)."""
    close_side = "A" if side == "LONG" else "B"
    stops, tps = [], []
    for o in orders:
        if o.get("coin") != coin or o.get("side") != close_side or not o.get("reduceOnly", False):
            continue
        px = float(o["triggerPx"]) if o.get("isTrigger") and o.get("triggerPx") else float(o["limitPx"])
        sz = float(o["sz"])
        is_stop = "Stop" in (o.get("orderType") or "")
        adverse = px < mid if side == "LONG" else px > mid
        if is_stop or (o.get("isTrigger") and adverse):
            stops.append((px, sz))
        elif not adverse:
            tps.append((px, sz))
    return stops, tps


def p_target_first(px, sl, tp):
    """Driftless log-price hitting probability of tp before sl."""
    if not (sl and tp) or px <= 0 or sl <= 0 or tp <= 0:
        return None
    lo, hi = sorted((sl, tp))
    if not lo < px < hi:
        return None
    p_up = (math.log(px) - math.log(lo)) / (math.log(hi) - math.log(lo))
    return p_up if tp > sl else 1 - p_up


def theo_row(coin, pos, book, orders):
    side, sz, entry = pos["side"], abs(pos["szi"]), pos["entry_px"]
    s = 1 if side == "LONG" else -1
    bids, asks = book["levels"][0], book["levels"][1]
    mid = (float(bids[0]["px"]) + float(asks[0]["px"])) / 2
    micro = micro_price(bids, asks)
    exit_px, full = walk_book(bids if side == "LONG" else asks, sz)
    upnl_mark = pos["unrealized_pnl"]
    upnl_exit = s * sz * (exit_px - entry) - TAKER_FEE * sz * exit_px
    stops, tps = classify_orders(coin, side, mid, orders)
    # nearest stop = the one that fires first
    sl = (max if side == "LONG" else min)(stops, key=lambda x: x[0])[0] if stops else None
    tp_sz = sum(q for _, q in tps)
    tp = sum(p * q for p, q in tps) / tp_sz if tp_sz else None
    to_sl = s * sz * (sl - entry) - TAKER_FEE * sz * sl if sl else None
    to_tp = (sum(s * q * (p - entry) - TAKER_FEE * q * p for p, q in tps) if tps else None)
    liq = pos.get("liquidation_px")
    return {"coin": coin, "side": side, "size": sz, "entry": entry, "mid": mid,
            "upnl_mark": upnl_mark, "upnl_micro": s * sz * (micro - entry),
            "upnl_exit": upnl_exit, "exit_cost": upnl_mark - upnl_exit, "book_depth_ok": full,
            "sl_px": sl, "to_sl": to_sl, "tp_px": tp, "to_tp": to_tp,
            "uncovered_sz": max(0.0, sz - tp_sz), "p_tp_first": p_target_first(mid, sl, tp),
            "liq_dist_%": abs(liq / mid - 1) * 100 if liq else None}


def theo_table(positions, orders, book_fn=None):
    """positions: broker.get_open_positions(); orders: broker.get_frontend_open_orders().
    book_fn(coin) -> l2Book dict (default: public info API). A coin whose book
    fails is skipped, never raised."""
    book_fn = book_fn or (lambda c: data.info({"type": "l2Book", "coin": c}))
    rows = []
    for coin, pos in positions.items():
        try:
            book = book_fn(coin)
            if not book["levels"][0] or not book["levels"][1] or not pos.get("entry_px"):
                continue
            rows.append(theo_row(coin, pos, book, orders))
        except Exception as e:
            print(f"  [theo] {coin}: skipped ({e})")
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", default="main")
    args = ap.parse_args()
    from hyperliquid_broker import HyperliquidBroker
    b = HyperliquidBroker(profile=args.profile)
    df = theo_table(b.get_open_positions(), b.get_frontend_open_orders())
    if df.empty:
        print("no open positions"); return
    pd.set_option("display.width", 220)
    print(df.round(4).to_string(index=False))
    print(f"\nTotal  mark uPnL ${df.upnl_mark.sum():,.2f}   close-now value ${df.upnl_exit.sum():,.2f}   "
          f"exit cost ${df.exit_cost.sum():,.2f}")
    print(f"       if every stop fills ${df.to_sl.fillna(0).sum():,.2f}   "
          f"if every TP fills ${df.to_tp.fillna(0).sum():,.2f}")


if __name__ == "__main__":
    main()
