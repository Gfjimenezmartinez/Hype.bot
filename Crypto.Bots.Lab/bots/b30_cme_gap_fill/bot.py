"""b30 -- CME weekend gap fill, as popularised by Daan Crypto Trades (@DaanCrypto on X).

The idea, from Daan's posts: CME bitcoin futures close Friday 17:00 New York
time and reopen Sunday 18:00, while crypto trades all weekend. The difference
between the Friday close and the Sunday reopen is a "gap", and these gaps
"have shown a tendency to get filled within 1-3 days of CME's reopening".
CME also lists ether futures with the same hours, so ETH is traded too.

  Gap      the coin's Hyperliquid price at Fri 17:00 NY (the CME close proxy)
           vs its price at Sun 18:00 NY (the reopen proxy). CME's own price
           carries a basis over spot, but the GAP is the weekend move, which
           both share.
  Trade    at the first cycle after the reopen, if the gap is >= 1% and price
           hasn't already closed it: trade TOWARD the fill (gap up -> short,
           gap down -> long). Target: the Friday close (the fill).
  Stop     the gap's own size beyond entry (1R = the gap). A gap that keeps
           running the other way by as much again is treated as not filling.
  Time     72h (Daan's "1-3 days"). One trade per coin per weekend.
  Size     1% equity risk x optimal control.

Where Daan gives no rule, this bot decides: the 1% minimum gap, the stop,
and the 72h limit. Published fill rates (e.g. "~77% eventually fill") are
unverified and say nothing about stops; this bot measures the tradable part.
"""
import pandas as pd

TAG = "cme_gap"
NY = "America/New_York"
CONFIG = {"start_equity": 10_000, "cycle": "1h", "cycle_offset_s": 75, "coins": ["BTC", "ETH"],
          "min_gap": 0.01, "hold_h": 72, "risk_pct": 0.01, "late_h": 3}


def _ny(ts):
    ts = pd.Timestamp(ts)
    return (ts.tz_localize("UTC") if ts.tzinfo is None else ts).tz_convert(NY)


def gap_times(now_ny):
    """(friday_close, sunday_reopen) NY timestamps of the most recent weekend whose reopen <= now."""
    sun = (now_ny - pd.Timedelta(days=(now_ny.weekday() - 6) % 7)).normalize() + pd.Timedelta(hours=18)
    if sun > now_ny:
        sun -= pd.Timedelta(days=7)
    return sun - pd.Timedelta(days=2, hours=1), sun


def price_at(h1_ny, t):
    """Open of the 1h bar starting at t (the price at that moment), or None."""
    row = h1_ny[h1_ny.index == t]
    return None if row.empty else float(row["o"].iloc[0])


def plan(fri_px, sun_px, now_px, cfg):
    """Pure: (side, stop, target, gap) or None."""
    gap = sun_px / fri_px - 1
    if abs(gap) < cfg["min_gap"]:
        return None
    side = -1 if gap > 0 else 1                       # trade back toward the Friday close
    if side * (fri_px - now_px) <= 0:                 # already filled before we could enter
        return None
    dist = abs(sun_px - fri_px)
    return side, now_px - side * dist, fri_px, gap


def on_cycle(ctx):
    cfg = ctx.cfg
    now_ny = _ny(ctx.now)
    fri, sun = gap_times(now_ny)
    if not (sun <= now_ny < sun + pd.Timedelta(hours=cfg["late_h"])):
        return
    done = ctx.state.setdefault("done", {})
    prices = ctx.hl.mids()
    for coin in cfg["coins"]:
        key = f"{sun.date()}|{coin}"
        if key in done:
            continue
        h1 = ctx.candles(coin, "1h", 24 * 4, ).copy()
        if h1.empty:
            continue
        h1.index = h1.index.tz_localize("UTC").tz_convert(NY)
        fri_px, sun_px, px = price_at(h1, fri), price_at(h1, sun), prices.get(coin)
        if fri_px is None or sun_px is None or not px:
            continue
        done[key] = True
        p = plan(fri_px, sun_px, px, cfg)
        if p is None:
            ctx.log.info("no trade %s: Fri %.6g Sun %.6g now %.6g", coin, fri_px, sun_px, px)
            continue
        side, stop, target, gap = p
        m, s = ctx.emit(coin, side, px, stop, cfg["risk_pct"], target=target, time_stop_h=cfg["hold_h"], tag=TAG,
                        main=not ctx.book.holds(coin),
                        meta={"fri_close": fri_px, "sun_open": sun_px, "gap": round(gap, 4)})
        ctx.log.info("SIGNAL %s %s gap %+.2f%% px=%.6g stop=%.6g target(fill)=%.6g main=%s shadow=%s",
                     "LONG" if side > 0 else "SHORT", coin, 100 * gap, px, stop, target, bool(m), bool(s))
