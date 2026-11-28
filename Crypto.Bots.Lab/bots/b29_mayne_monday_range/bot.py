"""b29 -- Trader Mayne's Monday Range strategy, mechanised (hourly).

Source: "Trader Mayne's Monday Range Strategy -- checklist and setup guide"
(FX Replay, 2025) and Mayne's own posts ("an easy and mechanical strategy to
trade cryptos ... usually 1 trade a week"). Rules as written there:

  Range    Monday's high, low and opening price, New York time (00:00-23:59).
  Trend    daily SuperTrend. Longs only in a daily uptrend, shorts only in a
           downtrend. (Settings aren't given; TradingView's default 10 / 3.)
  Entry 1  RANGE RECLAIM: a 1h candle CLOSES beyond the Monday high/low, then
           a 1h candle closes back inside -> market entry in the trend's
           direction. Stop at the most recent low/high (the sweep's extreme).
           Target the other side of the range; stop to break-even once the
           range midpoint trades.
  Entry 2  MONDAY OPEN SWEEP: price sweeps the Monday open (a wick counts),
           then a candle closes back on the other side -> enter. Longs need a
           GREEN close and the open in the BOTTOM half of the range; shorts a
           RED close and the open in the TOP half. Stop at the sweep's
           low/high, target the other side of the range, no management.
  Filters  every trade must offer >= 2R to its target; no trades on Friday or
           Saturday (New York); a 2nd attempt after a failed 1st is allowed.

Where the guide is silent, this bot decides (and says so):
  * one position per coin at a time, at most 2 attempts per coin per week;
  * a trade still open at the next Monday 00:00 NY is closed (new range);
  * stops closer than 0.25% are skipped (fees would dominate the 1R);
  * universe: BTC, ETH and the most liquid perps (Mayne trades "BTC, ETH or
    other crypto assets"); 1% equity risk x optimal control, max 4 open.
"""
import numpy as np
import pandas as pd

TAG = "mayne_monday"
NY = "America/New_York"
CONFIG = {"start_equity": 10_000, "cycle": "1h", "cycle_offset_s": 165,
          "always": ["BTC", "ETH"], "top_n": 20, "min_day_vlm": 20_000_000,
          "st_period": 10, "st_mult": 3.0, "min_rr": 2.0, "min_stop_pct": 0.0025,
          "max_attempts": 2, "risk_pct": 0.01, "max_open": 4}


def supertrend_dir(df, period=10, mult=3.0):
    """Pure: +1 / -1 SuperTrend direction of the LAST closed bar (TradingView's
    definition, ATR = Wilder RMA). df: o/h/l/c, oldest first."""
    h, l, c = df["h"].values, df["l"].values, df["c"].values
    if len(c) < period + 2:
        return 0
    tr = np.maximum(h[1:] - l[1:], np.maximum(abs(h[1:] - c[:-1]), abs(l[1:] - c[:-1])))
    tr = np.r_[h[0] - l[0], tr]
    atr = pd.Series(tr).ewm(alpha=1 / period, adjust=False).mean().values
    hl2 = (h + l) / 2
    up, dn = hl2 - mult * atr, hl2 + mult * atr
    d = 1
    for i in range(1, len(c)):
        if c[i - 1] > up[i - 1]:
            up[i] = max(up[i], up[i - 1])
        if c[i - 1] < dn[i - 1]:
            dn[i] = min(dn[i], dn[i - 1])
        if d == -1 and c[i] > dn[i - 1]:
            d = 1
        elif d == 1 and c[i] < up[i - 1]:
            d = -1
    return d


def week_start(now_ny):
    """Monday 00:00 NY of the week containing now_ny (tz-aware NY timestamp)."""
    return (now_ny - pd.Timedelta(days=now_ny.weekday())).normalize()


def monday_range(h1, now_ny):
    """Pure: (high, low, open, mid) of this week's Monday (NY), or None if Monday
    isn't complete yet. h1: 1h bars indexed by bar OPEN time in NY."""
    ws = week_start(now_ny)
    if now_ny < ws + pd.Timedelta(days=1):
        return None
    mon = h1[(h1.index >= ws) & (h1.index < ws + pd.Timedelta(days=1))]
    if len(mon) < 20:
        return None
    hi, lo, op = float(mon["h"].max()), float(mon["l"].min()), float(mon["o"].iloc[0])
    return hi, lo, op, (hi + lo) / 2


def signal(after, rng, trend):
    """Pure: the entry the LAST closed 1h bar triggers, or None.
    after: 1h bars after Monday (oldest first). rng: (high, low, open, mid).
    Returns (trigger, side, stop, target)."""
    if len(after) < 2 or trend == 0:
        return None
    hi, lo, op, mid = rng
    c, o, h, l = after["c"].values, after["o"].values, after["h"].values, after["l"].values
    # Entry 1: range reclaim -- previous close(s) beyond the edge, last close back inside
    if trend > 0 and c[-2] < lo <= c[-1] < hi:
        k = len(c) - 2
        while k > 0 and c[k - 1] < lo:
            k -= 1
        return "reclaim", 1, float(l[k:].min()), hi
    if trend < 0 and c[-2] > hi >= c[-1] > lo:
        k = len(c) - 2
        while k > 0 and c[k - 1] > hi:
            k -= 1
        return "reclaim", -1, float(h[k:].max()), lo
    # Entry 2: Monday open sweep -- wick or close through the open, then a close back
    # across it in the trend's colour; the open must sit in the half the trade comes from
    if trend > 0 and op < mid and c[-1] > op and c[-1] > o[-1] and (l[-1] < op or c[-2] < op):
        k = len(c) - 1
        while k > 0 and (l[k - 1] < op or c[k - 1] < op):
            k -= 1
        if k > 0:                                       # price came from above the open: a sweep, not a base
            return "open_sweep", 1, float(l[k:].min()), hi
    if trend < 0 and op > mid and c[-1] < op and c[-1] < o[-1] and (h[-1] > op or c[-2] > op):
        k = len(c) - 1
        while k > 0 and (h[k - 1] > op or c[k - 1] > op):
            k -= 1
        if k > 0:
            return "open_sweep", -1, float(h[k:].max()), lo
    return None


def qualifies(side, px, stop, target, cfg):
    """Pure: the guide's 2R minimum, plus a sane stop distance."""
    risk = side * (px - stop)
    if risk <= 0 or risk / px < cfg["min_stop_pct"]:
        return False
    return side * (target - px) >= cfg["min_rr"] * risk


def _ny(ts):
    ts = pd.Timestamp(ts)
    return (ts.tz_localize("UTC") if ts.tzinfo is None else ts).tz_convert(NY)


def on_cycle(ctx):
    cfg, book = ctx.cfg, ctx.book
    now_ny = _ny(ctx.now)
    if now_ny.weekday() in (4, 5):                     # no trades Friday / Saturday
        return
    ws = week_start(now_ny)
    wkey = str(ws.date())
    att = ctx.state.setdefault("attempts", {})
    for k in [k for k in att if not k.startswith(wkey)]:
        del att[k]
    prices = ctx.hl.mids()
    coins = list(dict.fromkeys(cfg["always"] + list(ctx.hl.liquid_perps(cfg["min_day_vlm"], cfg["top_n"]))))
    hours_left = (ws + pd.Timedelta(days=7) - now_ny).total_seconds() / 3600
    for coin in coins:
        key = f"{wkey}|{coin}"
        if att.get(key, 0) >= cfg["max_attempts"]:
            continue
        main_ok = len(book.positions) < cfg["max_open"] and not book.holds(coin)
        if not main_ok and (ctx.shadow is None or ctx.shadow.holds(coin)):
            continue
        h1 = ctx.candles(coin, "1h", 24 * 9)
        if len(h1) < 48:
            continue
        h1 = h1.copy()
        h1.index = h1.index.tz_localize("UTC").tz_convert(NY)
        rng = monday_range(h1, now_ny)
        if rng is None:
            continue
        d1 = ctx.candles(coin, "1d", 120)
        trend = supertrend_dir(d1, cfg["st_period"], cfg["st_mult"])
        sig = signal(h1[h1.index >= ws + pd.Timedelta(days=1)], rng, trend)
        if sig is None:
            continue
        trig, side, stop, target = sig
        px = prices.get(coin)
        if not px or not qualifies(side, px, stop, target, cfg):
            ctx.log.info("SKIP %s %s %s: under %.1fR or bad stop (px=%s stop=%.6g target=%.6g)", coin, trig,
                         "LONG" if side > 0 else "SHORT", cfg["min_rr"], px, stop, target)
            continue
        hi, lo, op, mid = rng
        m, s = ctx.emit(coin, side, px, stop, cfg["risk_pct"], target=target, time_stop_h=hours_left,
                        tag=TAG, main=main_ok,
                        meta={"trigger": trig, "mon_high": hi, "mon_low": lo, "mon_open": op, "mid": mid,
                              "trend": trend, "rr": round(side * (target - px) / (side * (px - stop)), 2),
                              "attempt": att.get(key, 0) + 1})
        if m or s:
            att[key] = att.get(key, 0) + 1
        ctx.log.info("SIGNAL %s %s %s px=%.6g stop=%.6g target=%.6g (Mon H %.6g L %.6g O %.6g) main=%s shadow=%s",
                     "LONG" if side > 0 else "SHORT", coin, trig, px, stop, target, hi, lo, op, bool(m), bool(s))


def manage(ctx):
    """Entry 1 only: stop to break-even once the Monday midpoint has traded."""
    for bk in ctx.books():
        for p in bk.open_positions(tag=TAG):
            if p.meta.get("trigger") == "reclaim" and p.best_px is not None and \
                    p.side * (p.best_px - p.meta["mid"]) >= 0:
                bk.set_stop(p, p.entry_px)
