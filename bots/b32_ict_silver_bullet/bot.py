"""b32 -- ICT Silver Bullet (Inner Circle Trader, @I_Am_The_ICT on X), on BTC / ETH / SOL.

ICT's time-based model, as published in his mentorship material and widely
documented: only trade inside three one-hour New York windows -- 03:00-04:00,
10:00-11:00 and 14:00-15:00. Inside a window, wait for a sweep of nearby
liquidity, a displacement the other way that leaves a fair value gap (FVG),
then enter on the return into the FVG, targeting the opposite liquidity.

  Liquidity  the high and low of the 2 hours before the window opens.
  Sweep      a 5m bar inside the window trades beyond that high (or low).
  FVG        after the sweep, three 5m bars where bar 1's low > bar 3's high
             (bearish, after a high sweep) or bar 1's high < bar 3's low
             (bullish, after a low sweep).
  Entry      a later bar inside the window trades back into the FVG without
             closing through it -> enter at market.
  Stop       beyond the sweep's extreme. Target the opposite side of the
             pre-window range (the draw on liquidity) or 2R, whichever is
             further -- ICT's minimum 1:2. (Replay of Nov 25-27: requiring the
             range edge itself to be 2R away skipped all 8 setups.)
  Time       4h; one trade per coin per window. 1% risk x control.
This is a strict reading of a discretionary model (ICT adds bias, "draw on
liquidity" and higher-timeframe context by eye). One indicator backtest found
the window hours aren't special in themselves -- this bot measures that in
24/7 crypto.
"""
import pandas as pd

TAG = "silver_bullet"
NY = "America/New_York"
CONFIG = {"start_equity": 10_000, "cycle": "5m", "cycle_offset_s": 20, "coins": ["BTC", "ETH", "SOL"],
          "windows": [3, 10, 14], "ref_h": 2, "min_rr": 2.0, "hold_h": 4, "min_stop_pct": 0.0015,
          "risk_pct": 0.01, "max_open": 3}


def _ny(ts):
    ts = pd.Timestamp(ts)
    return (ts.tz_localize("UTC") if ts.tzinfo is None else ts).tz_convert(NY)


def active_window(now_ny, windows):
    """Start (NY timestamp) of the window containing now, else None. now = time the last bar CLOSED."""
    t = now_ny.floor("5min") - pd.Timedelta(seconds=1)   # inside the last CLOSED 5m bar
    for hh in windows:
        start = t.normalize() + pd.Timedelta(hours=hh)
        if start <= t < start + pd.Timedelta(hours=1):
            return start
    return None


def setup(win, ref_hi, ref_lo):
    """Pure: (side, stop, target, fvg_lo, fvg_hi) if the LAST bar of `win` (closed 5m bars inside the
    window so far, oldest first) is an entry, else None."""
    h, l, c = win["h"].values, win["l"].values, win["c"].values
    n = len(c)
    if n < 4:
        return None
    for side in (1, -1):
        swept = [i for i in range(n - 1) if (l[i] < ref_lo if side > 0 else h[i] > ref_hi)]
        if not swept:
            continue
        s = swept[0]
        for k in range(s + 2, n - 1):              # FVG completes on bar k, before the entry bar
            if side > 0 and l[k] > h[k - 2]:
                lo, hi = h[k - 2], l[k]
                touch = l[-1] <= hi and c[-1] > lo
                if touch and all(l[j] > hi for j in range(k + 1, n - 1)):    # first return into the gap
                    return 1, float(l[s:].min()), ref_hi, lo, hi
            if side < 0 and h[k] < l[k - 2]:
                lo, hi = h[k], l[k - 2]
                touch = h[-1] >= lo and c[-1] < hi
                if touch and all(h[j] < lo for j in range(k + 1, n - 1)):
                    return -1, float(h[s:].max()), ref_lo, lo, hi
    return None


def qualifies(side, px, stop, cfg):
    risk = side * (px - stop)
    return risk > 0 and risk / px >= cfg["min_stop_pct"]


def final_target(side, px, stop, liq, cfg):
    """Pure: the opposite liquidity, or min_rr x risk if that is further."""
    rr_tgt = px + side * cfg["min_rr"] * abs(px - stop)
    return max(liq, rr_tgt) if side > 0 else min(liq, rr_tgt)


def on_cycle(ctx):
    cfg, book = ctx.cfg, ctx.book
    now_ny = _ny(ctx.now)
    ws = active_window(now_ny, cfg["windows"])
    if ws is None:
        return
    done = ctx.state.setdefault("done", {})
    for k in [k for k in done if not k.startswith(str(ws.date()))]:
        del done[k]
    prices = ctx.hl.mids()
    for coin in cfg["coins"]:
        key = f"{ws}|{coin}"
        if key in done:
            continue
        main_ok = len(book.positions) < cfg["max_open"] and not book.holds(coin)
        if not main_ok and (ctx.shadow is None or ctx.shadow.holds(coin)):
            continue
        df = ctx.candles(coin, "5m", 12 * (cfg["ref_h"] + 2)).copy()
        if df.empty:
            continue
        df.index = df.index.tz_localize("UTC").tz_convert(NY)
        ref = df[(df.index >= ws - pd.Timedelta(hours=cfg["ref_h"])) & (df.index < ws)]
        win = df[(df.index >= ws) & (df.index < min(now_ny.floor("5min"), ws + pd.Timedelta(hours=1)))]
        if len(ref) < 12 * cfg["ref_h"] - 2:
            continue
        st = setup(win, float(ref["h"].max()), float(ref["l"].min()))
        px = prices.get(coin)
        if st is None or not px:
            continue
        side, stop, target, flo, fhi = st
        done[key] = True                               # one attempt per window, taken or skipped
        if not qualifies(side, px, stop, cfg):
            ctx.log.info("SKIP %s silver bullet: stop on the wrong side or too tight (px=%.6g stop=%.6g)", coin, px, stop)
            continue
        target = final_target(side, px, stop, target, cfg)
        m, s = ctx.emit(coin, side, px, stop, cfg["risk_pct"], target=target, time_stop_h=cfg["hold_h"], tag=TAG,
                        main=main_ok, meta={"window": ws.strftime("%H:%M"), "fvg": [flo, fhi]})
        ctx.log.info("SIGNAL %s %s silver bullet %s px=%.6g stop=%.6g target=%.6g main=%s shadow=%s",
                     "LONG" if side > 0 else "SHORT", coin, ws.strftime("%H:%M"), px, stop, target, bool(m), bool(s))
