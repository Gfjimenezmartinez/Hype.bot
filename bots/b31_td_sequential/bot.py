"""b31 -- TD Sequential 9 / 13 exhaustion, as traded by Tone Vays (@ToneVays on X).

Vays trades Tom DeMark's Sequential on bitcoin and the majors: a completed
"9" (setup) or "13" (countdown) marks an exhausted move and he expects a
reaction against it. His own indicator is a lightly modified version whose
counts match the standard rules ~99% of the time; it isn't published, so this
bot uses DeMark's standard definitions on DAILY bars:

  Setup 9    nine consecutive closes below (buy) / above (sell) the close four
             bars earlier, after a price flip. "Perfected" when the low of bar
             8 or 9 <= the lows of bars 6 and 7 (buy; mirror for sell).
  Countdown  after a completed setup: bars whose close <= the low two bars
             earlier (buy) / >= the high two bars earlier (sell), not
             necessarily consecutive. 13 is valid when bar 13's low <= bar 8's
             close (buy; mirror for sell). An opposite completed setup cancels it.
  Trade      LONG on a perfected buy 9 or a buy 13; SHORT on a perfected sell 9
             or a sell 13. Stop beyond the extreme of the count (the setup's or
             countdown's lowest low / highest high). Target 2R.
  Time       a 9 is a short reaction (Vays: "1-4 bars"): 4 days. A 13 marks a
             larger exhaustion: 10 days.
  Universe   BTC, ETH, SOL, XRP and the liquid majors; 1% risk x control, max 5.
Stops wider than 25% or tighter than 1% are skipped.
"""
import numpy as np

TAG = "td_seq"
CONFIG = {"start_equity": 10_000, "cycle": "1d", "cycle_offset_s": 540,
          "always": ["BTC", "ETH", "SOL", "XRP"], "top_n": 12, "min_day_vlm": 20_000_000,
          "target_r": 2.0, "hold_9_d": 4, "hold_13_d": 10, "stop_band": (0.01, 0.25),
          "risk_pct": 0.01, "max_open": 5}


def td_events(o, h, l, c):
    """Pure: list of events per bar index: (i, kind, side, extreme) where kind is '9' (perfected
    setup) or '13' (qualified countdown), side +1 = buy (long), -1 = sell (short)."""
    h, l, c = (np.asarray(x, float) for x in (h, l, c))
    n, ev = len(c), []
    buy_run = sell_run = 0
    cd = None            # active countdown: {"side", "count", "bar8_close", "ext"}
    for i in range(4, n):
        buy_run = buy_run + 1 if c[i] < c[i - 4] else 0
        sell_run = sell_run + 1 if c[i] > c[i - 4] else 0
        for side, run in ((1, buy_run), (-1, sell_run)):
            if run == 9:
                s = slice(i - 8, i + 1)
                if side > 0:
                    perfect = min(l[i], l[i - 1]) <= min(l[i - 3], l[i - 2])
                    ext = float(l[s].min())
                else:
                    perfect = max(h[i], h[i - 1]) >= max(h[i - 3], h[i - 2])
                    ext = float(h[s].max())
                if perfect:
                    ev.append((i, "9", side, ext))
                cd = {"side": side, "count": 0, "bar8_close": None, "ext": ext}   # new setup restarts/cancels
        if cd is not None and i >= 2:
            sd = cd["side"]
            hit = c[i] <= l[i - 2] if sd > 0 else c[i] >= h[i - 2]
            if hit:
                cd["count"] += 1
                cd["ext"] = min(cd["ext"], float(l[i])) if sd > 0 else max(cd["ext"], float(h[i]))
                if cd["count"] == 8:
                    cd["bar8_close"] = float(c[i])
                if cd["count"] >= 13:
                    ok = l[i] <= cd["bar8_close"] if sd > 0 else h[i] >= cd["bar8_close"]
                    if ok:
                        ev.append((i, "13", sd, cd["ext"]))
                        cd = None
    return ev


def on_cycle(ctx):
    cfg, book = ctx.cfg, ctx.book
    prices = ctx.hl.mids()
    coins = list(dict.fromkeys(cfg["always"] + list(ctx.hl.liquid_perps(cfg["min_day_vlm"], cfg["top_n"]))))
    lo_b, hi_b = cfg["stop_band"]
    for coin in coins:
        main_ok = len(book.positions) < cfg["max_open"] and not book.holds(coin)
        if not main_ok and (ctx.shadow is None or ctx.shadow.holds(coin)):
            continue
        df = ctx.candles(coin, "1d", 300)
        if len(df) < 40:
            continue
        evs = [e for e in td_events(df["o"], df["h"], df["l"], df["c"]) if e[0] == len(df) - 1]
        if not evs:
            continue
        _, kind, side, ext = evs[-1]                    # a 13 on the same bar outranks a 9
        px = prices.get(coin)
        if not px:
            continue
        stop = ext * (1 - 0.002 * side)                 # just beyond the extreme
        risk = side * (px - stop) / px
        if not lo_b <= risk <= hi_b:
            ctx.log.info("SKIP %s TD %s: stop %.1f%% away", coin, kind, 100 * risk)
            continue
        target = px + side * cfg["target_r"] * abs(px - stop)
        hold = cfg["hold_13_d"] if kind == "13" else cfg["hold_9_d"]
        m, s = ctx.emit(coin, side, px, stop, cfg["risk_pct"], target=target, time_stop_h=24 * hold, tag=TAG,
                        main=main_ok, meta={"count": kind})
        ctx.log.info("SIGNAL %s %s TD %s px=%.6g stop=%.6g target=%.6g main=%s shadow=%s",
                     "LONG" if side > 0 else "SHORT", coin, kind, px, stop, target, bool(m), bool(s))
