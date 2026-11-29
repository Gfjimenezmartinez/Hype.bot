"""b122 -- SUPPORT / RESISTANCE BOUNCE on daily bars (the main bot's key_levels / daily_structure /
entry_level_study idea as a trade; rules fixed 2026-11-29 before any replay).

  Levels   swing lows (support) and swing highs (resistance): the day's low/high is the extreme of the
           11 days centred on it (5 each side), formed 10-180 days ago, and never closed through since
           it formed (the same level definition as b20).
  Bounce   LONG when today's low came within 0.5% of the nearest support below the prior close (or
           traded through it) but today CLOSED above it -- tested and held; SHORT when today's high
           tested the nearest resistance above and the close stayed below it.
  Trade    at the next price; stop 2% beyond the level; target 2R; 10-day time stop; 1% risk x control;
           one position per coin; 40 most liquid perps; max 6 open.
b20 trades the BREAK of support (bear regimes only); this bot trades the HOLD -- the chart trader's
"buy support, sell resistance". Replay (research/ports/batch2_replay.py b122, Binance daily 2022+,
40 coins, 2,130 trades): -0.179R per trade (t -4.5), 31% wins, both halves and both sides negative --
tested levels usually BREAK. Kept to measure it live; the strongest anti-bot candidate in the lab.
"""
import numpy as np

TAG = "sr_bounce"
CONFIG = {"start_equity": 10_000, "cycle": "1d", "cycle_offset_s": 960, "top_n": 40, "min_day_vlm": 3_000_000,
          "history_d": 220, "pivot_w": 5, "min_age_d": 10, "max_age_d": 180, "touch": 0.005, "stop_beyond": 0.02,
          "tp_r": 2.0, "hold_d": 10, "risk_pct": 0.01, "max_open": 6}


def levels(lows_or_highs, closes, cfg, side):
    """Untouched swing lows (side=+1) or highs (side=-1) that predate the last bar."""
    x, c = np.asarray(lows_or_highs, float), np.asarray(closes, float)
    w, n = cfg["pivot_w"], len(x) - 1                    # bar n is the test day
    out = []
    for i in range(w, n - w):
        win = x[i - w:i + w + 1]
        if (side > 0 and x[i] != win.min()) or (side < 0 and x[i] != win.max()):
            continue
        if not (cfg["min_age_d"] <= n - i <= cfg["max_age_d"]):
            continue
        after = c[i + 1:n]
        if (side > 0 and (after < x[i]).any()) or (side < 0 and (after > x[i]).any()):
            continue
        out.append(float(x[i]))
    return out


def bounce(h, l, c, cfg):
    """(side, level) if the last bar tested the nearest level and held it, else None."""
    h, l, c = (np.asarray(a, float) for a in (h, l, c))
    if len(c) < 60:
        return None
    prev_c = c[-2]
    sup = [v for v in levels(l, c, cfg, 1) if v < prev_c]
    res = [v for v in levels(h, c, cfg, -1) if v > prev_c]
    if sup:
        s = max(sup)
        if l[-1] <= s * (1 + cfg["touch"]) and c[-1] > s:
            return 1, s
    if res:
        r = min(res)
        if h[-1] >= r * (1 - cfg["touch"]) and c[-1] < r:
            return -1, r
    return None


def on_cycle(ctx):
    cfg, book = ctx.cfg, ctx.book
    prices = ctx.hl.mids()
    for coin in ctx.hl.liquid_perps(cfg["min_day_vlm"], cfg["top_n"]):
        main_ok = len(book.positions) < cfg["max_open"] and not book.holds(coin)
        if not main_ok and (ctx.shadow is None or ctx.shadow.holds(coin)):
            continue
        d = ctx.candles(coin, "1d", cfg["history_d"])
        b = bounce(d["h"].values, d["l"].values, d["c"].values, cfg) if len(d) else None
        px = prices.get(coin)
        if b is None or not px:
            continue
        side, lvl = b
        stop = lvl * (1 - side * cfg["stop_beyond"])
        if (px - stop) * side <= 0:
            continue
        risk = abs(px - stop)
        ctx.emit(coin, side, px, stop, cfg["risk_pct"], target=px + side * cfg["tp_r"] * risk,
                 time_stop_h=24 * cfg["hold_d"], tag=TAG, main=main_ok, meta={"level": lvl})
        ctx.log.info("SIGNAL %s %s bounce off %.6g", "LONG" if side > 0 else "SHORT", coin, lvl)
