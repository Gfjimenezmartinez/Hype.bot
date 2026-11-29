"""b50 -- b31's TD Sequential rules, unchanged, with a FROZEN ML gate on the main book.

Walk-forward test on b31's replayed signals (Binance 2022-2026, research/replay/ml_variants.py,
venue-dependent features dropped): taking only signals the model rates P(win) >= the training
win rate kept 48% of them and lifted R/trade from +0.007 to +0.106 (both halves positive).
  Both books open ONLY gated signals, flat-sized (controller off). The clean test is b50's
          SHADOW vs b31's SHADOW: same signals, both flat, uncapped, no circuit breaker
          (main books add position caps and a breaker, which would confound the comparison).
  Model   bots/b50_td_sequential_mlgate/model.pkl (research/replay/train_frozen_ml.py), never
          refit live; features via core/mlgate.features_for (same steps as the replay).
"""
import os

from core import mlgate

ART = mlgate.load(os.path.dirname(os.path.abspath(__file__)))

import numpy as np

TAG = "td_seq"
CONFIG = {"start_equity": 10_000, "cycle": "1d", "cycle_offset_s": 570, "control": False,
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
        p = mlgate.proba(ART, mlgate.features_for(ctx, coin, side, px, stop, target, {"count": kind}))
        take = p >= ART["thr"]
        m, s = ctx.emit(coin, side, px, stop, cfg["risk_pct"], target=target, time_stop_h=24 * hold, tag=TAG,
                        main=main_ok and take, shadow=None if take else False,
                        meta={"count": kind, "gate_p": round(p, 4), "gate_take": take})
        ctx.log.info("GATE %s %s TD %s: P(win) %.3f vs %.3f -> %s", "LONG" if side > 0 else "SHORT", coin, kind,
                     p, ART["thr"], "TAKE" if take else "SKIP (both books)")
        ctx.log.info("SIGNAL %s %s TD %s px=%.6g stop=%.6g target=%.6g main=%s shadow=%s",
                     "LONG" if side > 0 else "SHORT", coin, kind, px, stop, target, bool(m), bool(s))
