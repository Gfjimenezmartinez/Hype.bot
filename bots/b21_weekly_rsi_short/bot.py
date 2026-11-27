"""b21 -- Short when a coin's weekly RSI(14) crosses down through 50.

From the parent's weekly_rsi_study.py (2026-11-04, 44 perps, full listing
history): "trend_down" -- weekly RSI crossing below 50, shorted at Monday's
open -- beat same-coin, same-stop random entries by +0.15R, positive in both
halves, n=305, but its Bonferroni CI touched zero (one of 4 rules tested).
The parent only shadow-logs it; this bot trades it. Rules unchanged:

  Weekly  daily closes resampled to weeks ending Sunday (UTC), completed
          weeks only; Wilder RSI(14).
  Event   last completed week's RSI < 50 and the week before >= 50.
  Trade   SHORT at Monday's first cycle. Stop 2.5 x ATR(14, daily) above,
          skipped if that is under 2% or over 35% away. Target 2R. 28-day
          time stop. One position per coin.
  Size    1% equity risk x optimal control, max 6 open; perps >= $3M/day.
"""
import numpy as np
import pandas as pd

CONFIG = {"start_equity": 10_000, "cycle": "1d", "cycle_offset_s": 600,
          "min_day_vlm": 3_000_000, "top_n": None, "history_d": 600, "rsi_n": 14, "level": 50.0,
          "atr_n": 14, "atr_mult": 2.5, "risk_band": (0.02, 0.35), "target_r": 2.0, "hold_d": 28,
          "risk_pct": 0.01, "max_open": 6}


def weekly_rsi(daily_close, n=14):
    """Pure: Wilder RSI on completed Sunday-ending weeks. daily_close: Series
    on a daily DatetimeIndex of CLOSED days. Returns a Series indexed by week end."""
    c = daily_close.astype(float)
    wk, cnt = c.resample("W-SUN").last(), c.resample("W-SUN").count()
    wk = wk[cnt == 7]
    d = wk.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    return (100 - 100 / (1 + up / dn)).dropna()


def crossed_down(rsi, level=50.0):
    return len(rsi) >= 2 and rsi.iloc[-2] >= level > rsi.iloc[-1]


def on_cycle(ctx):
    cfg, book = ctx.cfg, ctx.book
    if ctx.now.weekday() != 0:                 # act once a week, on Monday (UTC)
        return
    prices = ctx.hl.mids()
    for coin in ctx.hl.liquid_perps(cfg["min_day_vlm"], cfg["top_n"]):
        main_ok = len(book.positions) < cfg["max_open"] and not book.holds(coin)
        if not main_ok and (ctx.shadow is None or ctx.shadow.holds(coin)):
            continue
        df = ctx.candles(coin, "1d", cfg["history_d"])
        if len(df) < 7 * (cfg["rsi_n"] + 3):
            continue
        rsi = weekly_rsi(df["c"], cfg["rsi_n"])
        if not crossed_down(rsi, cfg["level"]):
            continue
        px = prices.get(coin)
        a = float(ctx.ind.atr(df, cfg["atr_n"]).iloc[-1])
        if not (px and a > 0):
            continue
        stop = px + cfg["atr_mult"] * a
        lo, hi = cfg["risk_band"]
        if not lo <= stop / px - 1 <= hi:
            continue
        target = px - cfg["target_r"] * (stop - px)
        m, s = ctx.emit(coin, -1, px, stop, cfg["risk_pct"], target=target, time_stop_h=24 * cfg["hold_d"],
                        tag="weekly_rsi_down", meta={"rsi": round(float(rsi.iloc[-1]), 2),
                                                     "rsi_prev": round(float(rsi.iloc[-2]), 2)}, main=main_ok)
        ctx.log.info("SIGNAL SHORT %s weekly RSI %.1f -> %.1f px=%.6g stop=%.6g target=%.6g main=%s shadow=%s",
                     coin, rsi.iloc[-2], rsi.iloc[-1], px, stop, target, bool(m), bool(s))
