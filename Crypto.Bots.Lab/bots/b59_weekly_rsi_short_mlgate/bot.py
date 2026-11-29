"""b59 -- b21's weekly-RSI short rules, unchanged, with a FROZEN "big-winner" ML gate.

b21 earns from a few large winners, so a win/loss ML filter hurt it (it skipped the winners).
Design D models P(trade reaches >= +1R) instead and skips only the bottom 25% of scores.
Walk-forward on b21's replayed signals (Binance 2022-2026, venue features dropped):
+0.195 -> +0.237R per trade, 70% taken, both halves positive; total R kept 85%.
  Both books open only gated signals, flat-sized (controller off). Clean test: b59 SHADOW vs
  b21 SHADOW. Model: model.pkl (research/replay/train_frozen_ml.py), never refit live.
"""
import os

from core import mlgate

ART = mlgate.load(os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd

CONFIG = {"start_equity": 10_000, "cycle": "1d", "cycle_offset_s": 630, "control": False,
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
        meta = {"rsi": round(float(rsi.iloc[-1]), 2), "rsi_prev": round(float(rsi.iloc[-2]), 2)}
        p = mlgate.proba(ART, mlgate.features_for(ctx, coin, -1, px, stop, target, meta))
        take = p >= ART["thr"]
        ctx.log.info("GATE SHORT %s: P(R>=1) %.3f vs %.3f -> %s", coin, p, ART["thr"], "TAKE" if take else "SKIP (both books)")
        m, s = ctx.emit(coin, -1, px, stop, cfg["risk_pct"], target=target, time_stop_h=24 * cfg["hold_d"],
                        tag="weekly_rsi_down", meta=dict(meta, gate_p=round(p, 4), gate_take=take),
                        main=main_ok and take, shadow=None if take else False)
        ctx.log.info("SIGNAL SHORT %s weekly RSI %.1f -> %.1f px=%.6g stop=%.6g target=%.6g main=%s shadow=%s",
                     coin, rsi.iloc[-2], rsi.iloc[-1], px, stop, target, bool(m), bool(s))
