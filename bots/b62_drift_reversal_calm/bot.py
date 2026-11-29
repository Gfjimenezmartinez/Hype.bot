"""b62 -- b17's drift-reversal rules, unchanged, but only CALM entries.

Cross-bot check on the Binance 2022-2026 replay (causal running-median split of the signal's
24h volatility, same feature as core/features.vol_24h): b17's calm signals +0.039R/trade
(t 1.8) vs volatile -0.061R (t -2.7); calm better in 4 of 5 years; calm-only total +35R vs
-17R for all. Skip an entry when 24h vol > 0.0634 (median of b17's replayed signals, fixed).
2026 is a high-vol year (signal median 0.098), so expect most signals skipped for now.
Compare against b17 (the control).
"""
import math

import numpy as np

from core import drift

CONFIG = {"start_equity": 10_000, "cycle": "1d", "cycle_offset_s": 2100,
          "top_n": 40, "min_day_vlm": 3_000_000, "window_d": 365, "min_history_d": 200, "horizon_d": 5,
          "min_abs_fc": 0.002, "atr_n": 14, "atr_mult": 2.5, "risk_pct": 0.01, "max_open": 6,
          "max_vol_24h": 0.0634}


def signal(close, cfg):
    """Pure: (side, info). side is the FADE of the drift forecast, 0 = no trade."""
    if len(close) < cfg["min_history_d"]:
        return 0, None
    res = drift.forecast(np.asarray(close, float)[-cfg["window_d"]:], cfg["horizon_d"])
    if res["beta"] <= 0 or abs(res["fc"]) < cfg["min_abs_fc"]:
        return 0, res
    return (-1 if res["fc"] > 0 else 1), res


def vol_24h(ctx, coin):
    """Exactly core/features.generic's vol_24h: std of the last 24 hourly log returns x sqrt(24)."""
    c = ctx.candles(coin, "1h", 200)["c"]
    lr = np.log(c).diff().dropna()
    return float(lr.iloc[-24:].std() * math.sqrt(24)) if len(lr) >= 24 else float("nan")


def on_cycle(ctx):
    cfg, book = ctx.cfg, ctx.book
    prices = ctx.hl.mids()
    cands = []
    for coin in ctx.hl.liquid_perps(cfg["min_day_vlm"], cfg["top_n"]):
        df = ctx.candles(coin, "1d", cfg["window_d"])
        try:
            side, res = signal(df["c"].values, cfg)
        except Exception as e:
            ctx.log.warning("drift %s: %s", coin, e)
            continue
        if side:
            cands.append((abs(res["fc"]), coin, side, res, df))
    for _, coin, side, res, df in sorted(cands, key=lambda t: -t[0]):
        main_ok = len(book.positions) < cfg["max_open"] and not book.holds(coin)
        if not main_ok and (ctx.shadow is None or ctx.shadow.holds(coin)):
            continue
        px = prices.get(coin)
        a = float(ctx.ind.atr(df, cfg["atr_n"]).iloc[-1])
        if not (px and a > 0):
            continue
        stop = px - side * cfg["atr_mult"] * a
        meta = {"fc_5d": round(res["fc"], 5), "beta": round(res["beta"], 3), "t": round(res["t_stat"], 2),
                "phi": res["phi"], "q": res["q"]}
        v24 = vol_24h(ctx, coin)
        if not v24 <= cfg["max_vol_24h"]:
            ctx.log.info("SKIP %s %s: 24h vol %.3f > %.3f (too volatile)", "LONG" if side > 0 else "SHORT",
                         coin, v24, cfg["max_vol_24h"])
            continue
        meta["vol_24h"] = round(v24, 5)
        m, s = ctx.emit(coin, side, px, stop, cfg["risk_pct"], time_stop_h=24 * cfg["horizon_d"],
                        tag="drift_fade", meta=meta, main=main_ok)
        ctx.log.info("SIGNAL %s %s fc=%+.4f beta=%.2f t=%.1f px=%.6g stop=%.6g main=%s shadow=%s",
                     "LONG" if side > 0 else "SHORT", coin, res["fc"], res["beta"], res["t_stat"], px, stop,
                     bool(m), bool(s))
