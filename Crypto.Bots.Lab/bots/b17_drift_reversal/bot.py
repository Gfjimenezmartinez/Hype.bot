"""b17 -- Fade a coin's statistically significant drift (daily).

From the parent's 2026-11-26 forecast study: the corrected drift filter
(core/drift.py, = the parent's adaptive_forecast_v2) only gives a non-zero
forecast when the coin's own drift forecast has passed a James-Stein shrink
test in-window (~11% of coin-days). On those days the forecast had IC -0.12
against the realised 5-day return, in both halves of the sample: a drift
strong enough to look "real" tends to reverse (quintiles: forecast +2% ->
realised -1.66%). Found after the fact, so this bot IS the out-of-sample test.

  Signal  daily 00:35 UTC, 40 most liquid perps, last 365 CLOSED daily bars:
          drift.forecast(close, 5). If beta > 0 and |fc| >= 0.2%, trade
          AGAINST it (fc > 0 -> SHORT, fc < 0 -> LONG).
  Exit    5-day time stop (the forecast horizon). Disaster stop 2.5 x
          ATR(14, 1d), which also defines 1R.
  Size    1% equity risk x optimal control, max 6 open, one per coin.
"""
import numpy as np

from core import drift

CONFIG = {"start_equity": 10_000, "cycle": "1d", "cycle_offset_s": 2100,
          "top_n": 40, "min_day_vlm": 3_000_000, "window_d": 365, "min_history_d": 200, "horizon_d": 5,
          "min_abs_fc": 0.002, "atr_n": 14, "atr_mult": 2.5, "risk_pct": 0.01, "max_open": 6}


def signal(close, cfg):
    """Pure: (side, info). side is the FADE of the drift forecast, 0 = no trade."""
    if len(close) < cfg["min_history_d"]:
        return 0, None
    res = drift.forecast(np.asarray(close, float)[-cfg["window_d"]:], cfg["horizon_d"])
    if res["beta"] <= 0 or abs(res["fc"]) < cfg["min_abs_fc"]:
        return 0, res
    return (-1 if res["fc"] > 0 else 1), res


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
        m, s = ctx.emit(coin, side, px, stop, cfg["risk_pct"], time_stop_h=24 * cfg["horizon_d"],
                        tag="drift_fade", meta=meta, main=main_ok)
        ctx.log.info("SIGNAL %s %s fc=%+.4f beta=%.2f t=%.1f px=%.6g stop=%.6g main=%s shadow=%s",
                     "LONG" if side > 0 else "SHORT", coin, res["fc"], res["beta"], res["t_stat"], px, stop,
                     bool(m), bool(s))
