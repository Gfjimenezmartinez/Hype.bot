"""b19 -- Post-drop up-spike continuation, LONG only (hourly).

From the parent's entry_guards.py study (2026-11-21; 20 traded perps, ~200
days of 1h bars): after a >= 3% drop over 24h, a 1h up-move above the coin's
own trailing-30d 99th percentile kept going: +0.55% over 4h, +0.84% over 8h
(n=288, up 62%, day-clustered t=2.4 at 8h, positive in both halves), fading
by 24h. No edge without the prior drop. The parent only uses it to BLOCK
shorts; this bot trades it.

  Event   last closed 1h bar: log return > the coin's q99 of the prior 720
          hourly returns, AND the 24h log return before that bar < -3%.
  Trade   LONG at the next price. 8h time stop (the measured horizon).
          Disaster stop 2.5 x ATR(14, 1h) below entry = 1R.
  Size    1% equity risk x optimal control, max 4 open, 40 most liquid perps.
Opposite of b13 (fades a violent bar): here the up-bar after a drop is the
start of a squeeze, and we ride it.
"""
import numpy as np

CONFIG = {"start_equity": 10_000, "cycle": "1h", "cycle_offset_s": 135,
          "top_n": 40, "min_day_vlm": 3_000_000, "lookback_h": 720, "quantile": 0.99, "prior_drop": -0.03,
          "hold_h": 8, "atr_n": 14, "atr_mult": 2.5, "risk_pct": 0.01, "max_open": 4}


def event(close, cfg):
    """Pure: (ret, threshold, prior24) if the LAST closed bar is a qualifying spike, else None."""
    c = np.asarray(close, float)
    if len(c) < 326:
        return None
    r = np.diff(np.log(c))
    thr = float(np.quantile(r[-cfg["lookback_h"] - 1:-1], cfg["quantile"]))
    prior24 = float(np.log(c[-2] / c[-26]))
    if r[-1] > thr and prior24 < cfg["prior_drop"]:
        return float(r[-1]), thr, prior24
    return None


def on_cycle(ctx):
    cfg, book = ctx.cfg, ctx.book
    prices = ctx.hl.mids()
    for coin in ctx.hl.liquid_perps(cfg["min_day_vlm"], cfg["top_n"]):
        main_ok = len(book.positions) < cfg["max_open"] and not book.holds(coin)
        if not main_ok and (ctx.shadow is None or ctx.shadow.holds(coin)):
            continue
        df = ctx.candles(coin, "1h", cfg["lookback_h"] + 30)
        if len(df) < 330:
            continue
        ev = event(df["c"].values, cfg)
        if ev is None:
            continue
        ret, thr, p24 = ev
        px = prices.get(coin)
        a = float(ctx.ind.atr(df, cfg["atr_n"]).iloc[-1])
        if not (px and a > 0):
            continue
        stop = px - cfg["atr_mult"] * a
        m, s = ctx.emit(coin, 1, px, stop, cfg["risk_pct"], time_stop_h=cfg["hold_h"], tag="spike_cont",
                        meta={"spike_ret": round(ret, 4), "q99": round(thr, 4), "prior24": round(p24, 4)},
                        main=main_ok)
        ctx.log.info("SIGNAL LONG %s spike %+.2f%% (q99 %+.2f%%) after 24h %+.1f%% px=%.6g stop=%.6g main=%s shadow=%s",
                     coin, 100 * ret, 100 * thr, 100 * p24, px, stop, bool(m), bool(s))
