"""b51 -- b19's spike-continuation rules, unchanged, with FROZEN ML SIZING on the main book.

Walk-forward test on b19's replayed signals (Binance 2022-2026, research/replay/ml_variants.py,
venue-dependent features dropped): sizing each trade by clip(predicted R / mean R, 0.5, 1.5)
instead of skipping any kept 178% of total R (both halves positive).
  Both books size every signal at 1% x the multiplier (controller off). The clean test is
          b51's SHADOW vs b19's SHADOW: same signals, sized vs flat, both uncapped, no breaker
          (b51's main book hit the 25% circuit breaker in Jun 2022 in the replay -- 1.5x sizes
          deepen drawdowns -- and a halted main book stops the comparison).
  Model   bots/b51_spike_continuation_mlsize/model.pkl (research/replay/train_frozen_ml.py),
          never refit live; features via core/mlgate.features_for (same steps as the replay).
"""
import os

from core import mlgate, risk

ART = mlgate.load(os.path.dirname(os.path.abspath(__file__)))

import numpy as np

CONFIG = {"start_equity": 10_000, "cycle": "1h", "cycle_offset_s": 165, "control": False,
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


def open_sized(ctx, bk, coin, px, stop, risk_pct, meta):
    """Entry in book bk at risk_pct (= 1% x ML size multiplier), with emit()'s checks for that
    book: the main book also gets the circuit breaker, gross cap and $10 minimum."""
    qty = ctx.size_for_risk(px, stop, risk_pct, risk.MAX_NOTIONAL_PCT, book=bk)
    if bk is ctx.book:
        if ctx.main_halted():
            return None
        room = risk.MAX_GROSS_PCT * bk.equity() - ctx.gross_exposure()
        qty = min(qty, max(0.0, room) / px)
        if qty * px < 10:
            return None
    return bk.open(coin, 1, qty, px, ctx.now, stop=stop, time_stop_h=ctx.cfg["hold_h"], tag="spike_cont", meta=dict(meta))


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
        meta = {"spike_ret": round(ret, 4), "q99": round(thr, 4), "prior24": round(p24, 4)}
        pr = mlgate.predicted_r(ART, mlgate.features_for(ctx, coin, 1, px, stop, None, meta))
        mult = float(np.clip(pr / ART["mean_R"], 0.5, 1.5))
        meta.update({"pred_R": round(pr, 4), "size_mult": round(mult, 3)})
        m = open_sized(ctx, ctx.book, coin, px, stop, cfg["risk_pct"] * mult, meta) if main_ok else None
        s = (open_sized(ctx, ctx.shadow, coin, px, stop, cfg["risk_pct"] * mult, meta)
             if ctx.shadow is not None and not ctx.shadow.holds(coin) else None)
        if m or s:
            ctx.record_signal(coin, 1, px, stop, None, "spike_cont", None, m, s)
        ctx.log.info("SIGNAL LONG %s spike %+.2f%% (q99 %+.2f%%) after 24h %+.1f%% px=%.6g stop=%.6g main=%s shadow=%s",
                     coin, 100 * ret, 100 * thr, 100 * p24, px, stop, bool(m), bool(s))
