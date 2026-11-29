"""b60 -- b2's pullback-in-trend rules, unchanged, with a FROZEN "skip the worst 25%" ML gate.

Design E: logistic on win/loss, but skip only signals scoring in the bottom 25% of the training
scores (not half of them). Walk-forward on b2's replayed signals (Binance 2022-2026, venue
features dropped): total R kept 118%, 74% taken, both halves positive (+0.024, +0.054R).
  Both books open only gated signals, flat-sized (controller off). Clean test: b60 SHADOW vs
  b2 SHADOW. Model: model.pkl (research/replay/train_frozen_ml.py), never refit live.
"""
import os

from core import mlgate

ART = mlgate.load(os.path.dirname(os.path.abspath(__file__)))


CONFIG = {"start_equity": 10_000, "cycle": "4h", "cycle_offset_s": 150, "control": False,
          "top_n": 40, "min_day_vlm": 3_000_000, "ema_n": 50, "slope_bars": 5, "band_n": 20, "z_entry": 2.0,
          "atr_n": 14, "atr_mult": 2.0, "max_stop_pct": 0.10, "min_target_r": 0.5, "hold_h": 72,
          "risk_pct": 0.01, "max_open": 5}


def signal(df, cfg):
    """Pure: (side, target, z) or None, from closed 4h bars."""
    from core.indicators import ema
    need = max(cfg["ema_n"] + cfg["slope_bars"], cfg["band_n"]) + 5
    if len(df) < need:
        return None
    c = df["c"]
    e = ema(c, cfg["ema_n"])
    sma, sd = c.rolling(cfg["band_n"]).mean().iloc[-1], c.rolling(cfg["band_n"]).std().iloc[-1]
    if not sd > 0:
        return None
    z = (c.iloc[-1] - sma) / sd
    up = c.iloc[-1] > e.iloc[-1] and e.iloc[-1] > e.iloc[-1 - cfg["slope_bars"]]
    down = c.iloc[-1] < e.iloc[-1] and e.iloc[-1] < e.iloc[-1 - cfg["slope_bars"]]
    if up and z <= -cfg["z_entry"]:
        return 1, float(sma), float(z)
    if down and z >= cfg["z_entry"]:
        return -1, float(sma), float(z)
    return None


def on_cycle(ctx):
    cfg, book = ctx.cfg, ctx.book
    prices = ctx.hl.mids()
    for coin in ctx.hl.liquid_perps(cfg["min_day_vlm"], cfg["top_n"]):
        main_ok = len(book.positions) < cfg["max_open"] and not book.holds(coin)
        if not main_ok and (ctx.shadow is None or ctx.shadow.holds(coin)):
            continue
        df = ctx.candles(coin, "4h", 120)
        sig = signal(df, cfg)
        if sig is None:
            continue
        side, target, z = sig
        px = prices.get(coin)
        a = float(ctx.ind.atr(df, cfg["atr_n"]).iloc[-1])
        if not (px and a > 0):
            continue
        dist = min(cfg["atr_mult"] * a, cfg["max_stop_pct"] * px)
        stop = px - side * dist
        if (target - px) * side < cfg["min_target_r"] * dist:
            continue
        p = mlgate.proba(ART, mlgate.features_for(ctx, coin, side, px, stop, target, {"z": round(z, 3)}))
        take = p >= ART["thr"]
        ctx.log.info("GATE %s %s: P(win) %.3f vs %.3f -> %s", "LONG" if side > 0 else "SHORT", coin, p, ART["thr"],
                     "TAKE" if take else "SKIP (both books)")
        m, s = ctx.emit(coin, side, px, stop, cfg["risk_pct"], target=target, time_stop_h=cfg["hold_h"],
                        tag="pullback", meta={"z": round(z, 3), "gate_p": round(p, 4), "gate_take": take},
                        main=main_ok and take, shadow=None if take else False)
        ctx.log.info("SIGNAL %s %s z=%.2f px=%.6g stop=%.6g tgt=%.6g main=%s shadow=%s", "LONG" if side > 0 else "SHORT",
                     coin, z, px, stop, target, bool(m), bool(s))
