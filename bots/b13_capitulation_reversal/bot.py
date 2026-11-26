"""b13 -- Liquidity-provision reversal after forced-flow candles (short-term
reversal: Lehmann 1990, Nagel 2012 "Evaporating Liquidity"; in crypto, the
liquidation cascade).

When a leveraged market dumps, liquidations force selling regardless of
value; whoever supplies liquidity into that forced flow is paid by the
rebound. The same holds in reverse for short-squeeze blow-off candles.

  Event   the last closed 1h bar's return is >= 3 standard deviations from
          the coin's own prior 30 days of hourly returns, AND its volume is
          >= 2.5 sd above its prior 30 days (a forced-flow print, not drift).
  Trade   fade it: a crash -> LONG, a blow-off -> SHORT.
  Exits   stop beyond the event bar's extreme by 0.5 ATR(14); target = a 50%
          retrace of the event bar's range; 12h time stop.
  Size    1% x optimal-control multiplier, max 4 open, top 40 liquid perps.

Different from b5 (z-fade vs the market over 24h) and b8 (daily extremes):
this reacts to a single violent hour with abnormal volume.
"""
import numpy as np

CONFIG = {"start_equity": 10_000, "cycle": "1h", "cycle_offset_s": 75,
          "top_n": 40, "min_day_vlm": 3_000_000, "hist_h": 720, "ret_z": 3.0, "vol_z": 2.5,
          "atr_buffer": 0.5, "retrace": 0.5, "hold_h": 12, "risk_pct": 0.01, "max_open": 4}


def event(df, cfg):
    """Pure: (side, ret_z, vol_z) for the last closed bar, or None."""
    if len(df) < cfg["hist_h"] + 2:
        return None
    r = np.log(df["c"]).diff()
    lv = np.log(df["v"].clip(lower=1e-9))
    rh, vh = r.iloc[-cfg["hist_h"] - 1:-1], lv.iloc[-cfg["hist_h"] - 1:-1]
    if not (rh.std() > 0 and vh.std() > 0):
        return None
    rz = float((r.iloc[-1] - rh.mean()) / rh.std())
    vz = float((lv.iloc[-1] - vh.mean()) / vh.std())
    if vz < cfg["vol_z"] or abs(rz) < cfg["ret_z"]:
        return None
    return (1 if rz < 0 else -1), rz, vz


def on_cycle(ctx):
    cfg, book = ctx.cfg, ctx.book
    prices = ctx.hl.mids()
    for coin in ctx.hl.liquid_perps(cfg["min_day_vlm"], cfg["top_n"]):
        main_ok = len(book.positions) < cfg["max_open"] and not book.holds(coin)
        if not main_ok and (ctx.shadow is None or ctx.shadow.holds(coin)):
            continue
        df = ctx.hl.candles(coin, "1h", cfg["hist_h"] + 20)
        ev = event(df, cfg)
        if ev is None:
            continue
        side, rz, vz = ev
        bar = df.iloc[-1]
        a = float(ctx.ind.atr(df).iloc[-1])
        px = prices.get(coin)
        if not (px and a > 0):
            continue
        stop = (bar["l"] - cfg["atr_buffer"] * a) if side > 0 else (bar["h"] + cfg["atr_buffer"] * a)
        target = bar["c"] + side * cfg["retrace"] * (bar["h"] - bar["l"])
        if (px - stop) * side <= 0 or (target - px) * side <= 0:
            continue                    # price already beyond the stop or the target
        m, s = ctx.emit(coin, side, px, stop, cfg["risk_pct"], target=target, time_stop_h=cfg["hold_h"],
                        tag="capitulation", main=main_ok, meta={"ret_z": round(rz, 2), "vol_z": round(vz, 2)})
        ctx.log.info("SIGNAL %s %s ret_z=%.1f vol_z=%.1f px=%.6g stop=%.6g tgt=%.6g main=%s shadow=%s",
                     "LONG" if side > 0 else "SHORT", coin, rz, vz, px, stop, target, bool(m), bool(s))
