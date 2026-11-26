"""b2 -- Mean reversion ONLY in the direction of the trend, 4h bars.

The parent's meanrevert book lost money overall (31 clean trades, -0.08R),
but its one consistent finding was the trend split: replaying 115 setups
(10/9-11/12) with the 4h EMA50, WITH-trend fades made +0.11R/trade and
AGAINST-trend fades -0.18R. The 11/14 param study also found a 3-day stale
exit beat 4/5/7 days. This bot keeps only that slice, with nothing else:

  Trend   close > EMA50 and EMA50 rising (vs 5 bars ago) -> only LONGs;
          mirror for SHORTs.
  Setup   z = (close - SMA20) / SD20 <= -2.0 (LONG) / >= +2.0 (SHORT),
          on the last closed 4h bar.
  Exits   target = SMA20 (the mean); stop = 2 x ATR(14), capped at 10%;
          time stop 72h. Skip if the target is under 0.5R away.
  Size    1% equity risk, max 5 open, liquid perps (top 40, >= $3M/day).
"""

CONFIG = {"start_equity": 10_000, "cycle": "4h", "cycle_offset_s": 120,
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
        df = ctx.hl.candles(coin, "4h", 120)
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
        m, s = ctx.emit(coin, side, px, stop, cfg["risk_pct"], target=target, time_stop_h=cfg["hold_h"],
                        tag="pullback", meta={"z": round(z, 3)}, main=main_ok)
        ctx.log.info("SIGNAL %s %s z=%.2f px=%.6g stop=%.6g tgt=%.6g main=%s shadow=%s", "LONG" if side > 0 else "SHORT",
                     coin, z, px, stop, target, bool(m), bool(s))
