"""b5 -- Cross-sectional z-score fade, hourly (parent's cross_section_study E).

  Residual  each coin's 24h log return minus the universe median 24h return
            (strips out the market move -- "this coin moved vs everything").
  z         residual / its own trailing 30-day (720h) std, lagged one bar.
  Entry     a FRESH cross of |z| >= 2.5 on the last closed hour -> fade it
            (z > 0 -> SHORT, z < 0 -> LONG).
  Exit      24h time stop (the study's hold). Disaster stop 3 x ATR(14, 1h),
            which also defines 1R for scoring.
  Size      1% equity risk x optimal-control multiplier, max 6 open, one per coin, top 40 liquid perps.

Different from the parent's meanrevert: that faded a coin's move against its
OWN history; this fades a move RELATIVE TO THE MARKET, so a broad rally or
dump doesn't trigger it.
"""
import numpy as np
import pandas as pd

CONFIG = {"start_equity": 10_000, "cycle": "1h", "cycle_offset_s": 90,
          "top_n": 40, "min_day_vlm": 3_000_000, "ret_h": 24, "sd_h": 720, "z_entry": 2.5,
          "hold_h": 24, "atr_n": 14, "atr_mult": 3.0, "risk_pct": 0.01, "max_open": 6, "min_coins": 15}


def zscores(closes, ret_h=24, sd_h=720):
    """closes: DataFrame (time x coin) of aligned 1h closes -> z DataFrame."""
    r = np.log(closes).diff(ret_h)
    resid = r.sub(r.median(axis=1), axis=0)
    sd = resid.rolling(sd_h, min_periods=sd_h // 2).std().shift(1)
    return resid / sd


def fresh_crosses(z, z_entry):
    """{coin: z_now} where |z| crossed z_entry on the last row."""
    if len(z) < 2:
        return {}
    now, prev = z.iloc[-1], z.iloc[-2]
    hit = (now.abs() >= z_entry) & (prev.abs() < z_entry)
    return {c: float(now[c]) for c in z.columns[hit.fillna(False).values]}


def on_cycle(ctx):
    cfg, book = ctx.cfg, ctx.book
    bars = cfg["sd_h"] + cfg["ret_h"] + 10
    frames = {}
    for coin in ctx.hl.liquid_perps(cfg["min_day_vlm"], cfg["top_n"]):
        df = ctx.hl.candles(coin, "1h", bars)
        if len(df) >= bars - 5:
            frames[coin] = df
    if len(frames) < cfg["min_coins"]:
        ctx.log.warning("only %d coins with full history", len(frames))
        return
    closes = pd.DataFrame({c: d["c"] for c, d in frames.items()}).sort_index().ffill(limit=2)
    z = zscores(closes, cfg["ret_h"], cfg["sd_h"])
    prices = ctx.hl.mids()
    for coin, zv in sorted(fresh_crosses(z, cfg["z_entry"]).items(), key=lambda kv: -abs(kv[1])):
        main_ok = len(book.positions) < cfg["max_open"] and not book.holds(coin)
        if not main_ok and (ctx.shadow is None or ctx.shadow.holds(coin)):
            continue
        side = -1 if zv > 0 else 1
        px = prices.get(coin)
        a = float(ctx.ind.atr(frames[coin], cfg["atr_n"]).iloc[-1])
        if not (px and a > 0):
            continue
        stop = px - side * cfg["atr_mult"] * a
        m, s = ctx.emit(coin, side, px, stop, cfg["risk_pct"], time_stop_h=cfg["hold_h"], tag="zfade",
                        meta={"z": round(zv, 3)}, main=main_ok)
        ctx.log.info("SIGNAL %s %s z=%.2f px=%.6g stop=%.6g main=%s shadow=%s", "LONG" if side > 0 else "SHORT",
                     coin, zv, px, stop, bool(m), bool(s))
