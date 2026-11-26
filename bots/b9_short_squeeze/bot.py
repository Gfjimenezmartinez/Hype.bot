"""b9 -- SHORT SQUEEZE: the parent's 68_short_squeeze rules, unchanged.

  Crowded   24h mean hourly funding < 0 AND in the top 15% most-negative
            across the universe right now (shorts are paying to stay short).
  Box       the last 24 closed 1h bars. Arm a resting BUY-STOP at the box
            high, valid 6h (a stop entry, so a breakout can't be missed).
  Exits     SL = box midpoint, TP = 2R, 48h time stop after the fill.
  Size      1% x optimal-control multiplier (parent alt book used 0.5%),
            >= $3M/day volume, max 4 open in the main book.

Read before trusting: the parent's short_squeeze_study found NO edge
(-0.019R, CI -0.20..+0.18, n=381) and live entries were switched off 11/12.
It runs here so live data can confirm or overturn that.
"""
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

CONFIG = {"start_equity": 10_000, "cycle": "1h", "cycle_offset_s": 120,
          "universe": ['AAVE', 'ADA', 'APT', 'ATOM', 'AVAX', 'BNB', 'BTC', 'CRV', 'DOGE', 'DOT', 'ETH', 'FIL',
                       'INJ', 'JUP', 'LINK', 'NEAR', 'ONDO', 'SOL', 'SUI', 'TRX', 'UNI', 'WLD', 'XPL', 'XRP',
                       'HYPE', 'ZEC', 'FARTCOIN', 'PUMP', 'ENA', 'TAO', 'kPEPE', 'GRASS', 'PENGU', 'BCH'],
          "crowded_pctile": 0.85, "box_bars": 24, "tp_r": 2.0, "entry_valid_h": 6, "hold_h": 48,
          "min_day_vlm": 3_000_000, "risk_pct": 0.01, "max_open": 4}


def crowding(f24):
    """{coin: 24h mean funding} -> {coin: pctile}, 1.0 = most negative (parent's rank)."""
    s = pd.Series(f24, dtype=float).dropna()
    return (-s).rank(pct=True).to_dict() if len(s) else {}


def arm(df, f24, pctile, day_vlm, cfg):
    """Pure: the buy-stop to arm, or None."""
    if f24 is None or not f24 < 0 or pctile < cfg["crowded_pctile"] or day_vlm < cfg["min_day_vlm"]:
        return None
    if len(df) < cfg["box_bars"]:
        return None
    box = df.iloc[-cfg["box_bars"]:]
    hi, lo, last = float(box["h"].max()), float(box["l"].min()), float(df["c"].iloc[-1])
    if hi <= lo or last >= hi:
        return None
    mid = (hi + lo) / 2
    return {"trigger": hi, "stop": mid, "target": hi + cfg["tp_r"] * (hi - mid), "box_lo": lo}


def manage(ctx):
    """Fill armed buy-stops against real 5m highs since they were armed."""
    cfg, st = ctx.cfg, ctx.state
    pend = st.setdefault("pending", {})
    for coin, o in list(pend.items()):
        armed = datetime.fromisoformat(o["armed"])
        if ctx.now >= armed + timedelta(hours=cfg["entry_valid_h"]):
            del pend[coin]
            continue
        try:
            bars = ctx.hl.candles_since(coin, "5m", int(o["armed_ms"]))
        except Exception:
            continue
        hit = bars[bars["h"] >= o["trigger"]]
        if hit.empty:
            continue
        fill = max(o["trigger"], float(hit["o"].iloc[0]))       # gap above the stop fills at the open
        del pend[coin]
        main_ok = len(ctx.book.positions) < cfg["max_open"] and not ctx.book.holds(coin)
        m, s = ctx.emit(coin, 1, fill, o["stop"], cfg["risk_pct"], target=o["target"], time_stop_h=cfg["hold_h"],
                        tag="short_squeeze", main=main_ok, meta=o["meta"])
        ctx.log.info("FILL buy-stop %s @ %.6g stop=%.6g tgt=%.6g main=%s shadow=%s", coin, fill, o["stop"],
                     o["target"], bool(m), bool(s))


def on_cycle(ctx):
    cfg, st = ctx.cfg, ctx.state
    pend = st.setdefault("pending", {})
    perps = ctx.hl.perp_ctx()
    start = ctx.hl.now_ms() - 72 * 3_600_000
    f24, f72 = {}, {}
    for coin in cfg["universe"]:
        if coin not in perps:
            continue
        try:
            rates = [r for _, r in ctx.hl.funding_history(coin, start)]
        except Exception:
            continue
        if len(rates) >= 24:
            f24[coin], f72[coin] = float(np.mean(rates[-24:])), float(np.mean(rates))
    pct = crowding(f24)
    for coin in [c for c in f24 if f24[c] < 0 and pct.get(c, 0) >= cfg["crowded_pctile"]]:
        if coin in pend or (ctx.book.holds(coin) and (ctx.shadow is None or ctx.shadow.holds(coin))):
            continue
        df = ctx.hl.candles(coin, "1h", cfg["box_bars"] + 2)
        o = arm(df, f24[coin], pct[coin], perps[coin]["day_vlm"], cfg)
        if o is None:
            continue
        o.update({"armed": ctx.now.isoformat(), "armed_ms": ctx.hl.now_ms(),
                  "meta": {"funding_24h": f24[coin], "funding_72h": f72[coin], "crowd_pctile": round(pct[coin], 3),
                           "box_width_pct": round((o["trigger"] / o["box_lo"] - 1) * 100, 2)}})
        pend[coin] = o
        ctx.log.info("ARM buy-stop %s @ %.6g (24h funding %.5f%%/h, pctile %.2f)", coin, o["trigger"],
                     100 * f24[coin], pct[coin])
