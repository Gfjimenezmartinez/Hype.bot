"""b92 -- "Magic rectangle" / order block retest, 4h bars (guidebook pp. 44-49, Cred).

  Block   a bar CLOSES beyond the last confirmed swing high (bullish break of market
          structure); the zone is the last down candle before the impulse that did it
          ("I) downmove/downcandles, II) preceding/led to a move up, III) move up shifted
          market structure"). Bearish mirrored. core/ta.py:order_blocks.
  Entry   the FIRST time price returns into the zone ("the first test of a magic rectangle
          is your highest probability bet"), with the bar closing back on the right side of
          the zone (bullish: close >= zone low). The newest block wins if several qualify.
  Stop    just beyond the zone ("your stop goes where your idea has been invalidated"), at
          least 0.5 and at most 4 ATR(14).
  Target  the old high / low the impulse made ("target old highs"); skipped if closer than
          1.5R (the book prefers 2:1). 5-day time stop.
  Size    1% risk, max 6 open, liquid perps (top 40, >= $3M/day).
"""
from core import ta
from core.indicators import atr

CONFIG = {"start_equity": 10_000, "cycle": "4h", "cycle_offset_s": 230, "top_n": 40, "min_day_vlm": 3_000_000,
          "max_age_bars": 60, "atr_n": 14, "min_atr": 0.5, "max_atr": 4.0, "stop_pad_atr": 0.2,
          "min_target_r": 1.5, "risk_pct": 0.01, "max_open": 6, "hold_h": 120, "min_bars": 60}


def signal(df, cfg):
    last = len(df) - 1
    a = float(atr(df, cfg["atr_n"]).iloc[-1])
    c = float(df["c"].iloc[-1])
    for z in reversed(ta.order_blocks(df)):
        if last - z["bos"] > cfg["max_age_bars"]:
            break
        if ta.first_touch(df, z, z["bos"]) != last:
            continue
        if z["side"] > 0 and c >= z["lo"]:
            return {"side": 1, "stop_level": z["lo"] - cfg["stop_pad_atr"] * a, "target": z["leg_extreme"],
                    "meta": {"zone_lo": z["lo"], "zone_hi": z["hi"], "age": last - z["bos"]}}
        if z["side"] < 0 and c <= z["hi"]:
            return {"side": -1, "stop_level": z["hi"] + cfg["stop_pad_atr"] * a, "target": z["leg_extreme"],
                    "meta": {"zone_lo": z["lo"], "zone_hi": z["hi"], "age": last - z["bos"]}}
    return None


def on_cycle(ctx):
    ta.run_scan(ctx, "4h", 160, signal, None, tag="order_block")
