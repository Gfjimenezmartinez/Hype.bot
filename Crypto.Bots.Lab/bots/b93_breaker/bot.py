"""b93 -- Breaker: a failed order block traded from the other side, 4h bars (guidebook pp. 46-48:
"If a magic rectangle fails to perform ... the trade is taken in the opposite direction when price
returns to retest it", "support flips resistance").

  Block   as b92 (core/ta.py:order_blocks).
  Failure a bar closes CLEANLY through the zone (bullish block: close below zone low by at least
          0.25 ATR(14)) after the break of structure.
  Entry   the FIRST bar after that failure that trades back into the zone (bullish block: high
          >= zone low) and closes back outside it (close < zone high) -> SHORT. Mirrored.
  Stop    beyond the far side of the zone (0.5-4 ATR). Target the extreme made since the
          failure ("load zee damp"), skipped if closer than 1.5R. 5-day time stop.
  Size    1% risk, max 6 open, liquid perps (top 40, >= $3M/day).
"""
from core import ta
from core.indicators import atr

CONFIG = {"start_equity": 10_000, "cycle": "4h", "cycle_offset_s": 250, "top_n": 40, "min_day_vlm": 3_000_000,
          "max_age_bars": 80, "clean_atr": 0.25, "atr_n": 14, "min_atr": 0.5, "max_atr": 4.0, "stop_pad_atr": 0.2,
          "min_target_r": 1.5, "risk_pct": 0.01, "max_open": 6, "hold_h": 120, "min_bars": 60}


def signal(df, cfg):
    last = len(df) - 1
    av = atr(df, cfg["atr_n"])
    a = float(av.iloc[-1])
    h, l, c = df["h"].values, df["l"].values, df["c"].values
    for z in reversed(ta.order_blocks(df)):
        if last - z["bos"] > cfg["max_age_bars"]:
            break
        s = z["side"]
        fail = None
        for t in range(z["bos"] + 1, last):
            at = float(av.iloc[t])
            if (s > 0 and c[t] < z["lo"] - cfg["clean_atr"] * at) or (s < 0 and c[t] > z["hi"] + cfg["clean_atr"] * at):
                fail = t
                break
        if fail is None:
            continue
        retest = None
        for t in range(fail + 1, last + 1):
            if (s > 0 and h[t] >= z["lo"]) or (s < 0 and l[t] <= z["hi"]):
                retest = t
                break
        if retest != last:
            continue
        if s > 0 and c[last] < z["hi"]:
            return {"side": -1, "stop_level": z["hi"] + cfg["stop_pad_atr"] * a, "target": float(l[fail:last + 1].min()),
                    "meta": {"zone_lo": z["lo"], "zone_hi": z["hi"]}}
        if s < 0 and c[last] > z["lo"]:
            return {"side": 1, "stop_level": z["lo"] - cfg["stop_pad_atr"] * a, "target": float(h[fail:last + 1].max()),
                    "meta": {"zone_lo": z["lo"], "zone_hi": z["hi"]}}
    return None


def on_cycle(ctx):
    ta.run_scan(ctx, "4h", 160, signal, None, tag="breaker")
