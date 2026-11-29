"""b96 -- Market-structure continuation, 4h bars (guidebook Price Action pp. 30-35: "a bullish or
up-trending market is that each high would be higher than the previous high, and each low would
also be higher than the previous low"; Risk Management p. 23: "I will personally use 2:1").

  Trend   the last two confirmed swing highs AND swing lows are rising (higher highs, higher
          lows; core/ta.py:structure, 2-bar fractals). Mirror for lower highs / lower lows.
  Entry   the last closed bar closes above the most recent swing high (the bar before did
          not): the next higher high is being made.
  Stop    below the most recent swing low (the higher low), kept 1-4 ATR(14).
  Target  2R. Stop trails to the Countback Line; 5-day time stop.
  Size    1% risk, max 6 open, liquid perps (top 40, >= $3M/day).
"""
from core import ta

CONFIG = {"start_equity": 10_000, "cycle": "4h", "cycle_offset_s": 290, "top_n": 40, "min_day_vlm": 3_000_000,
          "k": 2, "target_r": 2.0, "atr_n": 14, "min_atr": 1.0, "max_atr": 4.0, "risk_pct": 0.01, "max_open": 6,
          "hold_h": 120, "trail_cbl": True, "cbl_lookback": 20, "min_bars": 60}


def signal(df, cfg):
    side = ta.structure(df, cfg["k"])
    if not side:
        return None
    hs, ls = ta.swings(df, cfg["k"])
    c = df["c"]
    if side > 0:
        lvl = hs[-1][1]
        if c.iloc[-1] > lvl and c.iloc[-2] <= lvl:
            return {"side": 1, "stop_level": ls[-1][1], "target_r": cfg["target_r"], "meta": {"swing_high": lvl}}
    else:
        lvl = ls[-1][1]
        if c.iloc[-1] < lvl and c.iloc[-2] >= lvl:
            return {"side": -1, "stop_level": hs[-1][1], "target_r": cfg["target_r"], "meta": {"swing_low": lvl}}
    return None


def on_cycle(ctx):
    ta.run_scan(ctx, "4h", 120, signal, None, tag="structure_break")
