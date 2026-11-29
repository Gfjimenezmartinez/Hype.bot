"""b88 -- Guppy MMA flip, 4h bars (CryptoCartel guidebook pp. 67-93, "Bullish/Bearish Guppy flip").

  Groups  trader EMAs 3,5,8,10,12,15; investor EMAs 30,35,40,45,50,60 (core/ta.py).
  Entry   LONG when the WHOLE trader group is above the whole investor group (min trader >
          max investor) on the last closed bar but was not on the bar before, and the
          investor group is rising (EMA30 above its value 3 bars ago). SHORT mirrored.
  Stop    the Countback Line (book pp. 94-95), kept between 1 and 4 ATR(14) from entry.
  Exit    stop trails to the Countback Line each bar (never loosened); close on the opposite
          full separation (bearish flip for a long); 20-day time stop.
  Size    1% equity risk, max 6 open, liquid perps (top 40, >= $3M/day).
Fixed from the book before any test; replayed on Binance 2022-2026 before going live.
"""
from core import ta

CONFIG = {"start_equity": 10_000, "cycle": "4h", "cycle_offset_s": 170, "top_n": 40, "min_day_vlm": 3_000_000,
          "slope_bars": 3, "atr_n": 14, "min_atr": 1.0, "max_atr": 4.0, "risk_pct": 0.01, "max_open": 6,
          "hold_h": 480, "trail_cbl": True, "cbl_lookback": 20}


def signal(df, cfg):
    g = ta.guppy(df)
    now_up, was_up = g["t_min"].iloc[-1] > g["i_max"].iloc[-1], g["t_min"].iloc[-2] > g["i_max"].iloc[-2]
    now_dn, was_dn = g["t_max"].iloc[-1] < g["i_min"].iloc[-1], g["t_max"].iloc[-2] < g["i_min"].iloc[-2]
    slope = g["i30"].iloc[-1] - g["i30"].iloc[-1 - cfg["slope_bars"]]
    side = 1 if (now_up and not was_up and slope > 0) else -1 if (now_dn and not was_dn and slope < 0) else 0
    if not side:
        return None
    return {"side": side, "stop_level": ta.countback_line(df, side, cfg["cbl_lookback"]),
            "meta": {"spread": round(float(g["spread"].iloc[-1]), 5)}}


def exit_rule(df, side):
    g = ta.guppy(df)
    if side > 0 and g["t_max"].iloc[-1] < g["i_min"].iloc[-1]:
        return "bearish guppy flip"
    if side < 0 and g["t_min"].iloc[-1] > g["i_max"].iloc[-1]:
        return "bullish guppy flip"
    return None


def on_cycle(ctx):
    ta.run_scan(ctx, "4h", 160, signal, exit_rule, tag="guppy_flip")
