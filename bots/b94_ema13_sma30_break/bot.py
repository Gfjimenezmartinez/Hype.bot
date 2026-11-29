"""b94 -- 13 EMA x 30 MA cross confirmed by a break of resistance, 4h bars (guidebook p. 56:
"Bull cross of the 30MA and 13EMA", "Break and close above resistance very bullish").

  Cross   EMA13 crossed above SMA30 within the last 3 closed bars.
  Break   the last closed bar closes above the highest high of the 20 bars before it (and the
          bar before did not) -- a fresh break and close above resistance.
  Stop    2 ATR(14). Exit when EMA13 crosses back below SMA30; 20-day time stop.
  Size    1% risk, max 6 open, liquid perps (top 40, >= $3M/day). SHORT mirrored.
"""
from core import ta
from core.indicators import ema

CONFIG = {"start_equity": 10_000, "cycle": "4h", "cycle_offset_s": 270, "top_n": 40, "min_day_vlm": 3_000_000,
          "fast": 13, "slow": 30, "cross_within": 3, "break_n": 20, "atr_n": 14, "min_atr": 2.0, "max_atr": 2.0,
          "risk_pct": 0.01, "max_open": 6, "hold_h": 480, "min_bars": 60}


def _lines(df, cfg):
    c = df["c"].astype(float)
    return ema(c, cfg["fast"]), c.rolling(cfg["slow"]).mean()


def signal(df, cfg):
    f, s = _lines(df, cfg)
    d = (f - s).iloc[-cfg["cross_within"] - 1:]
    if d.isna().any():
        return None
    up = any(d.iloc[i] > 0 >= d.iloc[i - 1] for i in range(1, len(d))) and d.iloc[-1] > 0
    dn = any(d.iloc[i] < 0 <= d.iloc[i - 1] for i in range(1, len(d))) and d.iloc[-1] < 0
    c = df["c"]
    res = df["h"].iloc[-cfg["break_n"] - 1:-1].max()
    sup = df["l"].iloc[-cfg["break_n"] - 1:-1].min()
    res_prev = df["h"].iloc[-cfg["break_n"] - 2:-2].max()
    sup_prev = df["l"].iloc[-cfg["break_n"] - 2:-2].min()
    if up and c.iloc[-1] > res and c.iloc[-2] <= res_prev:
        return {"side": 1, "stop_level": None, "meta": {"res": float(res)}}
    if dn and c.iloc[-1] < sup and c.iloc[-2] >= sup_prev:
        return {"side": -1, "stop_level": None, "meta": {"sup": float(sup)}}
    return None


def exit_rule(df, side):
    f, s = _lines(df, CONFIG)
    if side > 0 and f.iloc[-1] < s.iloc[-1]:
        return "EMA13 back below SMA30"
    if side < 0 and f.iloc[-1] > s.iloc[-1]:
        return "EMA13 back above SMA30"
    return None


def on_cycle(ctx):
    ta.run_scan(ctx, "4h", 120, signal, exit_rule, tag="ema13_sma30")
