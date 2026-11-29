"""b91 -- Guppy "bubble pops", daily bars (guidebook pp. 90-92: "When the trader EMAs make a
massive peak like this get prepared for some carnage"; "normal degree of expansion, relative to
past trends" vs "WTF is this").

  Bubble  the gap between the trader and investor groups ((mean trader - mean investor) / mean
          investor) is more than 3 standard deviations above its own last 365 days.
  Trigger the traders have started to roll over: EMA3 below EMA5 on the last closed day.
  Trade   SHORT. Stop above the highest high of the last 5 days (kept 1-4 ATR). Target the
          investor group (mean investor EMA). 20-day time stop. Short only (the book's case).
  Size    1% risk, max 4 open, liquid perps (top 40, >= $3M/day).
"""
from core import ta

CONFIG = {"start_equity": 10_000, "cycle": "1d", "cycle_offset_s": 330, "top_n": 40, "min_day_vlm": 3_000_000,
          "z_window": 365, "z_min": 3.0, "high_bars": 5, "atr_n": 14, "min_atr": 1.0, "max_atr": 4.0,
          "risk_pct": 0.01, "max_open": 4, "hold_h": 480, "min_bars": 200}


def signal(df, cfg):
    g = ta.guppy(df)
    gap = (g["t_mean"] - g["i_mean"]) / g["i_mean"]
    hist = gap.iloc[-cfg["z_window"] - 1:-1].dropna()
    if len(hist) < 150 or not hist.std() > 0:
        return None
    z = (gap.iloc[-1] - hist.mean()) / hist.std()
    if z < cfg["z_min"] or not g["t3"].iloc[-1] < g["t5"].iloc[-1]:
        return None
    return {"side": -1, "stop_level": float(df["h"].iloc[-cfg["high_bars"]:].max()),
            "target": float(g["i_mean"].iloc[-1]), "meta": {"gap_z": round(float(z), 2)}}


def on_cycle(ctx):
    ta.run_scan(ctx, "1d", 420, signal, None, tag="guppy_bubble")
