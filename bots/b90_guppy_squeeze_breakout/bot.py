"""b90 -- Guppy compression breakout with volume, 4h bars (guidebook pp. 85-89: "Compression of
Investor EMAs and Trader EMAs followed by breakout"; Volume lesson p. 43: "a sizable increase in
volume may point to a breakout").

  Squeeze  the spread of all 12 Guppy EMAs (as % of price) was in the lowest 10% of its last
           120 bars at some point in the last 6 bars.
  Breakout the last closed bar closes above the highest high of the prior 20 bars, on volume
           >= 1.5x its 20-bar average, with the trader group above the investor group.
  Stop     below the lowest low of the last 10 bars (the squeeze), kept 1-4 ATR; trails to
           the Countback Line. Exit: trader group fully below investors; 10-day time stop.
  Size     1% risk, max 6 open, liquid perps (top 40, >= $3M/day). SHORT mirrored.
"""
from core import ta

CONFIG = {"start_equity": 10_000, "cycle": "4h", "cycle_offset_s": 210, "top_n": 40, "min_day_vlm": 3_000_000,
          "squeeze_q": 0.10, "squeeze_window": 120, "squeeze_recent": 6, "break_n": 20, "vol_mult": 1.5,
          "vol_n": 20, "range_bars": 10, "atr_n": 14, "min_atr": 1.0, "max_atr": 4.0, "risk_pct": 0.01,
          "max_open": 6, "hold_h": 240, "trail_cbl": True, "cbl_lookback": 20, "min_bars": 150}


def signal(df, cfg):
    g = ta.guppy(df)
    sp = g["spread"].iloc[-cfg["squeeze_window"]:]
    if sp.isna().any() or len(sp) < cfg["squeeze_window"]:
        return None
    thr = sp.quantile(cfg["squeeze_q"])
    if not (sp.iloc[-cfg["squeeze_recent"]:] <= thr).any():
        return None
    c, v = df["c"], df["v"]
    prior = df.iloc[-cfg["break_n"] - 1:-1]
    vavg = v.iloc[-cfg["vol_n"] - 1:-1].mean()
    if not vavg > 0 or v.iloc[-1] < cfg["vol_mult"] * vavg:
        return None
    rng = df.iloc[-cfg["range_bars"]:]
    if c.iloc[-1] > prior["h"].max() and g["t_min"].iloc[-1] > g["i_max"].iloc[-1]:
        return {"side": 1, "stop_level": float(rng["l"].min()), "meta": {"vol_x": round(float(v.iloc[-1] / vavg), 2)}}
    if c.iloc[-1] < prior["l"].min() and g["t_max"].iloc[-1] < g["i_min"].iloc[-1]:
        return {"side": -1, "stop_level": float(rng["h"].max()), "meta": {"vol_x": round(float(v.iloc[-1] / vavg), 2)}}
    return None


def exit_rule(df, side):
    g = ta.guppy(df)
    if side > 0 and g["t_max"].iloc[-1] < g["i_min"].iloc[-1]:
        return "traders fell through the investors"
    if side < 0 and g["t_min"].iloc[-1] > g["i_max"].iloc[-1]:
        return "traders broke above the investors"
    return None


def on_cycle(ctx):
    ta.run_scan(ctx, "4h", 200, signal, exit_rule, tag="guppy_squeeze")
