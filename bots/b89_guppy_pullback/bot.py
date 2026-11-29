"""b89 -- Guppy pullback into an expanded investor group, 4h bars (guidebook pp. 78-79:
"Investor EMAs are now bearishly expanded. Price pullbacks to these areas are good short
opportunities"; p. 89: "higher lows + deeper penetration into investor EMAs").

  Trend   investor EMAs fanned in order (30 > 35 > ... > 60 for longs) and widening (their
          spread now > 5 bars ago).
  Setup   within the last 3 bars the trader group dipped INTO the investor band (min trader
          EMA below EMA30) without breaking it (min trader EMA still above EMA60).
  Trigger the traders turn back: EMA3 crosses back above EMA8 on the last closed bar.
  Stop    below the lowest low of the last 5 bars (kept 1-4 ATR); trails to the Countback Line.
  Exit    close if the trader group falls fully below the investors; 10-day time stop.
  Size    1% risk, max 6 open, liquid perps (top 40, >= $3M/day). SHORT mirrored.
"""
from core import ta

CONFIG = {"start_equity": 10_000, "cycle": "4h", "cycle_offset_s": 190, "top_n": 40, "min_day_vlm": 3_000_000,
          "dip_bars": 3, "widen_bars": 5, "atr_n": 14, "min_atr": 1.0, "max_atr": 4.0, "risk_pct": 0.01,
          "max_open": 6, "hold_h": 240, "trail_cbl": True, "cbl_lookback": 20}


def signal(df, cfg):
    g = ta.guppy(df)
    for side in (1, -1):
        if not ta.investors_ordered(g, side):
            continue
        if not g["i_spread"].iloc[-1] > g["i_spread"].iloc[-1 - cfg["widen_bars"]]:
            continue
        w = g.iloc[-cfg["dip_bars"]:]
        if side > 0:
            dipped = (w["t_min"] < w["i30"]).any() and (w["t_min"] > w["i60"]).all()
            turn = g["t3"].iloc[-1] > g["t8"].iloc[-1] and g["t3"].iloc[-2] <= g["t8"].iloc[-2]
            level = float(df["l"].iloc[-5:].min())
        else:
            dipped = (w["t_max"] > w["i30"]).any() and (w["t_max"] < w["i60"]).all()
            turn = g["t3"].iloc[-1] < g["t8"].iloc[-1] and g["t3"].iloc[-2] >= g["t8"].iloc[-2]
            level = float(df["h"].iloc[-5:].max())
        if dipped and turn:
            return {"side": side, "stop_level": level,
                    "meta": {"i_spread": round(float(g["i_spread"].iloc[-1]), 5)}}
    return None


def exit_rule(df, side):
    g = ta.guppy(df)
    if side > 0 and g["t_max"].iloc[-1] < g["i_min"].iloc[-1]:
        return "traders fell through the investors"
    if side < 0 and g["t_min"].iloc[-1] > g["i_max"].iloc[-1]:
        return "traders broke above the investors"
    return None


def on_cycle(ctx):
    ta.run_scan(ctx, "4h", 160, signal, exit_rule, tag="guppy_pullback")
