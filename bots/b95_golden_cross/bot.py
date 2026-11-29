"""b95 -- Golden cross / death cross, daily bars (guidebook p. 11: "a 1D MA Death Cross is a much
stronger indication of a change in the trend than a 1H MA Death Cross"; the user asked for it).

  Entry   SMA50 crosses above SMA200 on the last closed day -> LONG (golden cross); crosses
          below -> SHORT (death cross).
  Stop    3 ATR(20) (a disaster stop: the cross is the real exit).
  Exit    the opposite cross. No time stop, no target.
  Size    1% risk, max 6 open, b1's 18 large coins (enough history for a 200-day average).
"""
from core import ta

CONFIG = {"start_equity": 10_000, "cycle": "1d", "cycle_offset_s": 350,
          "universe": ["BTC", "ETH", "SOL", "XRP", "BNB", "DOGE", "ADA", "AVAX", "LINK", "LTC", "BCH", "SUI",
                       "HYPE", "TRX", "DOT", "NEAR", "AAVE", "UNI"],
          "fast": 50, "slow": 200, "atr_n": 20, "min_atr": 3.0, "max_atr": 3.0, "risk_pct": 0.01, "max_open": 6,
          "min_bars": 205}


def _diff(df, cfg):
    c = df["c"].astype(float)
    return c.rolling(cfg["fast"]).mean() - c.rolling(cfg["slow"]).mean()


def signal(df, cfg):
    d = _diff(df, cfg)
    if d.iloc[-2:].isna().any():
        return None
    if d.iloc[-1] > 0 >= d.iloc[-2]:
        return {"side": 1, "stop_level": None, "meta": {"cross": "golden"}}
    if d.iloc[-1] < 0 <= d.iloc[-2]:
        return {"side": -1, "stop_level": None, "meta": {"cross": "death"}}
    return None


def exit_rule(df, side):
    d = _diff(df, CONFIG).iloc[-1]
    if side > 0 and d < 0:
        return "death cross"
    if side < 0 and d > 0:
        return "golden cross"
    return None


def on_cycle(ctx):
    ta.run_scan(ctx, "1d", 260, signal, exit_rule, coins=ctx.cfg["universe"], tag="golden_cross")
