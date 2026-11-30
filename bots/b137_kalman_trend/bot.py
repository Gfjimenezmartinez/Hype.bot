"""b137 -- Kalman local-linear-trend detector, 4h bars (state-space idea of
Crypto.Quant.AI.Bot.Auto/20_adaptive_forecast.py and 42_kalman_smoother.py, run FORWARD ONLY:
the smoother of script 42 uses future bars and cannot trade).

Not a return forecaster (the main bot's Kalman/MRAC forecast scored an out-of-sample R^2 of
-67% and was switched off): it only asks whether the filtered trend slope is clearly non-zero.

  Model   log price = level + noise; level_t = level_t-1 + slope_t-1 + w1; slope_t = slope_t-1 + w2.
          Observation variance R = variance of 4h log returns over the last 60 bars; level
          noise 0.1 R, slope noise 1e-4 R (a smooth trend), filtered over the last 300 bars.
  Entry   LONG when the slope's t-stat (slope / its posterior std) crosses above +2; SHORT
          when it crosses below -2.
  Exit    when |t| falls below 0.5; stop 3 ATR(14); 20-day time stop.
  Size    1% risk, max 6 open, liquid perps (top 40, >= $3M/day).
"""
import numpy as np
import pandas as pd

from core import ta

CONFIG = {"start_equity": 10_000, "cycle": "4h", "cycle_offset_s": 310, "top_n": 40, "min_day_vlm": 3_000_000,
          "fit_bars": 300, "r_bars": 60, "q_level": 0.1, "q_slope": 1e-4, "t_entry": 2.0, "t_exit": 0.5,
          "atr_n": 14, "min_atr": 3.0, "max_atr": 3.0, "risk_pct": 0.01, "max_open": 6, "hold_h": 480,
          "min_bars": 200}


def slope_t(close, cfg):
    """Pure: array of the filtered slope t-stat for every bar (forward Kalman filter)."""
    y = np.log(np.asarray(close, float))
    r = np.diff(y)
    n = cfg["r_bars"]
    # causal noise level: variance of the (up to) 60 returns ending at each bar -- a single R
    # from the window's last 60 bars leaked later bars into earlier t-stats (unit test 2026-11-29)
    s = pd.Series(r)
    R_t = s.pow(2).rolling(n, min_periods=10).mean().bfill().values
    if not np.all(np.isfinite(R_t)) or not R_t.max() > 0:
        return np.zeros(len(y))
    F = np.array([[1.0, 1.0], [0.0, 1.0]])
    x = np.array([y[0], 0.0])
    P = np.diag([R_t[0], R_t[0]])
    out = np.zeros(len(y))
    for t in range(1, len(y)):
        R = max(R_t[t - 1], 1e-12)               # returns up to and including bar t
        Q = np.diag([cfg["q_level"] * R, cfg["q_slope"] * R])
        x = F @ x
        P = F @ P @ F.T + Q
        S = P[0, 0] + R
        K = P[:, 0] / S
        x = x + K * (y[t] - x[0])
        P = P - np.outer(K, P[0, :])
        out[t] = x[1] / np.sqrt(P[1, 1]) if P[1, 1] > 0 else 0.0
    return out


def signal(df, cfg):
    t = slope_t(df["c"].values[-cfg["fit_bars"]:], cfg)
    if t[-1] >= cfg["t_entry"] > t[-2]:
        return {"side": 1, "stop_level": None, "meta": {"t": round(float(t[-1]), 2)}}
    if t[-1] <= -cfg["t_entry"] < t[-2]:
        return {"side": -1, "stop_level": None, "meta": {"t": round(float(t[-1]), 2)}}
    return None


def exit_rule(df, side):
    t = slope_t(df["c"].values[-CONFIG["fit_bars"]:], CONFIG)[-1]
    return "trend t-stat faded" if abs(t) < CONFIG["t_exit"] else None


def on_cycle(ctx):
    ta.run_scan(ctx, "4h", 320, signal, exit_rule, tag="kalman_trend")
