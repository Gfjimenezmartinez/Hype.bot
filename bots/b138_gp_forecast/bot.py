"""b138 -- Gaussian-process forecast, daily bars (Crypto.Quant.AI.Bot.Auto/37_gaussian_processes.py
fit_gp_regression: RBF + white-noise kernel).

  Fit     a GP on the last 120 daily log closes against time (kernel: constant x RBF(length
          ~20 days, fitted) + white noise, normalised target), refitted every day per coin.
  Signal  forecast 3 days ahead: z = (predicted mean - today's log close) / predictive std.
          LONG if z >= 1, SHORT if z <= -1 (the forecast beats its own uncertainty).
  Exit    3-day time stop; stop 2 ATR(14).
  Size    1% risk, max 6 open, liquid perps (top 40, >= $3M/day).
GPs extrapolate a smooth trend and revert to the mean far from the data; this tests whether
that 3-day extrapolation carries any information.
"""
import warnings

import numpy as np

from core import ta

CONFIG = {"start_equity": 10_000, "cycle": "1d", "cycle_offset_s": 370, "top_n": 40, "min_day_vlm": 3_000_000,
          "fit_days": 120, "horizon_d": 3, "z_min": 1.0, "atr_n": 14, "min_atr": 2.0, "max_atr": 2.0,
          "risk_pct": 0.01, "max_open": 6, "hold_h": 72, "min_bars": 125}


def gp_z(close, cfg):
    """Pure: (z, mean, std) of the horizon_d-ahead log-price forecast."""
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel
    y = np.log(np.asarray(close, float))[-cfg["fit_days"]:]
    x = np.arange(len(y), dtype=float).reshape(-1, 1)
    kernel = ConstantKernel(1.0, (1e-3, 1e3)) * RBF(20.0, (3.0, 200.0)) + WhiteKernel(1e-3, (1e-6, 1e-1))
    gp = GaussianProcessRegressor(kernel=kernel, normalize_y=True, n_restarts_optimizer=0, random_state=42)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        gp.fit(x, y)
        mu, sd = gp.predict(np.array([[len(y) - 1 + cfg["horizon_d"]]], float), return_std=True)
    mu, sd = float(mu[0]), float(sd[0])
    return ((mu - y[-1]) / sd if sd > 0 else 0.0), mu, sd


def signal(df, cfg):
    z, mu, sd = gp_z(df["c"].values, cfg)
    if z >= cfg["z_min"]:
        return {"side": 1, "stop_level": None, "meta": {"gp_z": round(z, 2)}}
    if z <= -cfg["z_min"]:
        return {"side": -1, "stop_level": None, "meta": {"gp_z": round(z, 2)}}
    return None


def on_cycle(ctx):
    ta.run_scan(ctx, "1d", 140, signal, None, tag="gp_forecast")
