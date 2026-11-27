"""The same feature vector for every signal from every bot, logged at signal
time so each bot's ML (core/ml.py) can later learn which of its own signals
work. Direction-sensitive features are multiplied by the trade side, so
"+" always means "in the trade's favour" (e.g. side_ret_24h > 0 = buying
something that already went up / shorting something that went down).

Only closed bars are used: nothing here can see the future.
"""
import math

import numpy as np

from . import hl, indicators


def _rsi(c, n=14):
    d = c.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    rs = up.iloc[-1] / dn.iloc[-1] if dn.iloc[-1] > 0 else np.inf
    return 100 - 100 / (1 + rs)


def _ret(c, n):
    return float(c.iloc[-1] / c.iloc[-1 - n] - 1) if len(c) > n else np.nan


def generic(coin, side, px, stop, target, now, meta=None):
    """dict of floats. Never raises: a failed lookup leaves NaN (the model imputes)."""
    f = {"side": float(side)}
    try:
        df = hl.candles(coin, "1h", 200)
        c = df["c"]
        lr = np.log(c).diff().dropna()
        for n in (1, 4, 24, 72):
            f[f"side_ret_{n}h"] = side * _ret(c, n)
        v24, v7d = lr.iloc[-24:].std() * math.sqrt(24), lr.iloc[-168:].std() * math.sqrt(24)
        f["vol_24h"], f["vol_ratio"] = float(v24), float(v24 / v7d) if v7d > 0 else np.nan
        e = indicators.ema(c, 50).iloc[-1]
        f["side_dist_ema50"] = side * float(c.iloc[-1] / e - 1)
        f["rsi14_side"] = side * (float(_rsi(c)) - 50)
    except Exception:
        pass
    try:
        b = hl.candles("BTC", "1h", 200)["c"]
        f["side_btc_ret_24h"] = side * _ret(b, 24)
        f["btc_vol_24h"] = float(np.log(b).diff().iloc[-24:].std() * math.sqrt(24))
    except Exception:
        pass
    try:
        ctx = hl.perp_ctx().get(coin) or {}
        f["side_funding_apy"] = side * ctx.get("funding", np.nan) * 24 * 365
        f["log_day_vlm"] = math.log10(ctx["day_vlm"]) if ctx.get("day_vlm") else np.nan
    except Exception:
        pass
    f["stop_pct"] = abs(px - stop) / px if stop else np.nan
    f["target_r"] = abs(target - px) / abs(px - stop) if (stop and target and px != stop) else np.nan
    f["hour_sin"], f["hour_cos"] = math.sin(2 * math.pi * now.hour / 24), math.cos(2 * math.pi * now.hour / 24)
    f["weekend"] = float(now.weekday() >= 5)
    for k, v in (meta or {}).items():
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            f[f"m_{k}"] = float(v)
    return {k: (float(v) if v is not None and np.isfinite(v) else np.nan) for k, v in f.items()}
