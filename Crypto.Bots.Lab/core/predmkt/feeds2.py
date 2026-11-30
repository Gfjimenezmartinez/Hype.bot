"""Extra inputs for the b104-b111 prediction-market bots (read-only public data).

  klines(coin, interval, n)        closed Binance futures bars (o/h/l/c/v) for the Guppy bots.
  garch_var_per_s(coin, horizon)   GARCH(1,1)-t forecast of the average variance over a horizon.
  implied_var_per_s(coin)          Deribit DVOL implied vol (BTC, ETH only).
  hawkes_jump_params(coin)         jump size + self-exciting (Hawkes) jump rate, current level.
"""
import math
import time

from core.predmkt import bgfit
from core.predmkt.feeds import BN_FUT, BN_MAX_BARS, _get, _s

_kl, _garch, _dvol, _hawkes = {}, {}, {}, {}
IV_STEP_S = {"1m": 60, "5m": 300, "15m": 900, "1h": 3600, "1d": 86400}


def klines(coin, interval, n=200, ttl=None):
    """Closed Binance futures bars as a DataFrame (o/h/l/c/v), cached for about half a bar."""
    import pandas as pd
    key = (coin, interval, n)
    hit = _kl.get(key)
    ttl = ttl if ttl is not None else min(60, IV_STEP_S[interval] / 2)
    if hit and time.time() - hit[0] < ttl:
        return hit[1]
    d = _get(f"{BN_FUT}/klines", {"symbol": f"{coin}USDT", "interval": interval, "limit": n + 1})
    if not d:
        return hit[1] if hit else None
    rows = d[:-1]                                         # drop the forming bar
    df = pd.DataFrame([[float(k[1]), float(k[2]), float(k[3]), float(k[4]), float(k[5])] for k in rows],
                      columns=["o", "h", "l", "c", "v"], index=pd.to_datetime([int(k[0]) for k in rows], unit="ms"))
    _kl[key] = (time.time(), df)
    return df


def garch_var_per_s(coin, horizon_s, ttl=600):
    """Average per-second log variance over the next horizon_s, from GARCH(1,1) with Student-t
    errors on the last ~16.7h of 1m returns (zero mean, returns x1000) -- the main bot's model
    (Crypto.Quant.AI.Bot.Auto/30_live_executor.py _btc_vol_ratio). A fit that did not converge
    is rejected (the main bot's 2026-11-27 fix): None is returned, and the bot skips."""
    import numpy as np
    res = bgfit.cached(("garch", coin), ttl, lambda: _garch_fit(coin))
    if res is None or horizon_s <= 0:
        return None
    steps = max(1, int(round(horizon_s / 60)))
    h = min(steps, 2880)
    path = res.forecast(horizon=h, reindex=False).variance.values[-1]
    total = float(path.sum()) + float(path[-1]) * max(0, steps - h)    # beyond 2 days: flat
    return total / 1e6 / (steps * 60.0)


def _garch_fit(coin):
    import numpy as np
    d = _get(f"{BN_FUT}/klines", {"symbol": f"{coin}USDT", "interval": "1m", "limit": BN_MAX_BARS})
    if not d or len(d) <= 300:
        return None
    c = np.array([float(k[4]) for k in d[:-1]])
    r = np.clip(1000 * np.diff(np.log(c)), -250, 250)    # 0.1bp units: 1m returns in % are too small to fit
    try:
        from arch import arch_model
        fit = arch_model(r, mean="Zero", vol="GARCH", p=1, q=1, dist="t").fit(disp="off", show_warning=False)
    except Exception:
        return None
    return fit if fit.convergence_flag == 0 else None


def implied_var_per_s(coin, ttl=300):
    """Deribit DVOL (30-day implied vol index, annualised %) as a per-second variance.
    Only BTC and ETH have one; None otherwise or if the feed is down."""
    if coin not in ("BTC", "ETH"):
        return None
    hit = _dvol.get(coin)
    if not hit or time.time() - hit[0] > ttl:
        now = int(time.time() * 1000)
        val = hit[1] if hit else None
        try:
            r = _s.get("https://www.deribit.com/api/v2/public/get_volatility_index_data",
                       params={"currency": coin, "start_timestamp": now - 3_600_000, "end_timestamp": now,
                               "resolution": 60}, timeout=10)
            rows = r.json()["result"]["data"]
            if rows:
                val = float(rows[-1][4])
        except Exception:
            pass
        _dvol[coin] = hit = (time.time(), val)
    v = hit[1]
    return (v / 100.0) ** 2 / (365.0 * 86400.0) if v else None


def _hawkes_compute(coin, ttl=0):
    """Jumps = 1m returns beyond 3x the trailing 60-bar std over the last ~16.7h (the rule of
    feeds.jump_params / 51_hawkes_cascade_model.py). A Hawkes fit gives the CURRENT jump rate,
    which relaxes back to its mean at rate beta - alpha. Rates per second. None if < 8 jumps,
    the fit failed, or the process is not stationary (alpha >= beta)."""
    import numpy as np
    from core.predmkt.hawkes import fit_hawkes, intensity_now
    hit = _hawkes.get(coin)
    if hit and time.time() - hit[0] < ttl:
        return hit[1]
    params = None
    d = _get(f"{BN_FUT}/klines", {"symbol": f"{coin}USDT", "interval": "1m", "limit": BN_MAX_BARS})
    if d and len(d) > 300:
        c = [float(k[4]) for k in d[:-1]]
        lr = [math.log(c[i] / c[i - 1]) for i in range(1, len(c))]
        times, sizes = [], []
        for i, r in enumerate(lr):
            w = lr[max(0, i - 60):i]
            if len(w) >= 20:
                sd = math.sqrt(sum(x * x for x in w) / len(w))
                if sd > 0 and abs(r) > 3 * sd:
                    times.append(i / 60.0)                 # hours since the window start
                    sizes.append(r)
        T = len(lr) / 60.0
        t = np.array(times)
        fit = fit_hawkes(t, T)
        if fit and fit["alpha"] < fit["beta"]:
            params = {"mu": fit["mu"] / 3600.0, "lam0": intensity_now(fit, t, T) / 3600.0,
                      "branching": fit["alpha"] / fit["beta"], "decay": (fit["beta"] - fit["alpha"]) / 3600.0,
                      "rms_j": math.sqrt(sum(x * x for x in sizes) / len(sizes)), "n_jumps": len(times)}
    _hawkes[coin] = (time.time(), params)
    return params


def hawkes_jump_params(coin, ttl=1800):
    """Background-fitted (core/predmkt/bgfit.py) Hawkes jump parameters; None until ready."""
    return bgfit.cached(("hawkes", coin), ttl, lambda: _hawkes_compute(coin))
