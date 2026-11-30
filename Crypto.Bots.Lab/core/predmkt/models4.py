"""Inputs for b144-b151 (concepts from Crypto.Quant.AI.Bot.Auto, read only).

  gp_prob       Gaussian-process forecast (script 37): GP on the last 120 bars of log price
                (bar size by horizon), predictive mean and std at expiry -> P(>= K).
  fused_spot    Kalman fusion (scripts 20 / 42, forward filter) of three venues' mids --
                Binance (mirror), Coinbase, Hyperliquid -- into one estimate of the price
                Chainlink aggregates; each source's noise is learned from its deviations.
  copula_shift  Gaussian-copula transfer (script 18): the BTC contract's market price, relative
                to our BTC model, says what the market knows about BTC's next move; with
                correlation rho that shifts the fair value of another coin's contract.
"""
import math
import time
import warnings

import numpy as np
import requests

from core.predmkt import bgfit, feeds, feeds2, pricing

# ---------------------------------------------------------------------- GP
_gp = {}


def _gp_fit(coin, iv, ttl):
    key = (coin, iv)
    hit = _gp.get(key)
    if hit and time.time() - hit[0] < ttl:
        return hit[1]
    out = None
    df = feeds2.klines(coin, iv, 120)
    if df is not None and len(df) >= 100:
        from sklearn.gaussian_process import GaussianProcessRegressor
        from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel
        y = np.log(df["c"].values.astype(float))
        x = np.arange(len(y), dtype=float).reshape(-1, 1)
        # Hyperparameters by full optimisation once an hour; in between, refit with them fixed
        # (a Cholesky solve, ms). Optimising every minute cost up to 6 s per 1m fit and stalled
        # the Polymarket loop to 14 s per pass in the smoke test (2026-11-29).
        prev = _gp_kernel.get(key)
        fresh = prev is None or time.time() - prev[0] > 3600
        if fresh:
            k = ConstantKernel(1.0, (1e-3, 1e3)) * RBF(20.0, (3.0, 300.0)) + WhiteKernel(1e-3, (1e-8, 1e-1))
            gp = GaussianProcessRegressor(kernel=k, normalize_y=True, n_restarts_optimizer=0, random_state=42)
        else:
            gp = GaussianProcessRegressor(kernel=prev[1], normalize_y=True, optimizer=None)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                gp.fit(x, y)
            if fresh:
                _gp_kernel[key] = (time.time(), gp.kernel_)
            out = (gp, len(y), float(y[-1]))
        except Exception:
            out = None
    _gp[key] = (time.time(), out)
    return out


_gp_kernel = {}       # (coin, interval) -> (fitted_at, optimised kernel)


def gp_prob(m, fv):
    """P(YES) from the GP's predictive distribution at expiry (above/updown only)."""
    if m["kind"] == "touch":
        return None
    tau = fv["tau"]
    iv = "1m" if tau <= 3600 else "5m" if tau <= 6 * 3600 else "1h"
    step = feeds2.IV_STEP_S[iv]
    fit = bgfit.cached(("gp", m["coin"], iv), min(step, 300), lambda: _gp_fit(m["coin"], iv, 0))
    if fit is None:
        return None
    gp, n, y_last = fit
    h = max(1.0, tau / step)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mu, sd = gp.predict(np.array([[n - 1 + h]], float), return_std=True)
    drift = float(mu[0]) - y_last                    # the GP's expected log move to expiry
    s = float(sd[0])
    if not s > 0:
        return None
    # centre on the live spot (bars are up to a minute old), keep the GP's drift and spread
    return pricing.ncdf((math.log(fv["S"] / fv["K"]) + drift) / s)


# ---------------------------------------------------------------------- fused spot
_cb = requests.Session()
_fuse = {}        # coin -> {"x", "P", "t", "noise": {src: var}}
CB_PRODUCTS = {"BTC": "BTC-USD", "ETH": "ETH-USD", "SOL": "SOL-USD", "XRP": "XRP-USD"}


def _coinbase(coin):
    p = CB_PRODUCTS.get(coin)
    if not p:
        return None
    try:
        d = _cb.get(f"https://api.exchange.coinbase.com/products/{p}/ticker", timeout=5).json()
        return (float(d["bid"]) + float(d["ask"])) / 2
    except Exception:
        return None


def fused_spot(coin, ttl=2.0):
    """Kalman filter: state = log true price (random walk); observations = each venue's log mid
    with its own noise variance, re-estimated as an EWMA of its squared innovation."""
    st = _fuse.get(coin)
    now = time.time()
    if st and now - st["t"] < ttl:
        return math.exp(st["x"])
    feeds.refresh_spot_pm([coin])
    obs = {"binance": feeds.spot_pm(coin), "coinbase": _coinbase(coin), "hyperliquid": feeds.spot_hl(coin)}
    obs = {k: math.log(v) for k, v in obs.items() if v}
    if not obs:
        return None
    if st is None:
        st = {"x": float(np.median(list(obs.values()))), "P": 1e-6, "t": now,
              "noise": {k: 1e-8 for k in ("binance", "coinbase", "hyperliquid")}}
    q = (feeds.var_per_s(coin) or 1e-8) * max(1.0, now - st["t"])           # random-walk step
    x, P = st["x"], st["P"] + q
    for src, z in obs.items():
        R = max(st["noise"][src], 1e-12)
        innov = z - x
        K = P / (P + R)
        x, P = x + K * innov, (1 - K) * P
        st["noise"][src] = 0.98 * st["noise"][src] + 0.02 * innov * innov
    st.update(x=x, P=P, t=now)
    _fuse[coin] = st
    return math.exp(x)


# ---------------------------------------------------------------------- copula
def copula_shift(fair_x, fair_btc_model, mid_btc, rho):
    """fair_x shifted by the BTC market's information: d = probit(market BTC price) - probit(our
    BTC fair) in standard-normal units, passed to coin X with correlation rho (Gaussian copula)."""
    from scipy.stats import norm
    def probit(p):
        return float(norm.ppf(min(1 - 1e-4, max(1e-4, p))))
    d = probit(mid_btc) - probit(fair_btc_model)
    return float(norm.cdf(probit(fair_x) + rho * d)), d
