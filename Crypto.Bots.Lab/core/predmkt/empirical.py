"""Distribution-free pricing of binary contracts (b124-b127).

Filtered historical simulation (FHS; Barone-Adesi et al. 1999, the idea behind
Crypto.Quant.AI.Bot.Auto/1_density_distribution_analysis.py): take every past return over the
contract's horizon, divide it by the volatility at its start (the std of the 60 bars before it,
no look-ahead), and use that set of standardized moves z as the distribution of the next move,
rescaled by today's volatility:  P(S_T >= K) = share of z >= ln(K/S) / (sigma_now sqrt(k)).
Touches use each past window's running maximum / minimum the same way.

EVT tails (Crypto.Quant.AI.Bot.Auto/2_extreme_value_analysis.py, peaks over threshold): beyond
the 90th / 10th percentile of z the empirical share is replaced by a Generalized Pareto fit
to the exceedances (Pickands-Balkema-de Haan), so far strikes get a smooth, fitted tail instead
of "0 of 900 samples".

Bars are sized to the horizon so a window holds many samples: <= 30 min -> 1m bars (1,000 =
16.7h), <= 6h -> 5m (3.5 days), <= 2 days -> 1h (41 days), longer -> 1d (2.7 years).
"""
import math
import time

import numpy as np

from core.predmkt import bgfit, feeds2, pricing

TAIL_Q = 0.10
VOL_BARS = 60
_cache = {}           # (coin, interval, k) -> (built_at, sample dict)


def _interval(tau):
    return "1m" if tau <= 1800 else "5m" if tau <= 6 * 3600 else "1h" if tau <= 2 * 86400 else "1d"


def _bucket(k):
    """Horizon in bars, rounded to ~10% steps so cached samples are reused as tau shrinks."""
    if k <= 10:
        return k
    return int(round(10 * 1.1 ** round(math.log(k / 10) / math.log(1.1))))


def samples(coin, tau, ttl=900):
    """{'z', 'zmax', 'zmin', 'sigma_now', 'k', 'bar_s'} or None."""
    iv = _interval(tau)
    bar_s = feeds2.IV_STEP_S.get(iv, 86400)
    k = max(1, _bucket(int(round(tau / bar_s))))
    key = (coin, iv, k)
    hit = _cache.get(key)
    if hit and time.time() - hit[0] < ttl:
        return hit[1]
    df = feeds2.klines(coin, iv, 1000, ttl=60 if iv in ("1m", "5m") else 600)
    out = None
    if df is not None and len(df) > VOL_BARS + k + 100:
        r = np.diff(np.log(df["c"].values.astype(float)))
        # de-mean: the window's own trend (a 16.7h-41d sample) is noise, and kept it shifts every
        # price toward it (a -0.005%/min drift moved a 0.63 contract to 0.56 in the unit test)
        r = r - r.mean()
        lc = np.concatenate([[0.0], np.cumsum(r)])
        n = len(lc)
        sig = np.full(n, np.nan)
        for t in range(VOL_BARS, n):
            sig[t] = r[t - VOL_BARS:t].std(ddof=0)            # returns of the 60 bars before t
        z, zmax, zmin = [], [], []
        for t in range(VOL_BARS, n - k):
            s = sig[t]
            if not s > 0:
                continue
            path = lc[t + 1:t + k + 1] - lc[t]
            d = s * math.sqrt(k)
            z.append(path[-1] / d)
            zmax.append(path.max() / d)
            zmin.append(path.min() / d)
        if len(z) >= 300:
            out = {"z": np.array(z), "zmax": np.array(zmax), "zmin": np.array(zmin),
                   "sigma_now": float(r[-VOL_BARS:].std(ddof=0)), "k": k, "bar_s": bar_s}
    _cache[key] = (time.time(), out)
    return out


_gpd_fits = {}        # (fingerprint of the sample, tail) -> (c, scale) or None


def _sig(arr):
    """Content fingerprint of a sample (an object id can be reused after a sample is rebuilt)."""
    return (len(arr), float(arr[0]), float(arr[-1]), round(float(arr.sum()), 9))


def _gpd_sf(exceed, x, key=None):
    """P(Exceedance > x) for a GPD fitted to `exceed` (location 0); None if the fit fails."""
    from scipy.stats import genpareto
    if key is not None and key in _gpd_fits:
        fit = _gpd_fits[key]
    else:
        fit = None
        if len(exceed) >= 30:
            try:
                c, _, scale = genpareto.fit(exceed, floc=0.0)
                fit = (c, scale) if scale > 0 and np.isfinite(c) else None
            except Exception:
                fit = None
        if key is not None:
            if len(_gpd_fits) > 2000:
                _gpd_fits.clear()
            _gpd_fits[key] = fit
    if fit is None:
        return None
    return float(genpareto.sf(x, fit[0], loc=0.0, scale=fit[1]))


def _share_ge(arr, x):
    return (np.count_nonzero(arr >= x) + 0.5) / (len(arr) + 1.0)


def _p_ge(arr, x, evt):
    """P(Z >= x) from the sample; with evt, both tails beyond TAIL_Q use a GPD fit."""
    if not evt:
        return _share_ge(arr, x)
    hi, lo = np.quantile(arr, 1 - TAIL_Q), np.quantile(arr, TAIL_Q)
    if x > hi:
        sf = _gpd_sf(arr[arr > hi] - hi, x - hi, (_sig(arr), "hi"))
        return TAIL_Q * sf if sf is not None else _share_ge(arr, x)
    if x < lo:
        sf = _gpd_sf(lo - arr[arr < lo], lo - x, (_sig(arr), "lo"))   # P(Z < x) = TAIL_Q * P(lo - Z > lo - x)
        return 1.0 - TAIL_Q * sf if sf is not None else _share_ge(arr, x)
    return _share_ge(arr, x)


def prob(m, fv, evt=False):
    """P(YES) for an above/updown or touch market, or None."""
    S, K, tau = fv["S"], fv["K"], fv["tau"]
    if not (S and K and tau > 0):
        return None
    iv = _interval(tau)
    k = max(1, _bucket(int(round(tau / feeds2.IV_STEP_S.get(iv, 86400)))))
    smp = bgfit.cached(("fhs", m["coin"], iv, k), 900, lambda: samples(m["coin"], tau))
    if smp is None or not smp["sigma_now"] > 0:
        return None
    scale = smp["sigma_now"] * math.sqrt(smp["k"])
    if m["kind"] == "touch":
        b = math.log(K / S) / scale
        if b >= 0:
            return min(1.0, _p_ge(smp["zmax"], b, evt))
        return min(1.0, _p_ge(-smp["zmin"], -b, evt))
    ratio = pricing.eff_var(1.0, tau, m.get("twap_s", 0.0)) / tau          # averaging settles: less variance
    x = math.log(K / S) / (scale * math.sqrt(max(ratio, 1e-6)))
    return _p_ge(smp["z"], x, evt)
