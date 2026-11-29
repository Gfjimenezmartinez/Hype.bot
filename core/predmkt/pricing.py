"""Fair value of a binary price contract under a driftless lognormal random walk.

A "Will X be >= K at time T?" contract is a digital option. With spot S, per-second
log-variance s2 and tau seconds left, P(S_T >= K) = N((ln(S/K) - v/2) / sqrt(v)), v = s2 * tau.

Settlement on an AVERAGE instead of one print (Polymarket: Chainlink 60s TWAP; some
Hyperliquid templates average over `seconds`) has less variance: an average over the last
W seconds before expiry has v = s2 * (tau - 2W/3) when tau >= W, and roughly
s2 * tau^3 / (3 W^2) once we are inside the averaging window (the part already averaged
is approximated by the current price -- a known simplification).

Touch ("hits K at any time before T"), by the reflection principle:
P = 2 * (1 - N(|ln(K/S)| / sqrt(v))).

This is the MODEL the bots compare market prices against. Fat tails and jumps make it
too confident far from the money; the predmkt stream logs every price next to the model's
value so it can be calibrated on our own data (research/predmkt/).
"""
import math


def ncdf(x):
    return 0.5 * math.erfc(-x / math.sqrt(2.0))


def eff_var(s2, tau, twap_s=0.0):
    """Log-variance of the settlement value seen from now."""
    if tau <= 0:
        return 0.0
    w = max(0.0, float(twap_s or 0.0))
    if w <= 1.0:
        return s2 * tau
    if tau >= w:
        return s2 * (tau - 2.0 * w / 3.0)
    return s2 * tau ** 3 / (3.0 * w * w)


def prob_above(S, K, s2, tau, twap_s=0.0):
    """P(settlement value >= K). Ties resolve 'Yes'/'Up' on both venues."""
    if not (S and K and S > 0 and K > 0):
        return None
    v = eff_var(s2, tau, twap_s)
    if v <= 1e-14:
        return 1.0 if S >= K else 0.0
    return ncdf((math.log(S / K) - v / 2.0) / math.sqrt(v))


def prob_touch(S, K, s2, tau):
    """P(price touches K before expiry), not yet touched."""
    if not (S and K and S > 0 and K > 0):
        return None
    if tau <= 0:
        return 0.0
    v = s2 * tau
    if v <= 1e-14:
        return 0.0
    return min(1.0, 2.0 * (1.0 - ncdf(abs(math.log(K / S)) / math.sqrt(v))))


# ------------------------------------------------------------------ fat tails: Student-t
# Same variance as the lognormal model, Student-t shape (nu = 4, fixed before any result:
# crypto 5m-1h returns have kurtosis well above 3). Heavier tails -> far strikes and touches
# priced higher than the lognormal model, near-the-money slightly lower.
T_NU = 4.0


def _tcdf(x, nu=T_NU):
    from scipy.stats import t as student_t
    return float(student_t.cdf(x, nu))


def prob_above_t(S, K, s2, tau, twap_s=0.0, nu=T_NU):
    if not (S and K and S > 0 and K > 0):
        return None
    v = eff_var(s2, tau, twap_s)
    if v <= 1e-14:
        return 1.0 if S >= K else 0.0
    scale = math.sqrt(v * (nu - 2.0) / nu)            # t with this scale has variance v
    return _tcdf((math.log(S / K) - v / 2.0) / scale, nu)


def prob_touch_t(S, K, s2, tau, nu=T_NU):
    if not (S and K and S > 0 and K > 0):
        return None
    if tau <= 0:
        return 0.0
    v = s2 * tau
    if v <= 1e-14:
        return 0.0
    scale = math.sqrt(v * (nu - 2.0) / nu)
    return min(1.0, 2.0 * _tcdf(-abs(math.log(K / S)) / scale, nu))


# ------------------------------------------------------------------ Merton jump-diffusion
# dlnS = diffusion (variance sd2 per second) + compound Poisson jumps (rate lam per second,
# size ~ N(mu_j, sig_j^2)), martingale-compensated. Parameters from feeds.jump_params (the
# 3-sigma jump rule of Crypto.Quant.AI.Bot.Auto/51_hawkes_cascade_model.py on 1m Binance
# returns). "above": exact Poisson mixture of normals. "touch": Monte Carlo on a time grid,
# as in Crypto.Quant.AI.Bot.Auto/3_montecarlo_options_pricing.py merton_paths.
def prob_above_merton(S, K, sd2, lam, mu_j, sig_j, tau, twap_s=0.0, n_max=40):
    if not (S and K and S > 0 and K > 0):
        return None
    vd = eff_var(sd2, tau, twap_s)
    lt = lam * max(0.0, tau - (2.0 * twap_s / 3.0 if tau >= twap_s > 1 else 0.0))
    if vd <= 1e-14 and lt <= 1e-9:
        return 1.0 if S >= K else 0.0
    kappa = math.exp(mu_j + 0.5 * sig_j ** 2) - 1.0
    x0 = math.log(S / K) - vd / 2.0 - lt * kappa
    p, w = 0.0, math.exp(-lt)
    for n in range(n_max + 1):
        if n:
            w *= lt / n
        var = vd + n * sig_j ** 2
        p += w * (ncdf((x0 + n * mu_j) / math.sqrt(var)) if var > 1e-14 else (1.0 if x0 + n * mu_j >= 0 else 0.0))
        if n > lt and w < 1e-10:
            break
    return min(1.0, max(0.0, p))


_touch_cache = {}


def prob_touch_merton(S, K, sd2, lam, mu_j, sig_j, tau, n=10000, steps=100, seed=7):
    """P(path touches K before tau), Monte Carlo; cached ~1 min per (S, K, tau) bucket."""
    import numpy as np
    if not (S and K and S > 0 and K > 0) or tau <= 0:
        return None if not (S and K) else 0.0
    key = (round(math.log(K / S), 4), round(tau / 60), round(sd2, 12), round(lam, 8))
    hit = _touch_cache.get(key)
    if hit is not None:
        return hit
    rng = np.random.default_rng(seed)
    dt = tau / steps
    kappa = math.exp(mu_j + 0.5 * sig_j ** 2) - 1.0
    inc = (-0.5 * sd2 - lam * kappa) * dt + math.sqrt(sd2 * dt) * rng.standard_normal((steps, n))
    nj = rng.poisson(lam * dt, (steps, n))
    # the sum of nj N(mu_j, sig_j^2) jumps is N(nj mu_j, nj sig_j^2)
    inc += np.where(nj > 0, mu_j * nj + sig_j * np.sqrt(nj) * rng.standard_normal((steps, n)), 0.0)
    path = np.vstack([np.zeros(n), np.cumsum(inc, axis=0)])
    b = math.log(K / S)
    if b < 0:                                  # touch from above: mirror so the barrier is above
        path, b = -path, -b
    hit = path.max(axis=0) >= b
    # Brownian-bridge correction: between two grid points that are both below the barrier the
    # path still crosses with prob exp(-2 (b - x0)(b - x1) / (sd2 dt)). Without it, 200 steps
    # over a 31h market (one look per 9 min) under-stated touches by 10-30% (audit 2026-11-29).
    gap0, gap1 = b - path[:-1], b - path[1:]
    p_cross = np.where((gap0 > 0) & (gap1 > 0), np.exp(-2.0 * gap0 * gap1 / max(sd2 * dt, 1e-300)), 0.0)
    survive = np.prod(1.0 - p_cross, axis=0)
    p = float(np.where(hit, 1.0, 1.0 - survive).mean())
    if len(_touch_cache) > 5000:
        _touch_cache.clear()
    _touch_cache[key] = p
    return p
