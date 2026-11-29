"""Hawkes process with an exponential kernel -- adapted from Crypto.Quant.AI.Bot.Auto/
51_hawkes_cascade_model.py (Ozaki 1979 recursive likelihood; read, not modified).

lambda(t) = mu + alpha * sum_{t_i < t} exp(-beta (t - t_i)). Stationary iff alpha < beta.
Expected intensity from now relaxes to the stationary mean m = mu / (1 - alpha/beta) at rate
beta - alpha; integrated_intensity() is the expected number of events in the next tau.
"""
import math

import numpy as np
from scipy.optimize import minimize

MIN_EVENTS_TO_FIT = 8


def _nll(params, t, T):
    mu, alpha, beta = params
    if mu <= 0 or alpha < 0 or beta <= 0:
        return 1e10
    n = len(t)
    A = np.zeros(n)
    for i in range(1, n):
        A[i] = math.exp(-beta * (t[i] - t[i - 1])) * (A[i - 1] + 1.0)
    lam = mu + alpha * A
    if np.any(lam <= 0):
        return 1e10
    return -(np.sum(np.log(lam)) - (mu * T + (alpha / beta) * np.sum(1.0 - np.exp(-beta * (T - t)))))


def fit_hawkes(t, T):
    t = np.asarray(t, float)
    n = len(t)
    if n < MIN_EVENTS_TO_FIT:
        return None
    gap = T / n
    res = minimize(_nll, [n / T * 0.5, 0.3 / gap, 1.0 / gap], args=(t, T), method="L-BFGS-B",
                   bounds=[(1e-6, 10.0 / gap), (0.0, 50.0), (1e-6, 50.0 / gap)])
    if not res.success:
        return None
    mu, alpha, beta = (float(x) for x in res.x)
    return {"mu": mu, "alpha": alpha, "beta": beta}


def intensity_now(fit, t, t_now):
    past = t[t < t_now]
    if not len(past):
        return fit["mu"]
    return fit["mu"] + fit["alpha"] * float(np.sum(np.exp(-fit["beta"] * (t_now - past))))


def integrated_intensity(mu, branching, decay, lam0, tau):
    """E[number of events in (0, tau)] given intensity lam0 now (all rates per second): the
    expected intensity relaxes to m = mu / (1 - branching) at rate `decay` = beta - alpha."""
    m = mu / max(1e-9, 1.0 - branching)
    if decay * tau < 1e-9:
        return lam0 * tau
    return m * tau + (lam0 - m) * (1.0 - math.exp(-decay * tau)) / decay
