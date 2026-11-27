"""Hidden-drift filter with self-shrinkage -- a self-contained port of the
parent's 20_adaptive_forecast.adaptive_forecast_v2 (2026-11-26). The lab never
imports the parent, so the math is copied here.

    z_t = r_t / sigma_{t-1}              (causal EWMA vol, lambda 0.94)
    z_t = mu_t + eps_t,   eps ~ N(0,1)
    mu_t = phi*mu_{t-1} + eta_t,  eta ~ N(0,q)     (phi, q by Huber-robust MLE)
    plus an RLS AR(1) on z (forgetting 0.99)

The raw H-day forecast is regressed on its own realised H-day returns over
the window and shrunk by positive-part James-Stein: beta = b*max(0, 1-1/t^2).
beta > 0 means "this coin's drift forecast has had real skill in-window".
"""
import numpy as np

PHI_GRID = np.array([0.80, 0.90, 0.95, 0.98, 0.99])
Q_GRID = np.array([1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2])
HUBER_C = 3.0
RLS_LAMBDA = 0.99
BURN = 20


def ewma_sigma(r, lam=0.94, init=20):
    v = max(float(np.var(r[:init])) if len(r) >= init else float(np.var(r)), 1e-10)
    sig = np.empty(len(r))
    for t, x in enumerate(r):
        v = lam * v + (1 - lam) * x * x
        sig[t] = np.sqrt(v)
    return sig


def drift_filter(z, phi, q, huber_c=HUBER_C, burn=BURN):
    phi = np.asarray(phi, float); q = np.asarray(q, float)
    m = np.zeros(np.broadcast(phi, q).shape)
    P = q / (1 - phi ** 2)
    T = len(z)
    ms = np.empty((T,) + m.shape); Ps = np.empty_like(ms)
    nll = np.zeros(m.shape)
    for t in range(T):
        mp = phi * m
        Pp = phi * phi * P + q
        S = Pp + 1.0
        nu = z[t] - mp
        u = nu / np.sqrt(S)
        au = np.abs(u)
        if t >= burn:
            rho = np.where(au <= huber_c, 0.5 * u * u, huber_c * au - 0.5 * huber_c ** 2)
            nll += 0.5 * np.log(S) + rho
        K = Pp / S
        m = mp + K * np.clip(nu, -huber_c * np.sqrt(S), huber_c * np.sqrt(S))
        P = (1 - K) * Pp
        ms[t], Ps[t] = m, P
    return ms, Ps, nll


def rls_ar1(z, lam=RLS_LAMBDA, huber_c=HUBER_C):
    th, Pr = 0.0, 100.0
    thetas = np.zeros(len(z))
    for t in range(1, len(z)):
        x = z[t - 1]
        e = float(np.clip(z[t] - th * x, -huber_c, huber_c))
        k = Pr * x / (lam + x * Pr * x)
        th = float(np.clip(th + k * e, -0.5, 0.5))
        Pr = (Pr - k * x * Pr) / lam
        thetas[t] = th
    return thetas


def forecast(close, horizon=5):
    """close: 1-D array of daily closes (oldest first, closed bars only).
    Returns dict(fc, raw_fc, beta, t_stat, phi, q): fc is the shrunk H-day
    log-return forecast (0.0 when beta is 0)."""
    lp = np.log(np.asarray(close, float))
    r = np.diff(lp)
    n = len(r)
    if n < BURN + horizon + 10:
        raise ValueError("drift.forecast: too little history")
    sig = ewma_sigma(r)
    sig_prev = np.r_[sig[0], sig[:-1]]
    z = r / sig_prev
    PHI, QG = np.meshgrid(PHI_GRID, Q_GRID, indexing="ij")
    *_, nll = drift_filter(z, PHI, QG)
    i, j = np.unravel_index(np.argmin(nll), nll.shape)
    phi, q = float(PHI[i, j]), float(QG[i, j])
    m, P, _ = drift_filter(z, phi, q)
    thetas = rls_ar1(z)
    hs = np.arange(1, horizon + 1)
    th_sum = np.array([np.sum(th ** hs) for th in thetas])
    raw = sig * (m * float(np.sum(phi ** hs)) + z * th_sum)
    cum = np.r_[0.0, np.cumsum(r)]
    idx = np.arange(BURN, n - horizon)
    beta = b_ols = t_stat = 0.0
    if len(idx) >= 30:
        scale = sig[idx] * np.sqrt(horizon)
        fz = raw[idx] / scale
        yz = (cum[idx + 1 + horizon] - cum[idx + 1]) / scale
        sxx = float(fz @ fz)
        if sxx > 1e-12:
            b_ols = float(fz @ yz) / sxx
            resid = yz - b_ols * fz
            se = np.sqrt(horizon * float(resid @ resid) / max(len(idx) - 1, 1) / sxx)
            t_stat = b_ols / se if se > 0 else 0.0
            beta = float(np.clip(b_ols * max(0.0, 1 - 1 / max(t_stat ** 2, 1e-12)), 0.0, 1.0))
    fc_daily = beta * sig[-1] * (m[-1] * phi ** hs + z[-1] * thetas[-1] ** hs)
    return {"fc": float(np.sum(fc_daily)), "raw_fc": float(raw[-1]), "beta": beta, "t_stat": float(t_stat),
            "phi": phi, "q": q}
