"""Optimal position control, ported from the parent repo's 21_optimal_control.py
(+ the Kalman trend state from 20_adaptive_forecast.py), same math:

  Plant   x = [position_frac, forecast_return, log_vol], u = position change
          x(k+1) = A x(k) + B u(k),  A = diag-ish(1, alpha_fc, alpha_vol)
          alpha_fc / alpha_vol fitted per coin by AR(1) least squares (fit_ar1).
  Cost    J = sum q (position - beta*forecast)^2 + q_vol vol^2 + r u^2
          beta calibrated so a 1-std Kalman trend maps to a 0.6 position.
  Gains   LQR (discrete Riccati), RSLQR (rho = 0.5, robustness recovery),
          H-infinity (gamma = 2, worst-case disturbance), each solved per coin.
  Pull    u = -K x at x = [0, mean 10d return, log 20d vol] -- exactly the
          parent planner's live call (get_optimal_position).

How the parent used it: leverage *= 0.7 + 0.3*tanh(200*|pull|). That only
ever TRIMS, ignores the controller's direction -- and saturates at 1.0 (see
PULL_SCALE), so in practice it never changed a size.
How the lab uses it ("agree" rule from the parent's controller_study Test C):
          mult = 1 + 0.5*tanh(3.5 * pull * side)      in [0.5, 1.5]
the main book risks MORE when the controller's pull agrees with the trade and
LESS when it disagrees. Pulls from all three controllers are logged; the
median drives sizing (an ensemble, so no per-regime selection to overfit).
Shadow books stay flat-sized, so main vs shadow -- and the logged multiplier
on every shadow trade -- measure whether control adds value.
"""
import math

import numpy as np
from scipy import linalg

from . import hl

# Parent scale is 200, but real pulls are 0.04-1.4 (checked 2026-11-25 against the
# parent's own get_optimal_position: BTC -0.22879, identical to this port), so
# tanh(200*|pull|) = 1.0000 on every coin -- the parent's live modulator never
# changes a size. Lab scale from data: median |pull| over the 25 most liquid
# perps was ~0.15, so atanh(0.5)/0.15 ~= 3.5 puts a typical pull halfway to the
# 0.5x/1.5x limits.
PULL_SCALE = 3.5
PARENT_PULL_SCALE = 200.0
_cache = {}


def fit_ar1(series, default=0.9, lo=0.0, hi=0.99):
    x = np.asarray(series, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) < 30:
        return default
    a, *_ = np.linalg.lstsq(x[:-1].reshape(-1, 1), x[1:], rcond=None)
    return float(np.clip(a[0], lo, hi))


def calibrate_beta_track(trend, target_position_ref=0.6):
    s = float(np.std(trend))
    return 500.0 if s < 1e-10 else float(target_position_ref / s)


def kalman_trend(log_price, returns, alpha_trend=0.98, alpha_vol=0.95):
    """Trend state of the parent's 3-state Kalman filter (fit_state_space +
    kalman_observer): x = [log_price, trend, log_vol], observe log_price."""
    v = max(float(np.var(returns)), 1e-10)
    A = np.array([[1.0, 1.0, 0.0], [0.0, alpha_trend, 0.0], [0.0, 0.0, alpha_vol]])
    C = np.array([[1.0, 0.0, 0.0]])
    Q, R = np.diag([v * 0.005, v * 0.000025, v * 2.5]), np.array([[v]])
    y = np.asarray(log_price, dtype=float)
    x = np.array([y[0], 0.0, math.log(max(float(np.std(returns)), 1e-4))])
    P = np.eye(3) * 0.1
    out = np.zeros(len(y))
    for k in range(len(y) - 1):
        xp, Pp = A @ x, A @ P @ A.T + Q
        S = C @ Pp @ C.T + R
        K = Pp @ C.T @ np.linalg.inv(S)
        x = xp + (K @ (y[k + 1] - C @ xp)).flatten()
        P = (np.eye(3) - K @ C) @ Pp
        out[k + 1] = x[1]
    return out


def ewma_vol(returns, lam=0.94):
    r = np.asarray(returns, dtype=float)
    v = np.empty(len(r))
    v[0] = r[:20].var() if len(r) > 1 else 1e-4
    for i in range(1, len(r)):
        v[i] = lam * v[i - 1] + (1 - lam) * r[i - 1] ** 2
    return np.sqrt(np.maximum(v, 1e-12))


def plant(alpha_fc, alpha_vol):
    A = np.array([[1.0, 0.0, 0.0], [0.0, alpha_fc, 0.0], [0.0, 0.0, alpha_vol]])
    B = np.array([[1.0], [0.0], [0.0]])
    return A, B


def cost(beta, q_track=1.0, q_vol=0.01, r_trade=5.0):
    Q = np.zeros((3, 3))
    Q[0, 0] = q_track
    Q[0, 1] = Q[1, 0] = -q_track * beta
    Q[1, 1] = q_track * beta ** 2
    Q[2, 2] = q_vol
    return Q, np.array([[r_trade]])


def solve_lqr(A, B, Q, R):
    P = linalg.solve_discrete_are(A, B, Q, R)
    return np.linalg.inv(R + B.T @ P @ B) @ (B.T @ P @ A)


def solve_rslqr(A, B, Q, R, rho=0.5):
    return solve_lqr(A, B, Q, R / max(rho, 1e-6))


def solve_hinf(A, B, Q, R, gamma=2.0):
    n = A.shape[0]
    Bt = np.hstack([B, np.eye(n) * 0.01])
    Rt = np.block([[R, np.zeros((R.shape[0], n))], [np.zeros((n, R.shape[1])), -gamma ** 2 * np.eye(n)]])
    try:
        P = linalg.solve_discrete_are(A, Bt, Q, Rt)
        return (np.linalg.inv(Rt + Bt.T @ P @ Bt) @ (Bt.T @ P @ A))[:B.shape[1], :]
    except Exception:
        return solve_lqr(A, B, Q, R * 3)     # parent's fallback: conservative LQR


def pulls_from_closes(closes):
    """{lqr, rslqr, hinf, median} pulls from daily closes (pure, testable)."""
    c = np.asarray(closes, dtype=float)
    lp = np.log(c)
    r = np.diff(lp)
    if len(r) < 60:
        return None
    trend = kalman_trend(lp, r)
    vol = ewma_vol(r)
    A, B = plant(fit_ar1(trend), fit_ar1(np.log(np.maximum(vol, 1e-6))))
    Q, R = cost(calibrate_beta_track(trend))
    vol20 = float(np.std(r[-20:], ddof=1))
    state = np.array([0.0, float(np.mean(r[-10:])), math.log(max(vol20, 1e-6))])
    out = {}
    for name, K in (("lqr", solve_lqr(A, B, Q, R)), ("rslqr", solve_rslqr(A, B, Q, R)), ("hinf", solve_hinf(A, B, Q, R))):
        out[name] = float(np.clip((-K @ state).item(), -2.0, 2.0))
    out["median"] = float(np.median([out["lqr"], out["rslqr"], out["hinf"]]))
    return out


def agree_mult(pull, side):
    return 1.0 + 0.5 * math.tanh(PULL_SCALE * pull * side)


def trim_mult(pull):
    """The parent's live modulator, unchanged (logged for comparison only)."""
    return 0.7 + 0.3 * math.tanh(PARENT_PULL_SCALE * abs(pull))


def evaluate(coin, side, now):
    """Controller output for a trade: dict with pulls and both multipliers.
    Cached per coin per UTC day (it runs on daily bars). Fails open to 1.0."""
    key = (coin, now.strftime("%Y-%m-%d"))
    if key not in _cache:
        try:
            df = hl.candles(coin, "1d", 300)
            _cache[key] = pulls_from_closes(df["c"].values) if len(df) >= 61 else None
        except Exception:
            _cache[key] = None
    p = _cache[key]
    if p is None:
        return {"ctrl_mult": 1.0, "ctrl_ok": 0.0}
    return {"ctrl_pull": round(p["median"], 6), "ctrl_pull_lqr": round(p["lqr"], 6),
            "ctrl_pull_rslqr": round(p["rslqr"], 6), "ctrl_pull_hinf": round(p["hinf"], 6),
            "ctrl_mult": round(agree_mult(p["median"], side), 4), "ctrl_mult_trim": round(trim_mult(p["median"]), 4),
            "ctrl_ok": 1.0}
