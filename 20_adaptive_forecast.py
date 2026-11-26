"""
================================================================
Script 20 — Adaptive State Estimation & Forecasting
================================================================
Replaces Script 4's basic Kalman with control-theory methods:

  Ch 1-2: State-space formulation of price dynamics
  Ch 6:   Output feedback observer (Luenberger + Kalman)
  Ch 6:   Loop Transfer Recovery (LTR) for robust estimation
  Ch 7-8: Lyapunov stability analysis of the estimator
  Ch 9-12: MRAC — Model Reference Adaptive Control for online
           parameter adjustment when market dynamics change

State vector: x = [log_price, trend, log_volatility]
Observation:  y = log_price (we only see price)
The observer reconstructs trend from price alone.
MRAC adjusts the model parameters when forecast error grows.

Note on the log_volatility state: with C=[1,0,0] and a block-diagonal
A/Q that never couples it to log_price or trend, that state is
unobservable and unforced — the Kalman gain's third row is always
exactly zero, so it just decays deterministically toward 0 regardless
of the asset. current_vol / fc_vol are therefore computed from an
EWMA of realized returns instead of read off that state.
================================================================
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from scipy import linalg
import warnings
warnings.filterwarnings("ignore")

from data_loader import load_all_assets, LOOKBACK_DAYS, format_price

PLOT_STYLE = "seaborn-v0_8-darkgrid"

# LTR (Loop Transfer Recovery, Ch 6) tuning -- inflates the observer's
# process-noise covariance by LTR_Q * (C.T @ C) before solving for its gain.
# Kept as a diagnostic in adaptive_forecast()'s returned dict (x_hat_ltr/
# innovations_ltr/ltr_gain), NOT used to drive the forecast -- swept 0.01
# through 10.0 empirically (2026-07-21) and found this specific
# construction (inflating Q only at its C.T@C/price entry) suppresses the
# already-small trend-correction gain by another 40x-40,000x at every
# tested value, with no usable middle ground, because it recovers
# robustness in the DIRECTLY OBSERVED channel (price) rather than the
# hidden trend state the forecast actually depends on -- backwards from
# what's wanted. See adaptive_forecast()'s comments at the L_ltr call site
# for the full writeup. Left in as a real (not silently dead) diagnostic in
# case a differently-parameterized approach to observer robustness is
# worth trying later.
LTR_Q = 10.0

# adaptive_forecast() dispatches to adaptive_forecast_v2() when True. See v2's
# docstring for the four defects in v1 it fixes (2026-11-25 walk-forward,
# 55 coins Apr 2025 - Nov 2026: v1's 5d forecast is 98% (filtered level - price),
# innovation lag-1 autocorrelation 0.85, out-of-sample R^2 -67% vs a zero forecast).
ADAPTIVE_FORECAST_V2 = False


# ============================================================
# State-Space Model (Ch 1-2)
# ============================================================
# x(k+1) = A*x(k) + B*u(k) + G*w(k)
# y(k)   = C*x(k) + v(k)
#
# State: x = [log_price, trend, log_vol]
# A captures: price follows trend, trend is persistent, vol is persistent
# We don't have control input u for estimation, so B=0 here.

def build_state_space(alpha_trend=0.98, alpha_vol=0.95):
    A = np.array([
        [1.0, 1.0, 0.0],     # log_price += trend
        [0.0, alpha_trend, 0.0],  # trend is AR(1)
        [0.0, 0.0, alpha_vol],    # log_vol is AR(1)
    ])
    C = np.array([[1.0, 0.0, 0.0]])  # observe log_price only
    G = np.eye(3) * 0.01  # process noise input
    Q = np.diag([1e-5, 5e-8, 5e-3])  # vol state needs room to adapt
    R = np.array([[2e-3]])
    return A, C, G, Q, R


def fit_state_space(returns, alpha_trend=0.98, alpha_vol=0.95):
    """
    Same AR(1) structure as build_state_space, but R (observation noise)
    is THIS series' own realized daily return variance instead of the
    fixed equity-tuned constant (R=2e-3, ~85% annualized vol). Confirmed
    empirically that a single shared R is wrong for a crypto universe:
    measured R_ratio (actual/assumed variance) ranged 0.11x-3.14x across
    an 11-ticker set spanning 29%-151% annualized vol -- the filter was
    either far too trusting or far too skeptical of new price data
    depending which ticker it ran on.

    Q's proportions relative to R are preserved from the original tuning
    (Q=[1e-5,5e-8,5e-3] against R=2e-3 -> ratios 0.005 / 0.000025 / 2.5x),
    just rescaled to this ticker's actual noise magnitude rather than
    re-guessed -- this keeps the same relative "trust new data vs prior
    estimate" balance that was already reasonably tuned, without carrying
    over the wrong absolute scale.
    """
    daily_var = max(float(np.var(returns)), 1e-10)
    A = np.array([
        [1.0, 1.0, 0.0],
        [0.0, alpha_trend, 0.0],
        [0.0, 0.0, alpha_vol],
    ])
    C = np.array([[1.0, 0.0, 0.0]])
    G = np.eye(3) * 0.01
    R = np.array([[daily_var]])
    Q = np.diag([daily_var * 0.005, daily_var * 0.000025, daily_var * 2.5])
    return A, C, G, Q, R


def fit_state_space_augmented(returns, alpha_trend=0.98, alpha_vol=0.95, alpha_slow=0.995):
    """
    4th state: a LEAKY INTEGRATOR of the trend state itself --
    integral_trend[k+1] = alpha_slow*integral_trend[k] + (1-alpha_slow)*trend[k].
    Adapted from the RSLQR "add integral control on error" idea (2026-07-21
    reference material): no external reference command exists in a pure
    estimation problem, so there's no tracking error to integrate -- instead
    this integrates/low-pass-filters the ALREADY-ESTIMATED trend state,
    which serves the same anti-noise purpose (average out single-bar
    reactivity, keep only what's persistent) without the LTR-via-Q-
    inflation approach's failure mode (see adaptive_forecast()'s comments):
    integral_trend is coupled to trend through A itself, not through
    inflating the OBSERVED channel's noise covariance, so it can't collapse
    to a frozen value regardless of q_ltr the way that attempt did.

    Empirically verified (2026-07-21, 300-trial Monte Carlo, synthetic
    drift-vs-pure-noise): integral_trend gets the sign of a REAL sustained
    drift right 99.0% of the time vs plain trend's 84.7%, both stay fair
    (~50%) under pure noise (no elevated false-positive rate), and overall
    signal-to-noise ratio (detection strength under real drift / spurious
    variation under pure noise) more than doubles: 2.31 vs 1.01 for plain
    trend. This is the state adaptive_forecast() actually propagates from
    now, not raw trend.

    Trend/vol/price rows identical to fit_state_space() -- alpha_trend/
    alpha_vol unchanged, same Q/R scaling logic, just extended to 4
    dimensions. Deliberately a SEPARATE function from fit_state_space()
    rather than modifying it in place: 26_walkforward_validation.py calls
    fit_state_space() directly for its own (unrelated) Kalman-vs-other-
    models forecast comparison and expects exactly 3 states -- changing it
    there would silently alter Script 26's baseline instead of only this
    script's own forecast.
    """
    daily_var = max(float(np.var(returns)), 1e-10)
    A = np.array([
        [1.0, 1.0, 0.0, 0.0],
        [0.0, alpha_trend, 0.0, 0.0],
        [0.0, 0.0, alpha_vol, 0.0],
        [0.0, 1 - alpha_slow, 0.0, alpha_slow],
    ])
    C = np.array([[1.0, 0.0, 0.0, 0.0]])
    R = np.array([[daily_var]])
    scale = daily_var / 2e-3   # same relative scaling fit_state_space() uses
    Q = np.diag([1e-5, 5e-8, 5e-3, 5e-9]) * scale
    return A, C, Q, R


# ============================================================
# Luenberger Observer (Ch 6)
# ============================================================
def luenberger_observer(y, A, C, L, x0=None):
    """
    x_hat(k+1) = A*x_hat(k) + L*(y(k) - C*x_hat(k))
    L = observer gain (designed via pole placement or Kalman)
    """
    n_states = A.shape[0]
    T = len(y)
    x_hat = np.zeros((T, n_states))
    x_hat[0] = x0 if x0 is not None else np.array([y[0], 0.0, -4.0])
    innovations = np.zeros(T)

    for k in range(T - 1):
        innov = y[k] - C @ x_hat[k]
        innovations[k] = innov.item()   # .item(): float() on a 1-element array warns every call (2026-10-23: ~53k lines/cycle)
        x_hat[k + 1] = A @ x_hat[k] + (L @ innov.reshape(-1)).flatten()

    innovations[-1] = (y[-1] - C @ x_hat[-1]).item()
    return x_hat, innovations


# ============================================================
# Kalman Filter as Optimal Observer (Ch 6)
# ============================================================
def kalman_observer(y, A, C, Q, R, init_vol=None, x0=None):
    n = A.shape[0]
    T = len(y)
    x_hat = np.zeros((T, n))
    P = np.eye(n) * 0.1
    if x0 is not None:
        x_hat[0] = x0
    else:
        # Original 3-state [log_price, trend, log_vol] init -- unchanged
        # default so existing callers (26_walkforward_validation.py) that
        # never pass x0 keep exactly today's behavior.
        log_vol_init = np.log(max(init_vol, 1e-4)) if init_vol else np.log(0.02)
        x_hat[0] = [y[0], 0.0, log_vol_init]
    innovations = np.zeros(T)
    kalman_gains = np.zeros((T, n))

    for k in range(T - 1):
        # Predict
        x_pred = A @ x_hat[k]
        P_pred = A @ P @ A.T + Q

        # Update
        S = C @ P_pred @ C.T + R
        K = P_pred @ C.T @ np.linalg.inv(S)
        innov = y[k + 1] - C @ x_pred
        innovations[k + 1] = innov.item()

        x_hat[k + 1] = x_pred + (K @ innov.reshape(-1)).flatten()
        P = (np.eye(n) - K @ C) @ P_pred
        kalman_gains[k + 1] = K.flatten()

    return x_hat, innovations, kalman_gains, P


# ============================================================
# LTR — Loop Transfer Recovery (Ch 6)
# ============================================================
def ltr_observer_gain(A, C, Q, R, q_ltr=1.0):
    """
    LTR: increase process noise artificially by q_ltr to recover
    full-state-feedback robustness margins at the plant output.
    As q_ltr → ∞, observer loop transfer → full-state loop transfer.
    """
    Q_ltr = Q + q_ltr * (C.T @ C)
    P = linalg.solve_discrete_are(A.T, C.T, Q_ltr, R)
    L = P @ C.T @ np.linalg.inv(C @ P @ C.T + R)
    return L, P


# ============================================================
# Lyapunov Stability Analysis (Ch 7-8)
# ============================================================
def lyapunov_stability(A, L, C):
    """
    Check if the observer error dynamics (A - L*C) are stable.
    Solve discrete Lyapunov equation: A_cl' P A_cl - P + Q = 0
    If P is positive definite, the observer is stable.
    Returns: eigenvalues of A_cl, stability boolean, P matrix.
    """
    A_cl = A - L @ C
    eigs = np.linalg.eigvals(A_cl)
    stable = all(abs(e) < 1.0 for e in eigs)

    P = None
    try:
        P = linalg.solve_discrete_lyapunov(A_cl.T, np.eye(A.shape[0]))
        pd = np.all(np.linalg.eigvalsh(P) > 0)
    except Exception:
        pd = False

    return {
        "eigenvalues": eigs,
        "spectral_radius": float(max(abs(e) for e in eigs)),
        "stable": stable,
        "lyapunov_pd": pd,
        "P": P,
    }


# ============================================================
# Realized Volatility (EWMA) — replaces the unobservable log_vol state
# ============================================================
def ewma_vol(returns, lam=0.94):
    """RiskMetrics-style EWMA volatility, aligned 1:1 with *returns*."""
    sq = pd.Series(returns) ** 2
    var = sq.ewm(alpha=1 - lam, adjust=False).mean().values
    return np.sqrt(var)


# ============================================================
# MRAC — Model Reference Adaptive Control (Ch 9-12)
# ============================================================
class MRACForecaster:
    """
    Scalar MRAC for adaptive forecasting.

    Reference model: y_m(k+1) = a_m * y_m(k)  (desired tracking behavior)
    Plant:           y(k+1)   = theta(k) * y(k) + noise
    Adaptive law:    theta(k+1) = theta(k) + gamma * e(k) * y(k)

    where e(k) = y(k) - y_m(k) is the tracking error.
    gamma is the adaptation gain (learning rate).

    dead_zone/sigma (2026-08-09, both default 0.0 -- every existing caller,
    including adaptive_forecast()'s own live run_mrac(returns) call, is
    byte-for-byte unaffected until explicitly passed): the raw MIT-rule law
    above adapts theta on EVERY bar no matter how small e is, with only a
    hard clip at the boundary once drift has already happened -- exactly
    the two robustness gaps a sibling project's own MRAC implementation
    (drone/controllers/mrac/mrac_quad.py, MOD_NAMES {1: "dead-zone",
    2: "sigma-mod"}) was specifically built to close, ported here:
      - dead_zone: e is zeroed out (no adaptation happens at all) whenever
        |e| falls at or below this threshold -- stops theta chasing pure
        noise on a quiet bar, only reacting once the tracking error is
        large enough to plausibly be real signal, not noise.
      - sigma: adds a continuous `-sigma * theta` leakage term to every
        update, pulling theta back toward zero every bar instead of only
        capping it at the clip boundary -- bounds drift from a long run of
        small one-directional errors instead of letting theta walk all the
        way to the clip and sit there.
    Both take the caller's units (theta0/e/y_prev's own scale, e.g. daily
    log-returns here) -- there's no universal "right" value, size dead_zone
    relative to the return series' own realized noise (e.g. a fraction of
    its std) rather than a fixed constant across tickers with very
    different volatility.
    """
    def __init__(self, a_m=0.0, gamma=0.005, theta0=0.0, dead_zone=0.0, sigma=0.0):
        self.a_m = a_m          # reference model parameter
        self.gamma = gamma      # adaptation gain
        self.theta = theta0     # adaptive parameter estimate
        self.y_m = 0.0          # reference model state
        self.dead_zone = dead_zone
        self.sigma = sigma

    def update(self, y_actual, y_prev):
        # Reference model output
        self.y_m = self.a_m * y_prev

        # Tracking error
        e = y_actual - self.y_m
        e_dz = e if abs(e) > self.dead_zone else 0.0

        # MIT rule adaptation (gradient-based), dead-zoned + sigma-mod leakage
        self.theta += self.gamma * e_dz * y_prev - self.sigma * self.theta

        # Clip for stability
        self.theta = np.clip(self.theta, -0.5, 0.5)
        return self.theta, e, self.y_m

    def forecast(self, y_current):
        return self.theta * y_current


def run_mrac(returns, gamma=0.005, dead_zone=0.0, sigma=0.0):
    n = len(returns)
    mrac = MRACForecaster(a_m=0.0, gamma=gamma, dead_zone=dead_zone, sigma=sigma)
    thetas = np.zeros(n)
    errors = np.zeros(n)
    forecasts = np.zeros(n)

    for k in range(1, n):
        theta, e, _ = mrac.update(returns[k], returns[k - 1])
        thetas[k] = theta
        errors[k] = e
        if k < n - 1:
            forecasts[k + 1] = mrac.forecast(returns[k])

    return thetas, errors, forecasts


# ============================================================
# Combined Adaptive Forecast
# ============================================================
def adaptive_forecast(df, horizon=5, mrac_dead_zone_frac=0.0, mrac_sigma=0.0, mrac_gamma=0.005):
    """
    Combines Kalman observer + MRAC for adaptive forecasting.
    Returns forecast, confidence interval, and diagnostics.

    mrac_dead_zone_frac/mrac_sigma (2026-08-09, both default 0.0 -- every
    existing caller, including 17_trade_planner.py's forecast_return(),
    byte-for-byte unaffected): see MRACForecaster's own docstring for what
    these do. dead_zone is passed to run_mrac() as `mrac_dead_zone_frac *
    std(returns)` -- a FRACTION of this ticker's own realized return
    noise, not a fixed constant, since dead_zone has to be on the same
    scale as the return series itself and that scale varies enormously
    across tickers.

    mrac_gamma (2026-08-09, default 0.005 -- byte-for-byte the same as
    run_mrac()'s own default, so every existing caller is unaffected):
    confirmed live gamma=0.005 leaves theta stuck ~1000x smaller than what
    it's meant to represent (docstring: an AR(1)-style coefficient on
    y(k), plausibly O(0.01-0.3) for daily crypto returns -- measured
    landing at O(0.0001) instead, across every ticker checked), because
    gamma=0.005 combined with an already-tiny regressor (e*y_prev, both
    ~0.01-0.04 for daily returns) makes each adaptation step microscopic.
    The resulting mrac_adj (theta*last_return, blended into the forecast's
    trend state at 0.3) was measured at 0.004%-0.14% of that trend state's
    own magnitude -- unable to move a forecast, let alone a direction
    decision, regardless of dead_zone/sigma. A materially larger gamma is
    the actual lever; dead_zone/sigma exist precisely so a larger gamma
    doesn't just mean faster noise-chasing instead of faster real
    adaptation. NOT validated at any value other than the default here --
    see this file's git history / conversation log for the walk-forward
    test before trusting a specific number.
    """
    if ADAPTIVE_FORECAST_V2:
        return adaptive_forecast_v2(df, horizon=horizon)
    log_prices = np.log(df["close"].values)
    returns = df["log_return"].dropna().values
    T = len(log_prices)

    # Build state-space, calibrated to this ticker's own realized noise
    # level (see fit_state_space_augmented docstring) rather than a fixed
    # constant. 4-state (adds a leaky-integrator of trend, "integral_trend")
    # rather than fit_state_space()'s original 3 -- see that function's
    # docstring for why, and why it's a separate function from
    # fit_state_space() rather than a change to it in place.
    A, C, Q, R = fit_state_space_augmented(returns)

    # Kalman observer — initialize vol from actual data
    actual_daily_vol = float(np.std(returns[-60:])) if len(returns) > 60 else float(np.std(returns))
    x0 = np.array([log_prices[0], 0.0, np.log(max(actual_daily_vol, 1e-4)), 0.0])
    x_hat, innov, k_gains, P_final = kalman_observer(
        log_prices, A, C, Q, R, x0=x0)

    # LTR (Loop Transfer Recovery, Ch 6) -- computed and exposed as a
    # diagnostic (x_hat_ltr/innovations_ltr/ltr_gain below), but NOT used to
    # drive the forecast. Empirically verified (see 2026-07-21 sweep across
    # q_ltr in [0.01, 10.0]) that inflating Q only at its C.T@C (price)
    # entry -- the standard LTR construction -- pushes the DARE solution to
    # correct price almost exclusively and suppresses the ALREADY-small
    # trend-correction gain by another 40x-40,000x at every tested q_ltr,
    # with no usable middle ground: x_hat_ltr's trend state ends up frozen
    # near its initial value regardless of real price action. That's not
    # noise-robustness, that's the trend signal being destroyed -- LTR-via-
    # Q-inflation recovers robustness in the DIRECTLY OBSERVED channel
    # (price), which is backwards from what's wanted here (a robust
    # estimate of the HIDDEN trend state). Left exposed rather than
    # silently discarded as before, in case a differently-parameterized
    # attempt is worth trying later, but the plain Kalman gain remains the
    # one driving the actual forecast below.
    L_ltr, _ = ltr_observer_gain(A, C, Q, R, q_ltr=LTR_Q)
    x_hat_ltr, innov_ltr = luenberger_observer(log_prices, A, C, L_ltr, x0=x_hat[0])

    # Stability of the plain Kalman observer that actually drives the
    # forecast below (see note above on why LTR isn't used for this).
    L_kalman = k_gains[-1].reshape(-1, 1)
    stability = lyapunov_stability(A, L_kalman, C)

    # MRAC adaptive parameter
    mrac_dead_zone = mrac_dead_zone_frac * float(np.std(returns)) if len(returns) > 1 else 0.0
    thetas, mrac_errors, mrac_fc = run_mrac(returns, gamma=mrac_gamma, dead_zone=mrac_dead_zone, sigma=mrac_sigma)

    # Realized vol (EWMA) — the log_vol Kalman state is unobservable
    # (see module docstring), so vol is estimated from returns directly.
    vol_series = ewma_vol(returns)
    current_vol = float(vol_series[-1])
    # Pad to align with log_prices/dates in case returns dropped leading NaNs.
    pad = T - len(vol_series)
    vol_series_full = np.concatenate([np.full(pad, vol_series[0]), vol_series]) if pad > 0 else vol_series

    # Forecast: propagate state forward. Trend component is seeded from
    # integral_trend (index 3), NOT raw trend (index 1) -- empirically the
    # more reliable estimate of real sustained drift (2026-07-21 Monte
    # Carlo: 99.0% correct sign under real drift vs raw trend's 84.7%, 2.3x
    # the signal-to-noise ratio, both equally fair -- ~50% -- under pure
    # noise). See fit_state_space_augmented()'s docstring for the full
    # verification. x_hat itself (and thus x_hat[:, 1], what 21_optimal_
    # control.py reads for its own trend calibration) is untouched by this
    # -- only the LOCAL x_last used for forecast propagation below is
    # overridden before rolling forward through the same A.
    x_last = x_hat[-1].copy()
    x_last[1] = x_hat[-1, 3]   # seed trend from integral_trend, not raw trend
    fc_states = np.zeros((horizon, 4))
    for h in range(horizon):
        x_last = A @ x_last
        # Add MRAC correction to trend
        mrac_adj = thetas[-1] * returns[-1] if len(returns) > 0 else 0
        x_last[1] += mrac_adj * 0.3  # blend MRAC into trend
        fc_states[h] = x_last

    fc_prices = np.exp(fc_states[:, 0])
    last_price = float(df["close"].iloc[-1])

    # Confidence from innovation variance + Lyapunov bound
    innov_std = np.std(innov[~np.isnan(innov)])
    fc_std = innov_std * np.sqrt(np.arange(1, horizon + 1))
    upper = last_price * np.exp(fc_states[:, 0] - log_prices[-1] + 1.96 * fc_std)
    lower = last_price * np.exp(fc_states[:, 0] - log_prices[-1] - 1.96 * fc_std)

    return {
        "x_hat": x_hat,
        "innovations": innov,
        "kalman_gains": k_gains,
        "x_hat_ltr": x_hat_ltr,
        "innovations_ltr": innov_ltr,
        "ltr_gain": L_ltr,
        "stability": stability,
        "thetas": thetas,
        "mrac_errors": mrac_errors,
        "mrac_fc": mrac_fc,
        "fc_prices": fc_prices,
        "fc_upper": upper,
        "fc_lower": lower,
        "fc_trend": fc_states[:, 1],
        "fc_vol": np.full(horizon, current_vol),
        "vol_series": vol_series_full,
        "current_trend": float(x_hat[-1, 1]),
        "current_vol": current_vol,
        "P_final": P_final,
    }


# ============================================================
# v2: MLE-fitted, vol-normalised, robust drift filter + RLS + shrinkage
# ============================================================
V2_PHI_GRID = np.array([0.80, 0.90, 0.95, 0.98, 0.99])
V2_Q_GRID = np.array([1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2])   # drift innovation var, z units
V2_HUBER_C = 3.0          # clip standardized innovations at 3 sigma (fat tails)
V2_RLS_LAMBDA = 0.99      # RLS forgetting factor (~100-bar memory)
V2_BURN = 20


def _causal_ewma_sigma(r, lam=0.94, init=20):
    """sig[t] = EWMA vol using r[0..t] (the forecast of r[t+1]'s vol)."""
    v = float(np.var(r[:init])) if len(r) >= init else float(np.var(r))
    v = max(v, 1e-10)
    sig = np.empty(len(r))
    for t, x in enumerate(r):
        v = lam * v + (1 - lam) * x * x
        sig[t] = np.sqrt(v)
    return sig


def _drift_filter(z, phi, q, huber_c=V2_HUBER_C, burn=V2_BURN):
    """Scalar Kalman on z_t = mu_t + eps_t, eps~N(0,1); mu_t = phi*mu_{t-1} + eta, eta~N(0,q).
    phi and q may be arrays (vectorised grid). Huber-clipped update.
    Returns filtered m, P, K, innovations, S, and Huber negative log-likelihood."""
    phi = np.asarray(phi, float); q = np.asarray(q, float)
    m = np.zeros(np.broadcast(phi, q).shape)
    P = q / (1 - phi ** 2)
    T = len(z)
    ms = np.empty((T,) + m.shape); Ps = np.empty_like(ms); Ks = np.empty_like(ms)
    nus = np.empty_like(ms); Ss = np.empty_like(ms)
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
        ms[t], Ps[t], Ks[t], nus[t], Ss[t] = m, P, K, nu, S
    return ms, Ps, Ks, nus, Ss, nll


def _rls_ar1(z, lam=V2_RLS_LAMBDA, huber_c=V2_HUBER_C):
    """Recursive least squares for z_t = theta*z_{t-1} + e_t with forgetting.
    This is the exponentially-weighted OLS AR(1) coefficient -- what v1's MIT-rule
    MRAC was meant to track (with a_m=0 v1's update reduced to
    theta += gamma*z_t*z_{t-1}, which never uses the prediction error)."""
    T = len(z)
    th, Pr = 0.0, 100.0
    thetas = np.zeros(T); errs = np.zeros(T)
    for t in range(1, T):
        x = z[t - 1]
        e = z[t] - th * x
        errs[t] = e
        e = float(np.clip(e, -huber_c, huber_c))
        k = Pr * x / (lam + x * Pr * x)
        th = float(np.clip(th + k * e, -0.5, 0.5))
        Pr = (Pr - k * x * Pr) / lam
        thetas[t] = th
    return thetas, errs


def adaptive_forecast_v2(df, horizon=5):
    """
    Fixes, vs adaptive_forecast() v1 (each measured 2026-11-25, see ADAPTIVE_FORECAST_V2):

    1. Misspecified noise. v1 set measurement noise R = var(daily returns) and
       price process noise 0.005*R, i.e. it modelled 90% of every daily move as
       measurement error (price gain K=0.10). Log price is ~a random walk, so the
       filtered level lagged price and the "forecast" was 98% (level - price): a
       full-size bet on snapping back to a ~10-day smoothed level. Innovation
       lag-1 autocorrelation was 0.85 (a correct filter gives ~0).
       v2 observes price exactly (level == price) and filters the hidden DRIFT
       of vol-normalised returns z_t = r_t / sigma_{t-1}:
           z_t = mu_t + eps_t,  eps ~ N(0, 1)
           mu_t = phi * mu_{t-1} + eta_t,  eta ~ N(0, q)
       with (phi, q) chosen by maximum likelihood (prediction-error decomposition,
       grid V2_PHI_GRID x V2_Q_GRID) on this ticker's own window.
    2. Time-varying noise + fat tails. Normalising by causal EWMA sigma makes
       R_t = sigma_t^2; innovations are Huber-clipped at V2_HUBER_C sigma in both
       the update and the likelihood, so one wick can't swing the state.
    3. MRAC -> RLS. v1's MIT rule with a_m=0 is theta += gamma*r_t*r_{t-1}
       (no prediction error, unnormalised; theta stayed ~1e-5). v2 uses RLS with
       forgetting V2_RLS_LAMBDA on z, which converges to the weighted OLS AR(1).
    4. Magnitude. v1's 5d forecasts spanned -17%..+16% while realised 5d returns
       were flat across its deciles. v2 regresses this window's own realised 5d
       returns on its own causal raw forecasts (z units) and applies
       positive-part James-Stein shrinkage: beta = b_ols * max(0, 1 - 1/t^2),
       t from an overlap-adjusted (x horizon) standard error, clipped to [0, 1].
       No demonstrated skill on this ticker -> beta ~ 0 -> forecast ~ 0.
    Bands: sqrt(h) * sigma_t plus the drift state's own uncertainty (v1 used the
    std of its autocorrelated innovations).

    Returns the same keys as v1. x_hat columns: [log_price, drift (return/day,
    unshrunk, causal), log EWMA vol, drift] -- column 1 keeps 21_optimal_control's
    x_hat[:, 1] contract. Extra key "v2" holds the fitted parameters.
    """
    close = df["close"].astype(float).values
    log_prices = np.log(close)
    r = np.diff(log_prices)
    T = len(log_prices)
    n = len(r)
    if n < V2_BURN + horizon + 10:
        raise ValueError("adaptive_forecast_v2: too little history")
    sig = _causal_ewma_sigma(r)                       # sig[t]: vol forecast for r[t+1]
    sig_prev = np.r_[sig[0], sig[:-1]]
    z = r / sig_prev

    # 1) MLE over the (phi, q) grid, vectorised
    PHI, Qg = np.meshgrid(V2_PHI_GRID, V2_Q_GRID, indexing="ij")
    *_, nll = _drift_filter(z, PHI, Qg)
    i, j = np.unravel_index(np.argmin(nll), nll.shape)
    phi, q = float(PHI[i, j]), float(Qg[i, j])
    m, P, K, nu, S, _ = _drift_filter(z, phi, q)

    # 3) RLS AR(1) on z
    thetas, rls_err = _rls_ar1(z)

    # causal raw H-day forecast (return units) at every t
    hs = np.arange(1, horizon + 1)
    phi_sum = float(np.sum(phi ** hs))
    th_sum = np.array([np.sum(th ** hs) for th in thetas])
    raw = sig * (m * phi_sum + z * th_sum)

    # 4) shrinkage from this window's own out-of-sample-in-time track record
    cum = np.r_[0.0, np.cumsum(r)]
    idx = np.arange(V2_BURN, n - horizon)
    beta, b_ols, t_stat = 0.0, 0.0, 0.0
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

    # forecast path (per-day log returns), shrunk
    s_now, m_now, z_now, th_now = sig[-1], m[-1], z[-1], thetas[-1]
    fc_daily = beta * s_now * (m_now * phi ** hs + z_now * th_now ** hs)
    fc_cum = np.cumsum(fc_daily)
    last_price = float(close[-1])
    fc_prices = last_price * np.exp(fc_cum)
    drift_var = (beta * s_now) ** 2 * P[-1] * np.cumsum(phi ** hs) ** 2
    fc_std = np.sqrt(hs * s_now ** 2 + drift_var)
    upper = last_price * np.exp(fc_cum + 1.96 * fc_std)
    lower = last_price * np.exp(fc_cum - 1.96 * fc_std)

    drift_ret = np.r_[0.0, m * sig_prev]              # aligned to log_prices
    log_vol = np.log(np.r_[sig[0], sig])
    x_hat = np.column_stack([log_prices, drift_ret, log_vol, drift_ret])
    innovations = np.r_[0.0, nu * sig_prev]
    gains = np.zeros((T, 4)); gains[1:, 1] = K
    a_cl = phi * (1 - K[-1])
    u = nu[V2_BURN:] / np.sqrt(S[V2_BURN:])
    innov_ac1 = float(np.corrcoef(u[:-1], u[1:])[0, 1]) if len(u) > 3 else np.nan
    stability = {"eigenvalues": np.array([a_cl]), "spectral_radius": abs(a_cl),
                 "stable": abs(a_cl) < 1, "lyapunov_pd": abs(a_cl) < 1,
                 "P": np.array([[1 / (1 - a_cl ** 2)]]) if abs(a_cl) < 1 else None}
    vol_series = np.r_[sig[0], sig]
    return {
        "x_hat": x_hat,
        "innovations": innovations,
        "kalman_gains": gains,
        "x_hat_ltr": x_hat,
        "innovations_ltr": innovations,
        "ltr_gain": None,
        "stability": stability,
        "thetas": np.r_[0.0, thetas],
        "mrac_errors": np.r_[0.0, rls_err],
        "mrac_fc": np.r_[0.0, sig_prev * thetas * np.r_[0.0, z[:-1]]],
        "fc_prices": fc_prices,
        "fc_upper": upper,
        "fc_lower": lower,
        "fc_trend": np.full(horizon, beta * s_now * m_now) * phi ** hs,
        "fc_vol": np.full(horizon, s_now),
        "vol_series": vol_series,
        "current_trend": float(drift_ret[-1]),
        "current_vol": float(s_now),
        "P_final": np.array([[P[-1]]]),
        "v2": {"phi": phi, "q": q, "beta": beta, "b_ols": b_ols, "t_stat": float(t_stat),
               "theta": float(th_now), "innov_ac1": innov_ac1,
               "raw_fc": float(raw[-1]), "huber_clipped_pct": float(np.mean(np.abs(u) > V2_HUBER_C) * 100)},
    }


# ============================================================
# Plotting
# ============================================================
def plot_adaptive(ticker, df, result):
    plt.style.use(PLOT_STYLE)
    fig = plt.figure(figsize=(17, 12))
    gs = GridSpec(3, 3, figure=fig, hspace=0.40, wspace=0.30)

    dates = df.index
    close = df["close"].values
    x_hat = result["x_hat"]
    stab = result["stability"]

    # [0,0:1] Price + Kalman estimate + forecast
    ax0 = fig.add_subplot(gs[0, :2])
    ax0.plot(dates, close, color="gray", lw=1, alpha=0.6, label="Actual")
    ax0.plot(dates, np.exp(x_hat[:, 0]), color="royalblue", lw=1.5, label="Kalman Estimate")
    fc_dates = pd.date_range(dates[-1], periods=len(result["fc_prices"]) + 1, freq="B")[1:]
    ax0.plot(fc_dates, result["fc_prices"], "r--", lw=2, label="Adaptive Forecast")
    ax0.fill_between(fc_dates, result["fc_lower"], result["fc_upper"],
                     alpha=0.15, color="red", label="95% CI")
    ax0.legend(fontsize=7)
    stab_str = "STABLE" if stab["stable"] else "UNSTABLE"
    ax0.set_title(f"{ticker} — Adaptive Forecast  |  Observer: {stab_str}  "
                  f"|  rho={stab['spectral_radius']:.4f}", fontsize=10)
    ax0.grid(alpha=0.3)

    # [0,2] Observer eigenvalues (stability)
    ax1 = fig.add_subplot(gs[0, 2])
    eigs = stab["eigenvalues"]
    theta_circle = np.linspace(0, 2 * np.pi, 100)
    ax1.plot(np.cos(theta_circle), np.sin(theta_circle), "k--", lw=0.8, alpha=0.5)
    ax1.scatter(eigs.real, eigs.imag, s=100, c="tomato", zorder=5, edgecolors="white")
    for i, e in enumerate(eigs):
        ax1.annotate(f" λ{i+1}={abs(e):.3f}", (e.real, e.imag), fontsize=7)
    ax1.set_xlim(-1.5, 1.5)
    ax1.set_ylim(-1.5, 1.5)
    ax1.set_aspect("equal")
    ax1.axhline(0, color="gray", lw=0.3)
    ax1.axvline(0, color="gray", lw=0.3)
    ax1.set_title(f"Observer Eigenvalues (|λ|<1 = stable)", fontsize=9)
    ax1.grid(alpha=0.3)

    # [1,0] Extracted trend
    ax2 = fig.add_subplot(gs[1, 0])
    trend = x_hat[:, 1]
    ax2.plot(dates, trend, color="darkorange", lw=1)
    ax2.axhline(0, color="gray", lw=0.5, ls="--")
    ax2.fill_between(dates, trend, 0, alpha=0.15,
                     where=trend > 0, color="green")
    ax2.fill_between(dates, trend, 0, alpha=0.15,
                     where=trend < 0, color="red")
    ax2.set_title("Extracted Trend (hidden state)", fontsize=9)
    ax2.grid(alpha=0.3)

    # [1,1] MRAC adaptive parameter
    ax3 = fig.add_subplot(gs[1, 1])
    ax3.plot(dates[-len(result["thetas"]):], result["thetas"],
             color="purple", lw=1)
    ax3.axhline(0, color="gray", lw=0.5, ls="--")
    ax3.set_title(f"MRAC Adaptive θ  |  current={result['thetas'][-1]:.4f}", fontsize=9)
    ax3.set_ylabel("θ(t)")
    ax3.grid(alpha=0.3)

    # [1,2] MRAC tracking error
    ax4 = fig.add_subplot(gs[1, 2])
    rolling_mse = pd.Series(result["mrac_errors"] ** 2).rolling(20).mean().values
    ax4.plot(dates[-len(rolling_mse):], rolling_mse, color="teal", lw=1)
    ax4.set_title("MRAC Tracking Error (rolling MSE)", fontsize=9)
    ax4.set_ylabel("MSE")
    ax4.grid(alpha=0.3)

    # [2,0] Realized volatility (EWMA)
    ax5 = fig.add_subplot(gs[2, 0])
    vol = result["vol_series"] * np.sqrt(365) * 100
    ax5.plot(dates, vol, color="tomato", lw=1)
    ax5.set_title("Realized Annualized Vol (EWMA)", fontsize=9)
    ax5.set_ylabel("Vol %")
    ax5.grid(alpha=0.3)

    # [2,1] Innovation sequence (should be white noise if observer is good)
    ax6 = fig.add_subplot(gs[2, 1])
    innov = result["innovations"]
    ax6.plot(dates, innov, color="steelblue", lw=0.5, alpha=0.7)
    ax6.axhline(0, color="gray", lw=0.5)
    ax6.set_title(f"Innovations (should be white noise)  |  std={np.std(innov):.5f}", fontsize=9)
    ax6.grid(alpha=0.3)

    # [2,2] Kalman gain evolution
    ax7 = fig.add_subplot(gs[2, 2])
    kg = result["kalman_gains"]
    ax7.plot(dates, kg[:, 0], lw=1, label="K_price")
    ax7.plot(dates, kg[:, 1], lw=1, label="K_trend")
    ax7.plot(dates, kg[:, 2], lw=1, label="K_vol")
    ax7.legend(fontsize=7)
    ax7.set_title("Kalman Gain Evolution", fontsize=9)
    ax7.grid(alpha=0.3)

    fig.suptitle(f"{ticker} — Adaptive State Estimation & Forecasting", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.show()


# ============================================================
# Main
# ============================================================
def main():
    print("=" * 65)
    print("ADAPTIVE STATE ESTIMATION & FORECASTING")
    print("Kalman Observer + LTR + Lyapunov + MRAC")
    print("=" * 65)

    assets_data = load_all_assets(period_days=LOOKBACK_DAYS)
    summary = []

    for ticker, df in assets_data.items():
        print(f"\n{'─'*50}")
        print(f"  {ticker}   {format_price(df['close'].iloc[-1])}")
        print(f"{'─'*50}")

        try:
            result = adaptive_forecast(df, horizon=5)
            stab = result["stability"]

            print(f"  Observer: {'STABLE' if stab['stable'] else '!! UNSTABLE'}"
                  f"  spectral_radius={stab['spectral_radius']:.4f}")
            print(f"  Lyapunov P positive definite: {stab['lyapunov_pd']}")
            print(f"  Eigenvalues: {['%.4f' % abs(e) for e in stab['eigenvalues']]}")
            print(f"  Current trend: {result['current_trend']:+.6f}"
                  f"  ({'UP' if result['current_trend'] > 0 else 'DOWN'})")
            print(f"  Current vol:   {result['current_vol']*np.sqrt(365)*100:.1f}% ann")
            print(f"  MRAC theta:    {result['thetas'][-1]:+.4f}")

            fc = result["fc_prices"]
            last = float(df["close"].iloc[-1])
            print(f"  5-day forecast: ${fc[-1]:,.2f} ({(fc[-1]/last-1)*100:+.1f}%)")
            print(f"  95% CI: ${result['fc_lower'][-1]:,.2f} – ${result['fc_upper'][-1]:,.2f}")

            summary.append({
                "Ticker": ticker,
                "Trend": f"{result['current_trend']:+.5f}",
                "Vol%": f"{result['current_vol']*np.sqrt(365)*100:.0f}",
                "MRAC_θ": f"{result['thetas'][-1]:+.4f}",
                "5d_FC%": f"{(fc[-1]/last-1)*100:+.1f}",
                "Stable": "Y" if stab["stable"] else "N",
                "ρ": f"{stab['spectral_radius']:.3f}",
            })

            plot_adaptive(ticker, df, result)

        except Exception as e:
            print(f"  Error: {e}")

    if summary:
        print("\n" + "=" * 65)
        print("ADAPTIVE FORECAST SUMMARY")
        print("=" * 65)
        print(pd.DataFrame(summary).to_string(index=False))

    print("\nAdaptive forecasting complete.")


if __name__ == "__main__":
    main()
