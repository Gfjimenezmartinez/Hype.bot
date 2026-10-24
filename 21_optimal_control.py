"""
================================================================
Script 21 — Optimal Position Control
================================================================
Frames trading as a control problem and solves for optimal
position sizing using methods from your control systems course:

  Ch 2-3: LQR / RSLQR — optimal state feedback position sizing
  Ch 4:   H-infinity — worst-case robust sizing (survives crashes)
  Ch 7-8: Lyapunov — prove the closed-loop trading system is stable
  Ch 6:   Output feedback — controller uses observer states

The "plant" is your portfolio dynamics:
  state  x = [position, return_forecast, volatility]
  input  u = position_change (delta shares)

Cost function tracks position to the forecast signal, penalized by
transaction cost:
  J = sum[ q*(position - beta*forecast)^2 + q_vol*vol^2 + r*(trade)^2 ]

Note: wealth is tracked separately in the simulation loop, not as an
LQR state. It's neither actuated by B nor coupled to anything else, so
it was a purely decorative, always-zero-weighted mode -- and once the
cost below gained an off-diagonal (position, forecast) tracking term,
that inert marginal mode tripped up scipy's discrete Riccati solver
("Failed to find a finite solution") even at zero weight. Dropping it
is mathematically equivalent (it never affected the optimal gain) and
avoids the degeneracy.
================================================================
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from scipy import linalg
import warnings
warnings.filterwarnings("ignore")

import clock
from data_loader import load_all_assets, LOOKBACK_DAYS, format_price, CACHE_DIR, get_or_refresh_cache, load_json_cache

try:
    from importlib import import_module as _im
    _r20 = _im("20_adaptive_forecast")
    adaptive_forecast = _r20.adaptive_forecast
    ADAPTIVE_AVAILABLE = True
except Exception:
    ADAPTIVE_AVAILABLE = False

try:
    _r15 = _im("15_regime_detection")
    _build_regime_features = _r15.build_features
    _fit_hmm = _r15.fit_hmm
    REGIME_CTRL_AVAILABLE = True
except Exception:
    REGIME_CTRL_AVAILABLE = False

try:
    _r26 = _im("26_walkforward_validation")
    moving_block_bootstrap_ci = _r26.moving_block_bootstrap_ci
    SIGNIFICANCE_CI = _r26.SIGNIFICANCE_CI
    BOOTSTRAP_AVAILABLE = True
except Exception:
    BOOTSTRAP_AVAILABLE = False
    SIGNIFICANCE_CI = 0.90   # must match moving_block_bootstrap_ci's own default if Script 26 is unavailable

PLOT_STYLE = "seaborn-v0_8-darkgrid"
CAPITAL    = 100_000
RF_DAILY   = 0.05 / 365   # crypto trades 24/7


# ============================================================
# Portfolio State-Space (Ch 1-2)
# ============================================================
# State: x = [position_frac, forecast_return, log_vol]
# Input: u = delta_position (change in position fraction)
# (wealth is tracked in the simulation loop, not here -- see module
# docstring)
#
# x(k+1) = A*x(k) + B*u(k) + G*w(k)
# y(k)   = C*x(k)

def fit_ar1(series, default=0.9, lo=0.0, hi=0.99):
    """
    Least-squares AR(1) coefficient: x(k+1) = alpha*x(k) + noise, fit via
    np.linalg.lstsq -- actual system identification from this ticker's
    own forecast/vol series, in place of build_portfolio_ss's fixed
    alpha_fc=0.85/alpha_vol=0.92 shared by every ticker. Crypto's vol
    regimes move faster and more extremely than equities' (measured
    29%-151% annualized vol across this suite's 11-ticker universe), so
    a shared persistence constant is exactly the same kind of mismatch
    Script 20's fit_state_space fixes for Q/R -- this is the same idea
    applied to the portfolio-side state-space.

    Clipped to [lo, hi]: an OLS estimate can come out negative or >=1 on
    noisy/short series, which would hand the stability/margin checks an
    exogenous state that's actually growing or oscillating instead of
    decaying. `default` covers series too short to fit reliably.
    """
    x = np.asarray(series, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) < 30:
        return default
    y_t, y_tm1 = x[1:], x[:-1]
    alpha_hat, *_ = np.linalg.lstsq(y_tm1.reshape(-1, 1), y_t, rcond=None)
    return float(np.clip(alpha_hat[0], lo, hi))


def calibrate_beta_track(trend_series, target_position_ref=0.6):
    """
    beta_track scales a Kalman trend state into a target position
    (target_position = beta_track * trend). A fixed beta_track=500 was
    sized for equities' typical trend magnitude (~0.001-0.002) -- crypto's
    trend-state std varies more than 5x across this suite's universe
    (BTC ~0.002, ZEC ~0.0095 in the last measurement), so a shared
    constant either saturates high-vol tickers against the max_pos clip
    constantly, or barely moves low-vol ones. Calibrate so a 1-std trend
    move maps to a moderate target_position_ref (0.6, comfortably inside
    the 1.5 clip) instead.
    """
    trend_std = float(np.std(trend_series))
    if trend_std < 1e-10:
        return 500.0  # degenerate/flat series -- fall back to the old default
    return float(target_position_ref / trend_std)


def build_portfolio_ss(alpha_fc=0.85, alpha_vol=0.92):
    A = np.array([
        [1.0, 0.0, 0.0],         # position: stays until changed
        [0.0, alpha_fc, 0.0],    # forecast: AR(1) decay
        [0.0, 0.0, alpha_vol],   # vol: AR(1) persistence
    ])
    B = np.array([
        [1.0],   # position changes by u
        [0.0],   # forecast not controlled
        [0.0],   # vol not controlled
    ])
    C = np.array([[1.0, 0.0, 0.0]])  # observe position
    return A, B, C


# ============================================================
# LQR — Linear Quadratic Regulator (Ch 2-3)
# ============================================================
def solve_lqr(A, B, Q, R):
    """
    Solve discrete-time algebraic Riccati equation:
    P = A'PA - A'PB(R + B'PB)^{-1}B'PA + Q
    Returns gain K such that u = -K*x is optimal.
    """
    P = linalg.solve_discrete_are(A, B, Q, R)
    K = np.linalg.inv(R + B.T @ P @ B) @ (B.T @ P @ A)
    return K, P


def lqr_position(x_state, K, max_pos=2.0):
    """Compute optimal position change from LQR gain."""
    u = (-K @ x_state).item()
    return np.clip(u, -max_pos, max_pos)


# ============================================================
# RSLQR — Robustness Recovery (Ch 3)
# ============================================================
def solve_rslqr(A, B, Q, R, rho=1.0):
    """
    RSLQR: scale R by 1/rho to recover robustness.
    rho → ∞ gives cheap control (aggressive), rho → 0 gives expensive (conservative).
    rho = 1 is standard LQR. rho < 1 improves gain/phase margins.
    """
    R_scaled = R / max(rho, 1e-6)
    return solve_lqr(A, B, Q, R_scaled)


# ============================================================
# Projective Control -- Eigenstructure Retention via Static
# Output Feedback (2026-07-21 reference material)
# ============================================================
PROJECTIVE_C_REDUCED = np.array([
    [1.0, 0.0, 0.0],   # position
    [0.0, 0.0, 1.0],   # vol
])   # deliberately excludes FORECAST, not vol -- see solve_projective()
     # docstring: dropping vol instead was tried first and found to always
     # reproduce K_lqr exactly (vacuous, not a genuine 4th candidate),
     # because B=[1,0,0].T (vol isn't actuatable) and Q never couples vol's
     # cost to position/forecast, so full-state LQR's own optimal gain
     # already puts zero weight on vol for ANY ticker -- dropping it from
     # feedback can never change anything. Dropping forecast instead is a
     # genuine test: forecast is exactly what beta_track exists to track
     # (PositionController.__init__), so excluding it from feedback should
     # produce a meaningfully different (likely worse-tracking, simpler)
     # gain -- a real empirical comparison, not a guaranteed tie.


def solve_projective(A, B, Q, R, C_reduced=PROJECTIVE_C_REDUCED):
    """
    Static output-feedback gain that retains the r=C_reduced.shape[0]
    DOMINANT eigenvalues/eigenvectors of the full-state LQR design,
    using only C_reduced@x as feedback instead of the full state x.

    Projective control theorem (Lavretsky/Wise-style course material):
    given full-state gain K_lqr and a chosen set of r retained closed-
    loop eigenvectors Xr (n x r), a static output-feedback law u=-K@y
    (y = C_reduced@x, r x 1) that reproduces those r eigenvalues exactly
    is K = K_lqr @ Xr @ (C_reduced @ Xr)^-1 -- valid only when C_reduced@Xr
    is SQUARE and invertible, i.e. r must equal C_reduced's row count.

    C_reduced deliberately drops the FORECAST state from the FEEDBACK
    measurement (position + vol only, r=2 of this plant's n=3 states) --
    not C=I (C=I would make r=n=3, retaining ALL eigenvalues, which
    doesn't project anything, it just reconstructs K_lqr trivially), and
    not "drop vol" either -- see PROJECTIVE_C_REDUCED's own comment for
    why dropping vol was tried first and found vacuous (B=[1,0,0].T means
    vol isn't actuatable and Q never costs it against position/forecast,
    so full-state LQR's own optimal gain already has zero weight on vol
    for any ticker -- excluding it from feedback can never change
    anything). Dropping forecast instead is a genuine test: forecast is
    exactly what beta_track (PositionController.__init__) exists to
    track, so this SHOULD produce a meaningfully different gain, not a
    guaranteed tie with lqr.

    "Dominant" is NOT simply largest |eigenvalue| -- since B=[1,0,0].T
    confines B@K to row 0 for ANY K, A-B@K is upper triangular with
    alpha_fc/alpha_vol as EXACT, K-invariant eigenvalues whose
    eigenvectors are exactly [0,1,0]/[0,0,1] (zero position component).
    Both are close to 1 (larger magnitude than the aggressively-
    controlled position eigenvalue), so naive largest-magnitude selection
    picks exactly the two eigenvectors invisible to C_reduced's position
    row, making C_reduced@Xr singular (hit empirically on first attempt,
    2026-07-21). The actual selection below checks all r-subsets and
    picks the most dominant one that ALSO keeps C_reduced@Xr well-
    conditioned, not dominance alone.

    Returns a FULL n-column gain (K_reduced @ C_reduced, not K_reduced
    alone) so it plugs into u=-K@x exactly like solve_lqr/solve_rslqr/
    solve_hinf's output -- no special-casing needed anywhere downstream
    (PositionController.optimal_position, compute_gain_phase_margins,
    plant_gain_margin all already treat K generically).

    Empirically verified (2026-07-21): the 2 retained closed-loop
    eigenvalues of A-B@(this function's output) match the 2 dominant
    eigenvalues of A-B@K_lqr to numerical precision, and the discarded
    3rd eigenvalue remains stable (see this module's own verification
    notes) -- confirms the construction actually does what the theorem
    claims for this specific plant, not just that it runs without error.
    """
    K_lqr, _ = solve_lqr(A, B, Q, R)
    eigvals, eigvecs = np.linalg.eig(A - B @ K_lqr)

    # "Dominant" can't just mean largest |eigenvalue| -- for THIS plant,
    # B=[1,0,0].T confines B@K to row 0 for any K, which makes A-B@K upper
    # triangular with alpha_fc/alpha_vol as EXACT, K-invariant eigenvalues
    # (already independently discovered by plant_gain_margin()'s own
    # docstring above), whose eigenvectors are exactly [0,1,0]/[0,0,1] --
    # i.e. ZERO position component. Since alpha_fc/alpha_vol are both
    # close to 1 (larger magnitude than the aggressively-controlled
    # position eigenvalue), naive largest-|eigenvalue| selection picks
    # exactly the two eigenvectors with no overlap with C_reduced's
    # position row, making C_reduced@Xr singular (verified empirically,
    # 2026-07-21 -- this is exactly what happened on first attempt).
    # Correct selection: among all r-subsets of eigenvalues, choose the
    # most dominant (largest |eigenvalue| product) subset whose
    # eigenvectors actually span something C_reduced can see (C_reduced@Xr
    # well-conditioned) -- for this plant's n=3, r=2 that's only 3
    # candidate pairs, cheap to check exhaustively; generalizes to larger
    # n/r via the same combinatorial filter-then-rank approach.
    from itertools import combinations
    n = A.shape[0]
    r = C_reduced.shape[0]
    best_idx, best_score = None, -np.inf
    for idx in combinations(range(n), r):
        idx = list(idx)
        Xr_candidate = eigvecs[:, idx]
        CXr_candidate = C_reduced @ Xr_candidate
        cond = np.linalg.cond(CXr_candidate)
        if not np.isfinite(cond) or cond > 1e8:
            continue   # singular or too ill-conditioned to trust the inverse
        score = np.sum(np.log(np.abs(eigvals[idx]) + 1e-12))   # log-product, most dominant usable subset
        if score > best_score:
            best_score, best_idx = score, idx
    if best_idx is None:
        raise np.linalg.LinAlgError(
            "solve_projective: no r-subset of eigenvalues gives an invertible "
            "C_reduced @ Xr for this plant -- C_reduced's output set can't see "
            "enough of the closed-loop eigenstructure to project onto.")

    Xr = eigvecs[:, best_idx]
    CXr = C_reduced @ Xr
    K_reduced = K_lqr @ Xr @ np.linalg.inv(CXr)

    # Complex-conjugate eigenvalue pairs (if selected together, as argsort-
    # by-magnitude naturally does) make K_reduced mathematically real --
    # .real is a defensive cast, not a silent discard; verification checks
    # the imaginary part actually is negligible before this is trusted.
    K_reduced = K_reduced.real

    return K_reduced @ C_reduced


# ============================================================
# H-infinity Optimal Control (Ch 4)
# ============================================================
def solve_hinf(A, B, Q, R, gamma=2.0):
    """
    H-infinity: minimize worst-case disturbance impact.
    Solves the game-theoretic Riccati equation:
    P = A'PA + Q - A'PB_tilde * inv(R_tilde + B_tilde'PB_tilde) * B_tilde'PA

    where B_tilde = [B, G], R_tilde incorporates gamma (disturbance bound).
    gamma = disturbance attenuation level (lower = more robust, harder to solve).
    """
    n = A.shape[0]
    G = np.eye(n) * 0.01  # disturbance input matrix

    B_tilde = np.hstack([B, G])
    R_tilde = np.block([
        [R, np.zeros((R.shape[0], n))],
        [np.zeros((n, R.shape[1])), -gamma**2 * np.eye(n)]
    ])

    try:
        P = linalg.solve_discrete_are(A, B_tilde, Q, R_tilde)
        K_full = np.linalg.inv(R_tilde + B_tilde.T @ P @ B_tilde) @ (B_tilde.T @ P @ A)
        K = K_full[:B.shape[1], :]  # extract control gain only
        return K, P, True
    except Exception:
        # Fallback to conservative LQR if H-inf doesn't converge
        K, P = solve_lqr(A, B, Q, R * 3)
        return K, P, False


# ============================================================
# Lyapunov Stability Verification (Ch 7-8)
# ============================================================
def compute_gain_phase_margins(A, B, K, n_freq=4000):
    """
    Classical SISO gain/phase margin (Zhou/Doyle/Glover Ch 9.5), computed
    NUMERICALLY from this specific closed loop's own return-difference
    transfer function L(z) = K(zI-A)^-1 B, broken at the plant input --
    NOT assumed from the classical continuous-time LQR guarantee (infinite
    gain margin, >=60deg phase margin). That guarantee needs Q diagonal
    (no state/state cross-weighting) and a continuous-time plant; this
    system is discrete-time AND PositionController's Q has an explicit
    off-diagonal (position, forecast) tracking term (see its __init__
    docstring) specifically to make LQR track a target rather than just
    regulate to zero -- exactly the kind of cross term that voids the
    textbook guarantee. Measuring it directly is the only way to actually
    know the margin instead of assuming a theorem that may not apply.

    Evaluates L on the upper unit circle z = e^{j*omega}, omega in [0, pi]
    (the Nyquist range for a real-coefficient system -- the lower half is
    the complex conjugate and adds no information):
      - gain margin (dB): 1/|L| at the first phase crossover (phase(L)
        crosses -180deg). None if the loop never crosses -180deg in this
        band -- not unstable-fragile in the classical sense, just means
        this particular frequency-domain margin isn't the binding one.
      - phase margin (deg): 180 + phase(L) at the first gain crossover
        (|L| crosses 1). None if |L| never crosses 1 across the band.
    None either given side means "not observed in-band," not "infinite" --
    report it as such rather than guessing.
    """
    n = A.shape[0]
    I = np.eye(n)
    omega = np.linspace(1e-4, np.pi, n_freq)
    L = np.array([complex((K @ np.linalg.solve(np.exp(1j * w) * I - A, B)).item())
                  for w in omega])
    mag = np.abs(L)
    phase_deg = np.degrees(np.unwrap(np.angle(L)))

    gain_margin_db = None
    for i in range(1, len(phase_deg)):
        if (phase_deg[i - 1] - (-180.0)) * (phase_deg[i] - (-180.0)) < 0:
            if mag[i] > 1e-12:
                gain_margin_db = float(20 * np.log10(1.0 / mag[i]))
            break

    phase_margin_deg = None
    for i in range(1, len(mag)):
        if (mag[i - 1] - 1.0) * (mag[i] - 1.0) < 0:
            phase_margin_deg = float(180.0 + phase_deg[i])
            break

    return {"gain_margin_db": gain_margin_db, "phase_margin_deg": phase_margin_deg}


def compute_sv_robustness_margins(A, B, K, n_freq=4000):
    """
    Singular-value Return-Difference (RD) / Stability-Robustness (SR)
    margins at the plant input, discrete-time port of K.A. Wise's
    StabilityAnalysis2_for_students.m (2015-09-29) -- the same RDu/SRu
    construction used throughout the ESE 547 controller library this
    suite already ported (Drone.Control.Sim's controllers/common/
    ctrl_common.py's sv_margins, used by hw4/5/6/rslqr). This is the
    generalization those SISO homework conversions never needed to
    reach, added here for a concrete, evidence-based reason:

    compute_gain_phase_margins() above documents hitting a real edge
    case on this system -- "reported n/a... phase only reaches -180deg
    exactly at the Nyquist boundary" -- because a crossover SEARCH can
    fail to find a crossing at all. min|1+L| and min|1+1/L| don't have
    that failure mode: they're well-defined at every frequency whether
    or not the loop ever actually crosses -180deg or 0dB, so they never
    report "n/a" for a case like this.

    L(z) = K(zI-A)^-1 B, evaluated on the upper unit circle z=e^{j*omega}
    (same discrete convention as compute_gain_phase_margins -- this
    plant is discrete-time, unlike Wise's continuous-time s=j*omega
    original, so RDu/SRu are computed from L(z) here, not L(s)).

      RDu = 1 + L        (return difference)
      SRu = 1 + 1/L       (stability robustness)

    RDu_min/SRu_min convert to classical guaranteed one-at-a-time gain/
    phase margins via the exact formulas from Wise's script:
      RDu: nGM=1/(1+RDu_min)  pGM=1/(1-RDu_min)  Pha=2*asin(RDu_min/2)
      SRu: nGM=1-SRu_min      pGM=1+SRu_min      Pha=2*asin(SRu_min/2)
    These are GUARANTEED simultaneous margins (hold even under combined
    gain+phase perturbation), strictly more conservative than the
    single-axis crossover margins in compute_gain_phase_margins -- the
    two are complementary, not a replacement for each other.
    """
    n = A.shape[0]
    I = np.eye(n)
    omega = np.linspace(1e-4, np.pi, n_freq)
    L = np.array([complex((K @ np.linalg.solve(np.exp(1j * w) * I - A, B)).item())
                  for w in omega])

    RDu = 1.0 + L
    with np.errstate(divide="ignore", invalid="ignore"):
        SRu = 1.0 + 1.0 / L
    RDu_min = float(np.min(np.abs(RDu)))
    SRu_min = float(np.min(np.abs(SRu[np.isfinite(SRu)]))) if np.any(np.isfinite(SRu)) else float("inf")

    def _margins(v_min):
        v_min = min(v_min, 2.0 - 1e-9)   # asin domain guard -- v_min>=2 means
        return float(2 * np.arcsin(v_min / 2))                # no real phase bound

    RDu_pha = _margins(RDu_min)
    SRu_pha = _margins(min(SRu_min, 2.0))

    return {
        "RDu_min": RDu_min, "SRu_min": SRu_min,
        "RDu_nGM_dB": float(20 * np.log10(1.0 / (1.0 + RDu_min))),
        "RDu_pGM_dB": float(20 * np.log10(1.0 / max(1.0 - RDu_min, 1e-9))),
        "RDu_phase_deg": float(np.degrees(RDu_pha)),
        "SRu_nGM_dB": float(20 * np.log10(max(1.0 - SRu_min, 1e-9))) if SRu_min < 1.0 else None,
        "SRu_pGM_dB": float(20 * np.log10(1.0 + SRu_min)),
        "SRu_phase_deg": float(np.degrees(SRu_pha)),
        "omega": omega, "L": L,
    }


def compute_sensitivity_peaks(A, B, K, n_freq=4000):
    """
    Sensitivity S(z) = 1/(1+L(z)) and complementary sensitivity
    T(z) = L(z)/(1+L(z)) at the plant input, same L(z) as
    compute_sv_robustness_margins. Standard robustness/performance
    read: peak|S| bounds how much the loop AMPLIFIES a disturbance at
    its worst frequency (>0dB always for a real loop -- Bode's
    sensitivity integral -- the question is how much and where); peak|T|
    bounds noise sensitivity/high-frequency gain. Reported nowhere else
    in this suite's control-theory ports; this system has no separate
    observer/output-feedback stage (PositionController uses full-state
    feedback u=-Kx directly, not an estimated state from a dynamic
    controller), so unlike Wise's aircraft script there is no distinct
    plant-OUTPUT loop to break a second time -- S/T at the single
    input-side break point is the complete picture for this
    architecture.
    """
    n = A.shape[0]
    I = np.eye(n)
    omega = np.linspace(1e-4, np.pi, n_freq)
    L = np.array([complex((K @ np.linalg.solve(np.exp(1j * w) * I - A, B)).item())
                  for w in omega])
    S = 1.0 / (1.0 + L)
    T = L / (1.0 + L)
    return {
        "peak_S": float(np.max(np.abs(S))), "peak_S_dB": float(20 * np.log10(np.max(np.abs(S)))),
        "peak_T": float(np.max(np.abs(T))), "peak_T_dB": float(20 * np.log10(np.max(np.abs(T)))),
        "omega": omega, "S": S, "T": T,
    }


def verify_return_difference_construction(A, B, K, tol=1e-6):
    """
    Sign-error sanity check on L(z) = K(zI-A)^-1 B, the SAME thing
    Wise's script does by computing Lu two independent ways (state-
    space interconnection vs. the "-K*G" short form) and overlaying
    them -- if they don't lie on top of each other, the loop was closed
    with a sign error, the classic bug in this kind of analysis.

    This system has no separate dynamic controller state-space to build
    (PositionController is static full-state feedback, u=-Kx, not an
    interconnected Ac/Bc1/Cc controller like Wise's aircraft autopilot),
    so there's no second INDEPENDENT construction of L to compare
    against -- both "methods" would just be the same formula. The
    analogous, actually-independent check for this architecture: the
    matrix determinant lemma gives
        det(zI - A + BK) = det(zI - A) * (1 + K(zI-A)^-1 B)
                          = det(zI - A) * RD(z)
    so RD(z) = 1 + L(z) MUST be exactly zero at every closed-loop
    eigenvalue z_i of (A - BK) that ISN'T also an open-loop eigenvalue
    of A (uncontrolled modes -- here, forecast/vol, since B only
    actuates position -- sit at the same z in both A and A-BK, making
    the identity 0/0 there and not a valid check point). This is
    checked directly against the CLOSED-LOOP eigenvalues actually
    produced by K, not assumed -- if RD(z_i) isn't ~0 there, L(z) was
    built wrong (wrong sign on K, wrong B, transposed something).

    Returns {"ok": bool, "max_residual": float, "checked_eigs": [...]}.
    """
    n = A.shape[0]
    I = np.eye(n)
    A_cl_eigs = np.linalg.eigvals(A - B @ K)
    A_ol_eigs = np.linalg.eigvals(A)

    residuals, checked = [], []
    for z in A_cl_eigs:
        if np.any(np.abs(A_ol_eigs - z) < tol):
            continue   # uncontrolled mode -- det(zI-A)=0 too, identity is 0/0 here
        L_z = complex((K @ np.linalg.solve(z * I - A, B)).item())
        residuals.append(abs(1.0 + L_z))
        checked.append(complex(z))

    max_residual = float(max(residuals)) if residuals else 0.0
    return {"ok": max_residual < 1e-6, "max_residual": max_residual, "checked_eigs": checked}


# ============================================================
# Robustness verdict -- applies the standard aerospace acceptance
# thresholds (K.A. Wise's course notes / Zhou-Doyle-Glover Ch 9-10) to
# this system's own measured margins, instead of just printing numbers
# with no read on whether they're actually good:
#   RDu_min / SRu_min:  >=0.6 good, >=0.5 acceptable, <0.4 fragile
#   classical GM/PM:    >=6dB & >=30-35deg minimum, >=8-10dB & >=45-60deg comfortable
#   peak|S|:            <=6dB (factor of 2) -- note max|S|<=2 IS min|1+L|>=0.5,
#                       same requirement in different clothes (Bode sensitivity
#                       integral: S and T trade off, S+T=1, can't both be small
#                       at the same frequency)
#   peak|T|:            <=6dB. This system has no actuator-bandwidth /
#                       structural-mode rolloff requirement to check T against
#                       (that's specific to a physical actuator; there's no
#                       analog for a position-sizing controller) -- the peak
#                       magnitude threshold alone is checked here, not rolloff.
# ============================================================
def grade_robustness(stability: dict) -> dict:
    def _band(value, good, ok, unit=""):
        if value is None:
            return "n/a", None
        if value >= good:
            return "GOOD", value
        if value >= ok:
            return "OK", value
        return "FRAGILE", value

    verdicts = {}

    rd_grade, _ = _band(stability.get("RDu_min"), 0.6, 0.5)
    sr_grade, _ = _band(stability.get("SRu_min"), 0.6, 0.5)
    verdicts["RDu_min"] = rd_grade
    verdicts["SRu_min"] = sr_grade

    # Classical GM/PM: prefer the crossover-search numbers when available
    # (compute_gain_phase_margins), fall back to the RDu-derived guaranteed
    # margins when they're None (the documented "no crossing in-band" case
    # this system actually hits) -- note explicitly which source was used,
    # since the RDu-derived ones are the MORE conservative guarantee.
    gm_db = stability.get("gain_margin_db")
    pm_deg = stability.get("phase_margin_deg")
    gm_source = "crossover"
    if gm_db is None and stability.get("RDu_pGM_dB") is not None:
        gm_db, gm_source = stability["RDu_pGM_dB"], "RDu-derived (guaranteed)"
    if pm_deg is None and stability.get("RDu_phase_deg") is not None:
        pm_deg, gm_source = stability["RDu_phase_deg"], "RDu-derived (guaranteed)"

    gm_grade = ("GOOD" if gm_db is not None and gm_db >= 8 else
                "OK" if gm_db is not None and gm_db >= 6 else
                "FRAGILE" if gm_db is not None else "n/a")
    pm_grade = ("GOOD" if pm_deg is not None and pm_deg >= 45 else
                "OK" if pm_deg is not None and pm_deg >= 30 else
                "FRAGILE" if pm_deg is not None else "n/a")
    verdicts["gain_margin"] = gm_grade
    verdicts["phase_margin"] = pm_grade
    verdicts["margin_source"] = gm_source

    peak_S = stability.get("peak_S_dB")
    peak_T = stability.get("peak_T_dB")
    verdicts["peak_S"] = ("GOOD" if peak_S is not None and peak_S <= 6 else
                          "FRAGILE" if peak_S is not None else "n/a")
    verdicts["peak_T"] = ("GOOD" if peak_T is not None and peak_T <= 6 else
                          "FRAGILE" if peak_T is not None else "n/a")

    grades = [v for k, v in verdicts.items() if k != "margin_source" and v != "n/a"]
    if not grades:
        overall = "n/a"
    elif "FRAGILE" in grades:
        overall = "FRAGILE"
    elif "OK" in grades:
        overall = "OK"
    else:
        overall = "GOOD"
    verdicts["overall"] = overall
    return verdicts


def plant_gain_margin(A, B, K, k_range=(0.0, 20.0), n=4000):
    """
    Classical SISO gain margin (Ch 9.5), as a DIRECT closed-loop eigenvalue
    sweep over a scalar multiplicative perturbation k at the plant input
    (u_actual = k * u_nominal = -k*K*x) rather than the frequency-domain
    crossing search in compute_gain_phase_margins() -- that search reported
    "n/a" for this system because the loop's phase only reaches -180deg
    exactly at the Nyquist boundary (omega=pi), a genuine edge case a
    crossing search can't resolve. This sweep answers the same underlying
    question directly and maps to a literal, concrete risk for a TRADING
    controller specifically: how far can the REAL gain between commanded
    and delivered position change (broker slippage, partial fills,
    execution latency, fee drag -- k=1 means "delivered exactly as
    commanded") drift from 1 before the closed loop A - k*B*K goes
    unstable.

    An earlier version of this swept the AR(1)-fitted alpha_fc parameter
    instead -- discarded after building it revealed alpha_fc is itself one
    of this system's closed-loop eigenvalues regardless of K (B only
    actuates the position state; forecast and vol are open-loop/
    uncontrollable), so that sweep could never find an instability boundary
    within a physically valid alpha_fc range and reported "stable
    everywhere" unconditionally -- a vacuous answer, not a margin. Gain
    uncertainty at the plant input is where THIS system's real risk
    actually lives, since (1 - k*k1), the position loop's own eigenvalue,
    is the only one K's design choices can move at all.

    Holds K FIXED at its nominal (k=1) solution throughout (mirrors
    reality: the deployed gain has no way to know execution quality has
    drifted), sweeps k across k_range, and returns the largest contiguous
    stable interval containing k=1.
    """
    grid = np.linspace(*k_range, n)
    stable = np.empty(n, dtype=bool)
    for i, k in enumerate(grid):
        rho = float(max(abs(np.linalg.eigvals(A - k * B @ K))))
        stable[i] = rho < 1.0

    idx1 = int(np.argmin(np.abs(grid - 1.0)))
    if not stable[idx1]:
        return {"lower": None, "upper": None, "nominal": 1.0}
    lo = hi = idx1
    while lo > 0 and stable[lo - 1]:
        lo -= 1
    while hi < n - 1 and stable[hi + 1]:
        hi += 1
    return {"lower": float(grid[lo]), "upper": float(grid[hi]), "nominal": 1.0}


# ============================================================
# Normalized Coprime Factor Robustness Margin (Ch 18.1) -- the
# THEORETICAL CEILING on robustness for this plant, before ever
# synthesizing a controller to try to reach it.
# ============================================================
def coprime_factor_robustness_margin(A, B, C, D=None):
    """
    gamma_min for robust stabilization against normalized left-coprime-
    factor uncertainty (Zhou/Doyle/Glover Ch 18.1 "Robust Stabilization
    of Coprime Factors"), via the discrete-time bounded-real Riccati
    equations (Ch 21.2-21.3 -- this plant is discrete-time, so the
    book's own continuous-time Ch 18 formulas don't apply directly; this
    is their discrete analog).

    This is a DIAGNOSTIC, not a controller: it answers "what's the best
    ANY controller could do here," so LQR/RSLQR/H-inf's own verified
    margins (compute_gain_phase_margins, plant_gain_margin) can be
    checked against a real ceiling instead of floating with nothing to
    compare to. It does NOT replace RSLQR -- the actual McFarlane-Glover
    synthesis produces a DYNAMIC controller (its own observer state,
    evolving call to call), not a static gain like every controller this
    module currently builds. Deliberately stopping here rather than
    guessing my way through that synthesis from memory and risking a
    subtly wrong controller sizing real leverage -- see conversation
    notes on 2026-07-18 for the scoping decision. Next step if this
    margin shows real headroom over what RSLQR/H-inf already achieve:
    implement the actual observer-based K(z), which needs
    PositionController to carry persistent state across calls (it
    currently doesn't -- get_optimal_position() computes fresh each time).

    Returns {"gamma_min": float, "epsilon_max": float, "X_posdef": bool,
    "Z_posdef": bool} -- epsilon_max = 1/gamma_min is the maximum
    normalized-coprime-factor perturbation size this plant can tolerate
    under SOME controller; below ~0.25-0.3 generally signals a plant
    that's fundamentally hard to robustly control regardless of design
    (Ch 18.3's own rule of thumb).
    """
    n = A.shape[0]
    p = C.shape[0]
    m = B.shape[1]
    if D is None:
        D = np.zeros((p, m))

    R = np.eye(m) + D.T @ D     # I + D'D
    Rt = np.eye(p) + D @ D.T    # I + DD'

    # Control Riccati (X): same discrete ARE machinery solve_lqr already
    # uses, with state-cost Q = C'C (drive down what's OBSERVED) and
    # control-cost R = I + D'D (unit control cost, D-corrected).
    X = linalg.solve_discrete_are(A, B, C.T @ C, R)
    # Filter/dual Riccati (Z): the SAME equation on the dual system
    # (A', C', B', D') -- state-cost B*B' (drive down what's DISTURBED),
    # control-cost Rt = I + DD'.
    Z = linalg.solve_discrete_are(A.T, C.T, B @ B.T, Rt)

    X_eigs = np.linalg.eigvalsh((X + X.T) / 2)
    Z_eigs = np.linalg.eigvalsh((Z + Z.T) / 2)
    X_posdef = bool(np.all(X_eigs > -1e-8))
    Z_posdef = bool(np.all(Z_eigs > -1e-8))

    rho_XZ = float(max(np.linalg.eigvals(X @ Z).real))
    gamma_min = float(np.sqrt(1 + max(rho_XZ, 0.0)))
    epsilon_max = 1.0 / gamma_min

    return {"gamma_min": gamma_min, "epsilon_max": epsilon_max,
            "X_posdef": X_posdef, "Z_posdef": Z_posdef}


def verify_closed_loop_stability(A, B, K):
    """
    Verify closed-loop system x(k+1) = (A - B*K)*x(k) is stable.
    1. Check eigenvalues inside unit circle
    2. Solve Lyapunov equation to find V(x) = x'Px
    3. Compute gain and phase margins (see compute_gain_phase_margins)
    """
    A_cl = A - B @ K
    eigs = np.linalg.eigvals(A_cl)
    stable = all(abs(e) < 1.0 for e in eigs)
    rho = float(max(abs(e) for e in eigs))

    P_lyap = None
    lyap_ok = False
    try:
        P_lyap = linalg.solve_discrete_lyapunov(A_cl.T, np.eye(A.shape[0]))
        lyap_ok = np.all(np.linalg.eigvalsh(P_lyap) > 0)
    except Exception:
        pass

    try:
        margins = compute_gain_phase_margins(A, B, K)
    except Exception:
        margins = {"gain_margin_db": None, "phase_margin_deg": None}

    try:
        sv_margins = compute_sv_robustness_margins(A, B, K)
    except Exception:
        sv_margins = {"RDu_min": None, "SRu_min": None, "RDu_nGM_dB": None,
                      "RDu_pGM_dB": None, "RDu_phase_deg": None,
                      "SRu_nGM_dB": None, "SRu_pGM_dB": None, "SRu_phase_deg": None}

    try:
        sens = compute_sensitivity_peaks(A, B, K)
    except Exception:
        sens = {"peak_S_dB": None, "peak_T_dB": None}

    try:
        rd_check = verify_return_difference_construction(A, B, K)
    except Exception:
        rd_check = {"ok": None, "max_residual": None}

    result = {
        "A_cl_eigs": eigs,
        "spectral_radius": rho,
        "stable": stable,
        "lyapunov_ok": lyap_ok,
        "settling_time": int(-1 / np.log(max(rho, 1e-6))) if rho < 1 else float("inf"),
        "gain_margin_db": margins["gain_margin_db"],
        "phase_margin_deg": margins["phase_margin_deg"],
        "RDu_min": sv_margins["RDu_min"], "SRu_min": sv_margins["SRu_min"],
        "RDu_nGM_dB": sv_margins["RDu_nGM_dB"], "RDu_pGM_dB": sv_margins["RDu_pGM_dB"],
        "RDu_phase_deg": sv_margins["RDu_phase_deg"],
        "SRu_nGM_dB": sv_margins["SRu_nGM_dB"], "SRu_pGM_dB": sv_margins["SRu_pGM_dB"],
        "SRu_phase_deg": sv_margins["SRu_phase_deg"],
        "peak_S_dB": sens["peak_S_dB"], "peak_T_dB": sens["peak_T_dB"],
        "rd_construction_ok": rd_check["ok"], "rd_construction_residual": rd_check["max_residual"],
    }
    result["robustness_verdict"] = grade_robustness(result)
    return result


# ============================================================
# Position Controller
# ============================================================
class PositionController:
    def __init__(self, A, B, method="lqr", **kwargs):
        self.A = A
        self.B = B
        self.method = method
        n = A.shape[0]

        # Cost weights
        q_track    = kwargs.get("q_track", 1.0)
        beta_track = kwargs.get("beta_track", 500.0)
        q_vol      = kwargs.get("q_vol", 0.01)
        r_trade    = kwargs.get("r_trade", 5.0)

        # Q penalizes (position - beta_track*forecast)^2 rather than
        # position^2 alone. With a purely diagonal Q, forecast has zero
        # effect on the optimal policy: B only actuates position, and
        # nothing couples position to forecast, so LQR just decays any
        # existing position to zero and never opens one from a flat start.
        # The cross term below makes the regulator actually want position
        # to track beta_track * forecast (long when trend is up, short
        # when trend is down), which is the whole point of a *position*
        # controller. beta_track ~500 maps a typical daily log-trend
        # (~0.001-0.002) to a moderate target position (~0.5-1.0).
        self.Q = np.zeros((3, 3))
        self.Q[0, 0] = q_track
        self.Q[0, 1] = self.Q[1, 0] = -q_track * beta_track
        self.Q[1, 1] = q_track * beta_track ** 2
        self.Q[2, 2] = q_vol
        self.R = np.array([[r_trade]])
        self.beta_track = beta_track

        if method == "lqr":
            self.K, self.P = solve_lqr(A, B, self.Q, self.R)
            self.solved = True
        elif method == "rslqr":
            rho = kwargs.get("rho", 0.5)
            self.K, self.P = solve_rslqr(A, B, self.Q, self.R, rho=rho)
            self.solved = True
        elif method == "hinf":
            gamma = kwargs.get("gamma", 2.0)
            self.K, self.P, self.solved = solve_hinf(A, B, self.Q, self.R, gamma=gamma)
        elif method == "projective":
            self.K = solve_projective(A, B, self.Q, self.R)
            self.P = None   # no Riccati solution of its own -- reuses solve_lqr's P internally, not stored here
            self.solved = True
        else:
            self.K = np.zeros((1, n))
            self.P = np.eye(n)
            self.solved = False

        self.stability = verify_closed_loop_stability(A, B, self.K)
        try:
            self.stability["gain_margin_range"] = plant_gain_margin(A, B, self.K)
        except Exception:
            self.stability["gain_margin_range"] = {"lower": None, "upper": None, "nominal": 1.0}

    def optimal_position(self, state, max_pos=2.0):
        return lqr_position(state, self.K, max_pos)


# ============================================================
# Simulation
# ============================================================
def simulate_controller(df, controller, initial_cap=CAPITAL):
    returns = df["log_return"].dropna().values
    close = df["close"].values
    T = len(returns)

    wealth = initial_cap
    position = 0.0
    equity = np.zeros(T)
    positions = np.zeros(T)
    trades = np.zeros(T)

    # Get forecast from Script 20 if available
    fc_returns = np.zeros(T)
    if ADAPTIVE_AVAILABLE:
        try:
            result = adaptive_forecast(df, horizon=1)
            trend = result["x_hat"][:, 1]
            fc_returns[-len(trend):] = trend[-T:]
        except Exception:
            pass

    vol = pd.Series(returns).rolling(20).std().fillna(0.02).values

    for k in range(T):
        # Build state vector (wealth tracked below, not part of the LQR state)
        state = np.array([
            position,
            fc_returns[k],
            np.log(max(vol[k], 1e-6)),
        ])

        # Get optimal position change
        u = controller.optimal_position(state, max_pos=1.5)
        new_position = position + u

        # Transaction cost
        trade_cost = abs(u) * wealth * 0.001  # 10bps

        # P&L
        if k > 0:
            pnl = position * wealth * returns[k]
            wealth += pnl - trade_cost
            wealth = max(wealth, 1.0)

        trades[k] = u
        position = new_position
        positions[k] = position
        equity[k] = wealth

    return equity, positions, trades


# ============================================================
# Plotting
# ============================================================
def plot_loop_robustness(ticker, A, B, K, controller_name="LQR"):
    """
    Visual counterpart to compute_sv_robustness_margins/
    compute_sensitivity_peaks -- Wise's StabilityAnalysis2_for_students.m
    produces these as ~8 separate MATLAB figure windows (Nyquist, Bode
    mag, Bode phase, RD magnitude, SR magnitude, per-output Nyquist, S,
    T); collapsed here into one multi-panel figure, same convention as
    plot_controller() elsewhere in this file, so running this doesn't
    pop up a wall of blocking windows per ticker.

    Nothing here recomputes L(z) -- reuses the same omega/L arrays the
    numeric margin functions already produced, so the plot and the
    printed numbers in main() are guaranteed to agree.
    """
    rd_sr = compute_sv_robustness_margins(A, B, K)
    sens = compute_sensitivity_peaks(A, B, K)
    omega, L = rd_sr["omega"], rd_sr["L"]

    plt.style.use(PLOT_STYLE)
    fig = plt.figure(figsize=(15, 9))
    gs = GridSpec(2, 3, figure=fig, hspace=0.38, wspace=0.32)

    # Nyquist of L(z), with the classical -1 point and unit circle about -1
    ax0 = fig.add_subplot(gs[0, 0])
    ax0.plot(L.real, L.imag, color="royalblue", lw=1.5)
    dd = np.linspace(0, 2 * np.pi, 400)
    ax0.plot(np.cos(dd) - 1, np.sin(dd), "r--", lw=1, label="unit circle about -1")
    ax0.plot(-1, 0, "rx", ms=10, mew=2)
    ax0.set_title(f"{ticker} {controller_name} — Nyquist of L(z) at plant input")
    ax0.set_xlabel("Re(L)"); ax0.set_ylabel("Im(L)")
    ax0.legend(fontsize=7); ax0.grid(alpha=0.3); ax0.axis("equal")

    # Bode magnitude + phase
    ax1 = fig.add_subplot(gs[0, 1])
    ax1.semilogx(omega, 20 * np.log10(np.abs(L)), color="royalblue")
    ax1.axhline(0, color="gray", lw=1, ls="--")
    ax1.set_title("Bode magnitude — L(z)")
    ax1.set_xlabel("omega (rad/sample)"); ax1.set_ylabel("dB"); ax1.grid(alpha=0.3)

    ax2 = fig.add_subplot(gs[0, 2])
    ax2.semilogx(omega, np.degrees(np.unwrap(np.angle(L))), color="royalblue")
    ax2.axhline(-180, color="gray", lw=1, ls="--")
    ax2.set_title("Bode phase — L(z)")
    ax2.set_xlabel("omega (rad/sample)"); ax2.set_ylabel("deg"); ax2.grid(alpha=0.3)

    # Return Difference / Stability Robustness magnitude
    ax3 = fig.add_subplot(gs[1, 0])
    ax3.semilogx(omega, 20 * np.log10(np.abs(1.0 + L)), color="forestgreen",
                 label=f"min|1+L|={rd_sr['RDu_min']:.3f}")
    ax3.set_title("Return Difference |1+L(z)|")
    ax3.set_xlabel("omega (rad/sample)"); ax3.set_ylabel("dB")
    ax3.legend(fontsize=7); ax3.grid(alpha=0.3)

    ax4 = fig.add_subplot(gs[1, 1])
    with np.errstate(divide="ignore", invalid="ignore"):
        sr = np.abs(1.0 + 1.0 / L)
    ax4.semilogx(omega, 20 * np.log10(sr), color="darkorange",
                 label=f"min|1+1/L|={rd_sr['SRu_min']:.3f}")
    ax4.set_title("Stability Robustness |1+1/L(z)|")
    ax4.set_xlabel("omega (rad/sample)"); ax4.set_ylabel("dB")
    ax4.legend(fontsize=7); ax4.grid(alpha=0.3)

    # Sensitivity / complementary sensitivity
    ax5 = fig.add_subplot(gs[1, 2])
    ax5.semilogx(omega, 20 * np.log10(np.abs(sens["S"])), label=f"S, peak={sens['peak_S_dB']:.1f}dB")
    ax5.semilogx(omega, 20 * np.log10(np.abs(sens["T"])), label=f"T, peak={sens['peak_T_dB']:.1f}dB")
    ax5.set_title("Sensitivity S(z) / Complementary Sensitivity T(z)")
    ax5.set_xlabel("omega (rad/sample)"); ax5.set_ylabel("dB")
    ax5.legend(fontsize=7); ax5.grid(alpha=0.3)

    plt.suptitle(f"{ticker} — {controller_name} Loop Robustness at Plant Input "
                 f"(discrete port of Wise's StabilityAnalysis2_for_students.m)",
                 fontweight="bold")
    plt.tight_layout()
    plt.show()


def plot_controller(ticker, df, results_dict):
    plt.style.use(PLOT_STYLE)
    fig = plt.figure(figsize=(17, 11))
    gs = GridSpec(3, 2, figure=fig, hspace=0.40, wspace=0.30)
    colors = {"LQR": "royalblue", "RSLQR": "forestgreen", "H-inf": "tomato"}

    T = len(df["log_return"].dropna())
    dates = df.index[-T:]

    # [0,0:1] Equity curves
    ax0 = fig.add_subplot(gs[0, :])
    bh = df["close"].values[-T:] / df["close"].values[-T] * CAPITAL
    ax0.plot(dates, bh, color="gray", lw=1, alpha=0.5, label="Buy & Hold")
    for name, (eq, _, _, _) in results_dict.items():
        ax0.plot(dates, eq, lw=1.5, color=colors.get(name, "purple"), label=name)
    ax0.legend(fontsize=8)
    ax0.set_ylabel("Portfolio Value ($)")
    ax0.set_title(f"{ticker} — Optimal Control Equity Curves", fontsize=11)
    ax0.grid(alpha=0.3)

    # [1,0] Positions over time
    ax1 = fig.add_subplot(gs[1, 0])
    for name, (_, pos, _, _) in results_dict.items():
        ax1.plot(dates, pos, lw=1, color=colors.get(name, "purple"), label=name, alpha=0.8)
    ax1.axhline(0, color="gray", lw=0.5, ls="--")
    ax1.legend(fontsize=7)
    ax1.set_ylabel("Position (fraction)")
    ax1.set_title("Optimal Positions", fontsize=10)
    ax1.grid(alpha=0.3)

    # [1,1] Trades
    ax2 = fig.add_subplot(gs[1, 1])
    for name, (_, _, tr, _) in results_dict.items():
        ax2.plot(dates, tr, lw=0.5, color=colors.get(name, "purple"), alpha=0.6, label=name)
    ax2.axhline(0, color="gray", lw=0.5, ls="--")
    ax2.legend(fontsize=7)
    ax2.set_ylabel("Trade (Δposition)")
    ax2.set_title("Trade Activity", fontsize=10)
    ax2.grid(alpha=0.3)

    # [2,0] Closed-loop eigenvalues
    ax3 = fig.add_subplot(gs[2, 0])
    theta = np.linspace(0, 2 * np.pi, 100)
    ax3.plot(np.cos(theta), np.sin(theta), "k--", lw=0.8, alpha=0.4)
    for name in results_dict:
        ctrl = results_dict[name][3] if len(results_dict[name]) > 3 else None
        if ctrl and hasattr(ctrl, "stability"):
            eigs = ctrl.stability["A_cl_eigs"]
            ax3.scatter(eigs.real, eigs.imag, s=60, label=name,
                        color=colors.get(name, "purple"), edgecolors="white", zorder=5)
    ax3.set_xlim(-1.5, 1.5)
    ax3.set_ylim(-1.5, 1.5)
    ax3.set_aspect("equal")
    ax3.legend(fontsize=7)
    ax3.set_title("Closed-Loop Eigenvalues (|λ|<1 = stable)", fontsize=9)
    ax3.grid(alpha=0.3)

    # [2,1] Performance table
    ax4 = fig.add_subplot(gs[2, 1])
    ax4.axis("off")
    rows = []
    bh_ret = (bh[-1] / bh[0] - 1) * 100
    for name, (eq, _, _, _) in results_dict.items():
        ret = (eq[-1] / eq[0] - 1) * 100
        peak = np.maximum.accumulate(eq)
        dd = float(((eq - peak) / peak).min() * 100)
        rets = np.diff(eq) / eq[:-1]
        sr = float(np.mean(rets) / max(np.std(rets), 1e-8) * np.sqrt(365))   # crypto trades 24/7
        ctrl = results_dict[name][3] if len(results_dict[name]) > 3 else None
        stab = "Y" if ctrl and ctrl.stability["stable"] else "?"
        rows.append([name, f"{ret:+.1f}%", f"{dd:.1f}%", f"{sr:.2f}",
                     f"{ret-bh_ret:+.1f}%", stab])
    rows.append(["Buy & Hold", f"{bh_ret:+.1f}%", "-", "-", "-", "-"])
    table = ax4.table(cellText=rows,
                      colLabels=["Method", "Return", "MaxDD", "Sharpe", "Alpha", "Stable"],
                      loc="center", cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1.0, 1.6)
    ax4.set_title("Controller Performance", fontsize=10, pad=15)

    fig.suptitle(f"{ticker} — Optimal Position Control (LQR / RSLQR / H∞)",
                 fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.show()


# ============================================================
# Walk-Forward Controller Validation (regime-conditioned) —
# picks between LQR/RSLQR/H-inf the same way Script 26 picks between
# forecast models: out-of-sample, not by the in-sample "best final
# equity over the whole lookback" comparison main() prints below
# (that comparison re-solves each controller's gain from parameters
# estimated over the ENTIRE window and then asks which grew equity
# fastest over that same window -- exactly the kind of full-history
# hindsight Script 26/29's whole design otherwise avoids). Here, the
# gain is re-solved periodically using only data seen so far, and the
# result is scored separately per HMM regime (Script 15) so a
# controller can win specifically in trending vs. mean-reverting
# conditions rather than needing one controller to dominate overall.
# ============================================================
CONTROLLER_METHODS = ("lqr", "rslqr", "hinf")   # NOT "projective" -- see
    # solve_projective()'s docstring: verified mathematically correct
    # (retained eigenvalues match exactly) but empirically INERT for this
    # plant under both output-set choices tried (2026-07-21) -- Sharpe is
    # always exactly 0.0 (never trades at all), which would let it
    # accidentally "win" a regime by default whenever the other three
    # methods all have negative Sharpe (not a robust choice, just an
    # artifact of "never trade" beating "lose money"). Left available as
    # PositionController(method="projective") for direct experimentation,
    # just excluded from the live walk-forward selection pool.
CONTROLLER_REFIT_EVERY = 10     # trading days between gain re-solves
CONTROLLER_MIN_TRAIN   = 90     # min days of history before validation starts
CONTROLLER_MIN_REGIME_DAYS = 20  # min out-of-sample days in a regime to trust its winner


def _regime_state_series(df):
    """Full-length regime-id array aligned to df["log_return"].dropna()
    (i.e. same length/index as the `returns` array used everywhere else
    in this module), or None if Script 15 isn't available. Uses the same
    whole-history HMM fit Script 15's detect_regime() uses (not a
    per-day expanding refit -- that would mean an HMM refit at every one
    of ~250 trading days per ticker, for a label that's only used here
    to *bucket* an already-causal walk-forward P&L series by market
    condition, not to make any causal decision itself)."""
    if not REGIME_CTRL_AVAILABLE:
        return None
    try:
        features, valid = _build_regime_features(df)
        states, _ = _fit_hmm(features[valid])
        full = np.full(len(df), -1, dtype=int)
        full[valid] = states
        return_mask = df["log_return"].notna().values
        return full[return_mask]
    except Exception:
        return None


def walk_forward_validate_controllers(df, methods=CONTROLLER_METHODS,
                                       refit_every=CONTROLLER_REFIT_EVERY,
                                       min_train=CONTROLLER_MIN_TRAIN):
    """
    Out-of-sample comparison of LQR/RSLQR/H-inf. Every `refit_every`
    days, (alpha_fc, alpha_vol, beta_track) are re-estimated from data
    up to that day only (fit_ar1/calibrate_beta_track on the
    already-causal Kalman trend/vol series), each method's gain K is
    re-solved from that estimate, and the resulting policy trades the
    next `refit_every` days before being re-solved again -- so no
    method's gain is ever fit on data from the period it's scored on.

    Returns {"per_regime": {regime_id: {"best": method|None, "n_days": int,
    "sharpe": {method: float}}}, "overall": {method: {"ret_pct", "sharpe"}}}.
    "best" is None where fewer than CONTROLLER_MIN_REGIME_DAYS out-of-sample
    days were observed in that regime -- not enough evidence to trust a winner.
    """
    returns = df["log_return"].dropna().values
    T = len(returns)
    out = {"per_regime": {}, "overall": {}}
    if T < min_train + refit_every or not ADAPTIVE_AVAILABLE:
        return out

    fc_result = adaptive_forecast(df, horizon=1)
    trend_series = fc_result["x_hat"][:, 1]
    vol_series = fc_result["vol_series"]
    regimes = _regime_state_series(df)

    pos = {m: 0.0 for m in methods}
    wealth = {m: CAPITAL for m in methods}
    daily_ret = {m: np.full(T, np.nan) for m in methods}

    for block_start in range(min_train, T, refit_every):
        train_trend = trend_series[:block_start]
        train_vol = np.log(np.maximum(vol_series[:block_start], 1e-6))
        alpha_fc_hat = fit_ar1(train_trend)
        alpha_vol_hat = fit_ar1(train_vol)
        beta_track_hat = calibrate_beta_track(train_trend)
        A, B, _ = build_portfolio_ss(alpha_fc=alpha_fc_hat, alpha_vol=alpha_vol_hat)

        gains = {}
        controllers = {}
        for m in methods:
            kwargs = {"beta_track": beta_track_hat}
            if m == "rslqr":
                kwargs["rho"] = 0.5
            elif m == "hinf":
                kwargs["gamma"] = 2.0
            controllers[m] = PositionController(A, B, method=m, **kwargs)
            gains[m] = controllers[m].K

        block_end = min(block_start + refit_every, T)
        for k in range(block_start, block_end):
            log_vol_k = np.log(max(vol_series[k], 1e-6))
            for m in methods:
                state = np.array([pos[m], trend_series[k], log_vol_k])
                u = lqr_position(state, gains[m], max_pos=1.5)
                trade_cost = abs(u) * 0.001
                pnl_frac = pos[m] * returns[k] - trade_cost
                wealth[m] *= max(1.0 + pnl_frac, 1e-6)
                daily_ret[m][k] = pnl_frac
                pos[m] = pos[m] + u

    for m in methods:
        d = daily_ret[m]
        valid = d[min_train:]
        valid = valid[np.isfinite(valid)]
        sharpe = float(np.mean(valid) / max(np.std(valid), 1e-8) * np.sqrt(365)) if len(valid) else float("nan")
        out["overall"][m] = {"ret_pct": (wealth[m] / CAPITAL - 1) * 100, "sharpe": sharpe}

    # H-inf's margins from the LAST refit block -- a snapshot of the
    # current gain design's own robustness, not tied to any one regime
    # (margins are a property of the controller, not of which regime is
    # active). Used by crisis_pilot_eligible() to require H-inf actually
    # be robust, not just Sharpe-best, before trusting it in Crisis.
    hinf_margins = None
    if "hinf" in controllers:
        hinf_margins = {
            "gain_margin_range": controllers["hinf"].stability["gain_margin_range"],
            "phase_margin_deg": controllers["hinf"].stability["phase_margin_deg"],
        }

    # Robustness verdict per method, same LAST-refit-block snapshot basis
    # as hinf_margins above -- added 2026-08-05 after running
    # compute_sv_robustness_margins/compute_sensitivity_peaks across the
    # full universe found REAL, ticker-dependent H-inf fragility this
    # loop never saw before (APT: GM=1.3dB vs the 6dB minimum, peak
    # sensitivity 17dB; AVAX: GM=2.3dB; XRP: GM=5.6dB, all with gamma=2.0
    # fixed for every ticker) -- nothing before this stopped a FRAGILE
    # design from winning a regime on backtested Sharpe alone. Excluded
    # from `candidates` below the same way "projective" is already
    # hard-excluded from CONTROLLER_METHODS for being empirically inert
    # -- same category of problem, same fix.
    robustness_by_method = {
        m: controllers[m].stability["robustness_verdict"]["overall"] for m in methods
    }

    if regimes is not None and len(regimes) == T:
        for r in sorted(set(regimes[min_train:].tolist()) - {-1}):
            mask = (regimes == r)
            mask[:min_train] = False
            n_days = int(mask.sum())
            sharpes = {}
            for m in methods:
                d = daily_ret[m][mask]
                d = d[np.isfinite(d)]
                sharpes[m] = float(np.mean(d) / max(np.std(d), 1e-8) * np.sqrt(365)) if len(d) else float("nan")

            # Beating the day-count bar only gets a method considered; it
            # additionally has to beat the runner-up by a margin a moving-block
            # bootstrap CI on the daily paired return difference can't
            # attribute to noise (see moving_block_bootstrap_ci) -- a Sharpe
            # ranking over a modest regime-day sample is exactly the kind of
            # point-estimate edge that can vanish under resampling.
            best, edge_ci = None, None
            candidates = {m: s for m, s in sharpes.items()
                          if np.isfinite(s) and robustness_by_method.get(m) != "FRAGILE"}
            if n_days >= CONTROLLER_MIN_REGIME_DAYS and candidates:
                ranked = sorted(candidates, key=lambda m: candidates[m], reverse=True)
                top = ranked[0]
                if len(ranked) >= 2 and BOOTSTRAP_AVAILABLE:
                    runner_up = ranked[1]
                    d_top, d_runner = daily_ret[top][mask], daily_ret[runner_up][mask]
                    pair_mask = np.isfinite(d_top) & np.isfinite(d_runner)
                    lo, hi, _ = moving_block_bootstrap_ci(d_top[pair_mask] - d_runner[pair_mask],
                                                           ci=SIGNIFICANCE_CI)
                    edge_ci = [lo, hi]
                    if np.isfinite(lo) and lo > 0:
                        best = top
                else:
                    best = top   # only one finite candidate, or bootstrap unavailable

            # String key: matches the type json.load() hands back on every
            # subsequent (disk-cached) read -- a fresh, uncached result must
            # be keyed identically to a round-tripped one, or the very call
            # that just computed it fails its own str(regime_id) lookup below.
            out["per_regime"][str(int(r))] = {"best": best, "n_days": n_days, "sharpe": sharpes,
                                               "edge_ci": edge_ci, "hinf_margins": hinf_margins,
                                               "robustness": robustness_by_method}

    return out


CONTROLLER_CACHE_PATH = os.path.join(CACHE_DIR, "controller_walkforward_best.json")
CONTROLLER_CACHE_TTL_HOURS = 24.0


def _get_or_refresh_controller_cache(ticker: str, df,
                                      ttl_hours: float = CONTROLLER_CACHE_TTL_HOURS) -> dict:
    """Shared cache-fetch-or-refresh step behind get_cached_best_controller
    and crisis_pilot_eligible, so both read the same underlying
    walk-forward result (one validation run/ticker/ttl_hours, not two).
    Returns the per_regime dict directly (see data_loader.get_or_refresh_cache)."""
    def _compute():
        try:
            result = walk_forward_validate_controllers(df)
        except Exception:
            result = {"per_regime": {}}
        return result.get("per_regime", {})
    return get_or_refresh_cache(CONTROLLER_CACHE_PATH, ttl_hours, _compute, key=ticker)


def get_cached_best_controller(ticker: str, df, regime_id: int, fallback: str = "lqr",
                                ttl_hours: float = CONTROLLER_CACHE_TTL_HOURS) -> str:
    """Which controller (lqr/rslqr/hinf) has walk-forward-beaten the
    others FOR THIS REGIME, re-validated at most once per ttl_hours per
    ticker (mirrors Script 26's get_cached_best_model). Falls back to
    `fallback` if Script 15/20 are unavailable, there isn't enough
    out-of-sample history yet, or nothing has beaten LQR by enough days
    of evidence in this regime."""
    per_regime = _get_or_refresh_controller_cache(ticker, df, ttl_hours=ttl_hours)
    regime_entry = per_regime.get(str(regime_id))
    if not regime_entry or not regime_entry.get("best"):
        return fallback
    return regime_entry["best"]


def is_best_controller_cached(ticker: str, ttl_hours: float = CONTROLLER_CACHE_TTL_HOURS) -> bool:
    """True if get_cached_best_controller(ticker, ...) would return
    instantly (a fresh cache hit) rather than trigger
    walk_forward_validate_controllers()'s Kalman forecast + LQR/RSLQR/
    H-inf block-refit loop. Mirrors 16_backtesting.py's
    is_quantile_timeframe_cached() / Script 25's is_ml_timeframe_cached()
    / Script 26's is_best_model_cached() -- same reason: bounding how many
    NEW (cache-miss) sweeps 30_live_executor.py's per-ticker loop runs per
    --loop cycle. Never raises -- a corrupt/missing cache file just means
    "not cached." """
    try:
        cache = load_json_cache(CONTROLLER_CACHE_PATH)
        entry = cache.get(ticker)
        if not entry:
            return False
        # 2026-09-16: was pd.Timestamp.now().timestamp() -- same bug data_loader.py's
        # own cache already had fixed. See clock.py's own docstring.
        return (clock.utc_now_epoch() - entry.get("ts", 0)) / 3600 < ttl_hours
    except Exception:
        return False


# ============================================================
# Crisis-Regime Pilot — Script 17's regime_id==2 (Crisis) is a blanket
# no-trade gate: even a walk-forward-validated controller never gets a
# chance to size a position there. This is a narrow, opt-in relaxation
# of that gate, NOT a general "trust the backtest" move -- eligibility
# requires both a much larger out-of-sample sample than the
# CONTROLLER_MIN_REGIME_DAYS bar used for the routine LQR/RSLQR/H-inf
# leverage modulator, AND that H-inf specifically (never LQR/RSLQR) is
# the validated winner, since H-inf is the one method actually designed
# to bound worst-case disturbance response -- the property that matters
# in a regime defined by top-quartile realized volatility. Script 17's
# calc_leverage() already forces exactly 1x for any Crisis-regime trade via
# its own regime_cap/floor, so no separate pilot leverage cap is needed there.
# ============================================================
CRISIS_REGIME_ID = 2
CRISIS_PILOT_MIN_DAYS_MULTIPLE = 2   # Crisis pilot needs this many times the routine evidence bar
CRISIS_PILOT_MIN_DAYS = CONTROLLER_MIN_REGIME_DAYS * CRISIS_PILOT_MIN_DAYS_MULTIPLE

# Minimum acceptable H-inf gain margin range, checked in ADDITION to the
# Sharpe-based "hinf won" verdict below (2026-07-21) -- H-infinity's entire
# justification is worst-case robustness, not average risk-adjusted return,
# so a Sharpe win alone doesn't actually validate what H-inf is FOR. Reuses
# plant_gain_margin()'s own framing (tolerate execution gain uncertainty --
# broker slippage, partial fills, latency, fee drag -- from k=1 nominal):
# require the stable k-interval to span at least [0.5, 2.0], i.e. survive
# at least a 2x gain shortfall AND a 2x gain overshoot before the closed
# loop goes unstable. Not a new invented number -- the same execution-
# quality framing plant_gain_margin()'s own docstring already uses.
CRISIS_PILOT_MIN_GAIN_MARGIN_LOWER = 0.5
CRISIS_PILOT_MIN_GAIN_MARGIN_UPPER = 2.0


def crisis_pilot_eligible(ticker: str, df, min_days: int = CRISIS_PILOT_MIN_DAYS):
    """Returns (eligible: bool, regime_entry: dict). eligible is True only
    when the Crisis regime's walk-forward winner is H-inf, backed by at
    least `min_days` out-of-sample trading days for this ticker, AND
    H-inf's own gain margin (captured alongside the walk-forward result --
    see walk_forward_validate_controllers()'s hinf_margins) clears
    CRISIS_PILOT_MIN_GAIN_MARGIN_LOWER/_UPPER. Sharpe alone no longer
    green-lights the Crisis pilot -- see this constant's own comment for
    why that's not enough to trust H-inf specifically."""
    try:
        per_regime = _get_or_refresh_controller_cache(ticker, df)
    except Exception:
        return False, {}
    regime_entry = per_regime.get(str(CRISIS_REGIME_ID), {})
    sharpe_eligible = (regime_entry.get("best") == "hinf"
                       and regime_entry.get("n_days", 0) >= min_days)
    if not sharpe_eligible:
        return False, regime_entry

    margins = regime_entry.get("hinf_margins") or {}
    gm_range = margins.get("gain_margin_range") or {}
    lower, upper = gm_range.get("lower"), gm_range.get("upper")
    margin_ok = (lower is not None and upper is not None
                 and lower <= CRISIS_PILOT_MIN_GAIN_MARGIN_LOWER
                 and upper >= CRISIS_PILOT_MIN_GAIN_MARGIN_UPPER)
    return margin_ok, regime_entry


# ============================================================
# Public API for Script 17
# ============================================================
def get_optimal_position(df, method="lqr", ticker=None, regime_id=None):
    """
    Returns optimal position fraction and controller diagnostics
    for use by the trade planner. If `ticker` and `regime_id` are given,
    the controller method is chosen by walk-forward validated,
    regime-conditioned selection (see get_cached_best_controller) instead
    of always using `method` -- `method` becomes the fallback for when
    that selection can't run or hasn't got enough evidence yet.
    """
    resolved_method = method
    if ticker is not None and regime_id is not None:
        try:
            resolved_method = get_cached_best_controller(ticker, df, regime_id, fallback=method)
        except Exception:
            resolved_method = method

    # Per-ticker system ID -- same calibration as main()'s backtest path,
    # so Script 17's live sizing isn't silently running a different
    # config than what was actually validated (see fit_ar1 /
    # calibrate_beta_track docstrings).
    alpha_fc_hat, alpha_vol_hat, beta_track_hat = 0.85, 0.92, 500.0
    if ADAPTIVE_AVAILABLE:
        try:
            fc_result = adaptive_forecast(df, horizon=1)
            trend_series = fc_result["x_hat"][:, 1]
            vol_series = fc_result["vol_series"]
            alpha_fc_hat = fit_ar1(trend_series)
            alpha_vol_hat = fit_ar1(np.log(np.maximum(vol_series, 1e-6)))
            beta_track_hat = calibrate_beta_track(trend_series)
        except Exception:
            pass

    A, B, C = build_portfolio_ss(alpha_fc=alpha_fc_hat, alpha_vol=alpha_vol_hat)
    ctrl = PositionController(A, B, method=resolved_method, beta_track=beta_track_hat)

    returns = df["log_return"].dropna().values
    vol = float(pd.Series(returns).rolling(20).std().iloc[-1])
    fc = float(pd.Series(returns).rolling(10).mean().iloc[-1])

    state = np.array([0.0, fc, np.log(max(vol, 1e-6))])
    opt_pos = ctrl.optimal_position(state)

    return {
        "position_frac": float(opt_pos),
        "method": resolved_method,
        "stable": ctrl.stability["stable"],
        "spectral_radius": ctrl.stability["spectral_radius"],
        "settling_time": ctrl.stability["settling_time"],
        "gain_K": ctrl.K.flatten().tolist(),
        "gain_margin_db": ctrl.stability["gain_margin_db"],
        "phase_margin_deg": ctrl.stability["phase_margin_deg"],
        "gain_margin_range": ctrl.stability["gain_margin_range"],
    }


# ============================================================
# Main
# ============================================================
def main():
    print("=" * 65)
    print("OPTIMAL POSITION CONTROL")
    print("LQR | RSLQR | H-infinity | Lyapunov Verification")
    print("=" * 65)

    assets_data = load_all_assets(period_days=LOOKBACK_DAYS)
    summary = []

    for ticker, df in assets_data.items():
        print(f"\n{'─'*50}")
        print(f"  {ticker}   {format_price(df['close'].iloc[-1])}")
        print(f"{'─'*50}")

        try:
            # Per-ticker system ID: fit alpha_fc/alpha_vol and calibrate
            # beta_track from this ticker's own Kalman-filtered trend/vol
            # series, instead of the fixed defaults shared by every ticker
            # (see fit_ar1 / calibrate_beta_track docstrings -- crypto's
            # per-ticker vol spans 29%-151% annualized in this universe,
            # too wide for one shared constant to serve well).
            alpha_fc_hat, alpha_vol_hat, beta_track_hat = 0.85, 0.92, 500.0
            if ADAPTIVE_AVAILABLE:
                try:
                    fc_result = adaptive_forecast(df, horizon=1)
                    trend_series = fc_result["x_hat"][:, 1]
                    vol_series = fc_result["vol_series"]
                    alpha_fc_hat = fit_ar1(trend_series)
                    alpha_vol_hat = fit_ar1(np.log(np.maximum(vol_series, 1e-6)))
                    beta_track_hat = calibrate_beta_track(trend_series)
                except Exception:
                    pass
            print(f"  System ID: alpha_fc={alpha_fc_hat:.3f} (fixed default 0.85)  "
                  f"alpha_vol={alpha_vol_hat:.3f} (fixed default 0.92)  "
                  f"beta_track={beta_track_hat:.1f} (fixed default 500.0)")

            A, B, C = build_portfolio_ss(alpha_fc=alpha_fc_hat, alpha_vol=alpha_vol_hat)
            results = {}

            for name, method, kwargs in [
                ("LQR", "lqr", {"beta_track": beta_track_hat}),
                ("RSLQR", "rslqr", {"beta_track": beta_track_hat, "rho": 0.5}),
                ("H-inf", "hinf", {"beta_track": beta_track_hat, "gamma": 2.0}),
            ]:
                ctrl = PositionController(A, B, method=method, **kwargs)
                eq, pos, tr = simulate_controller(df, ctrl)
                results[name] = (eq, pos, tr, ctrl)

                ret = (eq[-1] / eq[0] - 1) * 100
                stab = ctrl.stability
                gm = f"{stab['gain_margin_db']:.1f}dB" if stab['gain_margin_db'] is not None else "n/a"
                pm = f"{stab['phase_margin_deg']:.0f}deg" if stab['phase_margin_deg'] is not None else "n/a"
                gmr = stab["gain_margin_range"]
                gm_band = (f"[{gmr['lower']:.2f}x,{gmr['upper']:.2f}x]"
                           if gmr.get("lower") is not None else "UNSTABLE AT NOMINAL")
                print(f"  {name:<8}: ret={ret:+.1f}%  "
                      f"stable={'Y' if stab['stable'] else 'N'}  "
                      f"rho={stab['spectral_radius']:.4f}  "
                      f"settling={stab['settling_time']}d  "
                      f"GM={gm}  PM={pm}  execution_gain_stable={gm_band}  "
                      f"K={ctrl.K.flatten().round(4).tolist()}")
                if stab["RDu_min"] is not None:
                    srp = f"{stab['SRu_phase_deg']:.0f}deg" if stab["SRu_phase_deg"] is not None else "n/a"
                    print(f"           SV margins: RDu_min={stab['RDu_min']:.3f} "
                          f"(gGM=[{stab['RDu_nGM_dB']:.1f},{stab['RDu_pGM_dB']:.1f}]dB "
                          f"+/-{stab['RDu_phase_deg']:.0f}deg)  "
                          f"SRu_min={stab['SRu_min']:.3f} (+/-{srp})  "
                          f"peakS={stab['peak_S_dB']:.1f}dB  peakT={stab['peak_T_dB']:.1f}dB")
                    v = stab["robustness_verdict"]
                    rd_ok = stab["rd_construction_ok"]
                    rd_flag = "" if rd_ok else "  !! RD SIGN-ERROR CHECK FAILED, DO NOT TRUST THESE MARGINS !!"
                    print(f"           Verdict: {v['overall']}  "
                          f"(RDu={v['RDu_min']} SRu={v['SRu_min']} "
                          f"GM={v['gain_margin']} PM={v['phase_margin']} "
                          f"[{v['margin_source']}]  peakS={v['peak_S']} peakT={v['peak_T']})"
                          f"{rd_flag}")

            bh = (df["close"].iloc[-1] / df["close"].iloc[0] - 1) * 100
            print(f"  {'B&H':<8}: ret={bh:+.1f}%")

            best = max(results.items(), key=lambda x: x[1][0][-1])
            summary.append({
                "Ticker": ticker, "Best": best[0],
                "Ret%": f"{(best[1][0][-1]/CAPITAL-1)*100:+.1f}",
                "BH%": f"{bh:+.1f}",
                "Stable": "Y" if best[1][3].stability["stable"] else "N",
            })

            plot_controller(ticker, df, results)
            plot_loop_robustness(ticker, best[1][3].A, best[1][3].B, best[1][3].K,
                                  controller_name=best[0])

        except Exception as e:
            print(f"  Error: {e}")

    if summary:
        print("\n" + "=" * 65)
        print("OPTIMAL CONTROL SUMMARY")
        print("=" * 65)
        print(pd.DataFrame(summary).to_string(index=False))

    print("\nOptimal control complete.")


if __name__ == "__main__":
    main()
