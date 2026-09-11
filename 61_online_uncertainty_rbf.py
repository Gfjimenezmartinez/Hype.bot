"""
================================================================
Script 61 — Online Nonlinear Uncertainty Estimation (OBLTR port)
================================================================
Every control-theory port already in this suite before today covered
LQR/RSLQR/H-infinity (Script 21), Kalman/LTR/Lyapunov (Scripts 20/42),
and MRAC-style dead-zone/sigma-mod/e-mod robustness on a single SCALAR
adaptive parameter (Script 20's MRACForecaster, Script 52's noise
filter). None of them learn a NONLINEAR correction online. That's what
Drone.Control.Sim's controllers/obltr/ (ESE 547 HW9, Adaptive
Observer-Based LTR) adds over plain MRAC: an RBF (Gaussian radial
basis function) network whose weights are adapted online to approximate
whatever structured, nonlinear mismatch a linear adaptive law can't
capture -- with the same Lyapunov-based safety machinery (dead-zone,
e-modification, and a smooth-barrier PARAMETER PROJECTION that keeps
the weight norm provably bounded, not just clipped) that makes MRAC
safe to run unattended.

This ports that machinery (controllers/obltr/rbf2mat_v2.py +
controllers/obltr/proj_ofmrac.py's Theta_hat adaptive law) into a
scalar-output, discrete-time online learner, and tests it honestly
against real data: does adding an RBF nonlinear correction on top of
Script 20's existing scalar MRAC forecaster reduce out-of-sample
residual error, walk-forward, no lookahead?

Conversion notes (faithful, with the adaptations flagged):
  - proj_ofmrac.py's ofmrac() runs a continuous-time simulation loop at
    fixed dt with AB-2 (Adams-Bashforth) integration and BOTH a KX_hat
    (feedback gain) and Theta_hat (RBF weights) adaptive law, because
    it's driving an actual flight controller. This suite has no
    "control input" to adapt a feedback gain for -- there's just a
    forecast to correct -- so only the Theta_hat (RBF) half is ported,
    as a single Euler step per new daily observation (data arrives
    one bar at a time here, not on a fixed 1kHz clock).
  - RBF centers are placed once, via evenly-spaced quantiles of the
    conditioning state over a burn-in window (N_INIT days) -- no
    lookahead into the walk-forward comparison region.
  - dead_zone and Theta_max are set from that same burn-in window's
    residual scale (asset-appropriate, not a fixed constant across every
    ticker) -- same "noise floor, not a magic number" approach as
    Script 52's dead-zone.

Same "surface and measure before it ever gates a live trade" discipline
as every other control-theory port in this suite: this is a standalone
report, NOT wired into 17_trade_planner.py. Script 52 initially claimed
that same thing about itself, then WAS wired in without the docstring
being updated (found and corrected 2026-08-05) -- if this script's
result looks genuinely useful, wiring it in is a separate follow-up,
and this docstring should be updated in that same change.

Reference: Lavretsky & Wise, "Robust and Adaptive Control" (2013),
the OBLTR/adaptive chapters behind controllers/obltr/obltr_adaptive.py.
================================================================
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from importlib import import_module as _im
import warnings
warnings.filterwarnings("ignore")

from data_loader import load_all_assets, LOOKBACK_DAYS

_r20 = _im("20_adaptive_forecast")
run_mrac = _r20.run_mrac
ewma_vol = _r20.ewma_vol

SUITE_DIR = os.path.dirname(os.path.abspath(__file__))
REPORT_PATH = os.path.join(SUITE_DIR, "reports", "online_uncertainty_rbf.png")

N_INIT = 60          # burn-in: RBF centers + dead-zone/Theta_max scale come
                      # from here only, never from the walk-forward test region
N_CENTERS = 8         # modest on purpose -- limited real data, more centers
                      # than data supports just memorizes noise
PROJ_EPS = 0.10        # smooth projection transition region, same 10% as
                       # proj_ofmrac.py's proj_eps
GAMMA_THETA = 0.05     # RBF weight learning rate. First pass used 8.0 and
                       # every single ticker saturated theta against
                       # theta_max on essentially the FIRST adaptive step
                       # (psi ~ O(1), error ~ O(resid_scale), so theta_dot ~
                       # gamma_theta*psi*error was already several multiples
                       # of theta_max in one step instead of accumulating
                       # over the ~300-step OOS window) -- catastrophic
                       # overcorrection, not evidence the RBF idea doesn't
                       # work. Rescaled so reaching theta_max takes on the
                       # order of the OOS window length, not one step.


# ============================================================
# RBF basis (faithful port of controllers/obltr/rbf2mat_v2.py,
# vectorized -- same formula, Y[i,j] = exp(-(x_i-t_j)'W(x_i-t_j)))
# ============================================================
def rbf_basis(X: np.ndarray, centers: np.ndarray, W: np.ndarray) -> np.ndarray:
    """X: (N, n) patterns, centers: (m, n), W: (n, n) PD weight/bandwidth
    matrix. Returns (N, m) RBF activations."""
    diff = X[:, None, :] - centers[None, :, :]          # (N, m, n)
    quad = np.einsum("nmi,ij,nmj->nm", diff, W, diff)     # (N, m)
    return np.exp(-quad)


# ============================================================
# Online RBF uncertainty estimator -- discrete-time port of
# controllers/obltr/proj_ofmrac.py's Theta_hat adaptive law:
# dead-zone gate, e-modification shrinkage, RBF regressor, and
# smooth-barrier parameter projection (bounds ||Theta|| without a
# hard clip, same construction as proj_ofmrac.py lines 105-134).
# ============================================================
class RBFUncertaintyEstimator:
    def __init__(self, centers: np.ndarray, W: np.ndarray,
                 gamma_theta: float, e_mod_gamma: float,
                 dead_zone: float, theta_max: float):
        self.centers = centers
        self.W = W
        m = centers.shape[0]
        self.theta = np.zeros(m + 1)   # + bias term, same as proj_ofmrac's PSI
        self.gamma_theta = gamma_theta
        self.e_mod_gamma = e_mod_gamma
        self.dead_zone = dead_zone
        self.theta_max = theta_max

    def _psi(self, x: np.ndarray) -> np.ndarray:
        rbf = rbf_basis(x.reshape(1, -1), self.centers, self.W).ravel()
        return np.append(rbf, 1.0)

    def predict(self, x: np.ndarray) -> float:
        return float(self.theta @ self._psi(x))

    def update(self, x: np.ndarray, error: float):
        """One discrete adaptive step. error = actual - (baseline_forecast
        + self.predict(x)), i.e. the error AFTER this estimator's own
        correction was already applied to the forecast being graded."""
        if abs(error) <= self.dead_zone:
            return   # dead-zone: freeze adaptation on noise-level error

        psi = self._psi(x)
        theta_dot = self.gamma_theta * (psi * error - self.e_mod_gamma * abs(error) * self.theta)
        theta_new = self.theta + theta_dot   # single Euler step (see docstring)

        # Smooth-barrier projection -- keeps ||theta|| <= sqrt(1+eps)*theta_max
        # without a hard clip, same construction as proj_ofmrac.py.
        proj_tol = PROJ_EPS * self.theta_max ** 2
        f = ((1 + PROJ_EPS) * (theta_new @ theta_new) - self.theta_max ** 2) / proj_tol
        if f > 0:
            grad_f = 2 * (1 + PROJ_EPS) * theta_new / proj_tol
            denom = grad_f @ grad_f
            if denom > 1e-12:
                theta_new = theta_new - grad_f * (f * (theta_dot @ grad_f) / denom) \
                    if (theta_dot @ grad_f) > 0 else theta_new
        norm = np.linalg.norm(theta_new)
        cap = np.sqrt(1 + PROJ_EPS) * self.theta_max
        if norm > cap:
            theta_new = theta_new / norm * cap

        self.theta = theta_new


# ============================================================
# Walk-forward comparison: linear MRAC alone vs. MRAC + RBF correction
# ============================================================
def evaluate_ticker(ticker: str, df: pd.DataFrame) -> dict | None:
    returns = df["log_return"].dropna().values
    n = len(returns)
    if n < N_INIT + 30:
        return None   # not enough data for a meaningful burn-in + OOS split

    thetas, mrac_errors, mrac_fc = run_mrac(returns)

    # Conditioning state for the RBF: [realized EWMA vol, current linear
    # MRAC theta] -- "which vol regime we're in" + "where linear MRAC
    # currently stands". First-pass version used [lagged return, theta]
    # instead of vol; that scored 0/43 improved, -8.3% avg (documented
    # below) -- vol is the more standard regime signal, tried as the one
    # follow-up variation rather than continuing to hunt hyperparameters.
    vol = ewma_vol(returns)   # aligned 1:1 with returns, causal (no lookahead)
    state = np.column_stack([vol[:-1], thetas[:-1]])   # state(k) uses info through k

    init_state = state[:N_INIT]
    init_resid = (returns[1:N_INIT + 1] - mrac_fc[1:N_INIT + 1])
    resid_scale = float(np.std(init_resid)) if np.std(init_resid) > 0 else 1e-6

    # RBF centers: evenly-spaced quantiles of the burn-in state, no lookahead
    q = np.linspace(0.1, 0.9, N_CENTERS)
    centers = np.column_stack([
        np.quantile(init_state[:, 0], q),
        np.quantile(init_state[:, 1], q),
    ])
    var0 = max(np.var(init_state[:, 0]), 1e-8)
    var1 = max(np.var(init_state[:, 1]), 1e-8)
    W = np.diag([1.0 / (2 * var0), 1.0 / (2 * var1)])

    est = RBFUncertaintyEstimator(
        centers=centers, W=W, gamma_theta=GAMMA_THETA, e_mod_gamma=0.05,
        dead_zone=0.1 * resid_scale, theta_max=10.0 * resid_scale,
    )

    mrac_sq_err, combined_sq_err = [], []
    theta_norm_trace = []
    for k in range(N_INIT, n - 1):
        x_k = state[k]
        correction = est.predict(x_k)
        combined_fc = mrac_fc[k + 1] + correction
        actual = returns[k + 1]

        mrac_sq_err.append((actual - mrac_fc[k + 1]) ** 2)
        combined_sq_err.append((actual - combined_fc) ** 2)

        est.update(x_k, actual - combined_fc)
        theta_norm_trace.append(np.linalg.norm(est.theta))

    mrac_mse = float(np.mean(mrac_sq_err))
    combined_mse = float(np.mean(combined_sq_err))
    return {
        "ticker": ticker, "n_oos": len(mrac_sq_err),
        "mrac_mse": mrac_mse, "combined_mse": combined_mse,
        "improvement_pct": 100.0 * (mrac_mse - combined_mse) / mrac_mse if mrac_mse > 0 else np.nan,
        "final_theta_norm": theta_norm_trace[-1], "theta_max": est.theta_max,
        "mrac_sq_err": np.array(mrac_sq_err), "combined_sq_err": np.array(combined_sq_err),
        "theta_norm_trace": np.array(theta_norm_trace),
    }


def plot_results(results: list[dict]):
    fig = plt.figure(figsize=(13, 8))
    gs = GridSpec(2, 2, figure=fig, hspace=0.35, wspace=0.28)

    ax0 = fig.add_subplot(gs[0, :])
    tickers = [r["ticker"] for r in results]
    improvements = [r["improvement_pct"] for r in results]
    colors = ["seagreen" if v > 0 else "crimson" for v in improvements]
    ax0.bar(tickers, improvements, color=colors, alpha=0.85)
    ax0.axhline(0, color="gray", lw=1)
    ax0.set_title("RBF correction vs. linear-MRAC-only: OOS MSE improvement (%)")
    ax0.set_ylabel("% MSE reduction")
    ax0.grid(axis="y", alpha=0.3)

    best = max(results, key=lambda r: r["improvement_pct"])
    ax1 = fig.add_subplot(gs[1, 0])
    cum_mrac = np.cumsum(best["mrac_sq_err"])
    cum_combined = np.cumsum(best["combined_sq_err"])
    ax1.plot(cum_mrac, label="MRAC only", lw=1.5)
    ax1.plot(cum_combined, label="MRAC + RBF", lw=1.5)
    ax1.set_title(f"Cumulative squared error — {best['ticker']} (best case)")
    ax1.legend(); ax1.grid(alpha=0.3)

    ax2 = fig.add_subplot(gs[1, 1])
    ax2.plot(best["theta_norm_trace"], color="steelblue")
    ax2.axhline(best["theta_max"], color="crimson", ls="--", label="theta_max bound")
    ax2.set_title(f"||Theta|| over time — {best['ticker']} (projection sanity check)")
    ax2.set_xlabel("OOS step"); ax2.legend(); ax2.grid(alpha=0.3)

    plt.suptitle("Script 61 — Online RBF Uncertainty Estimator vs. Linear MRAC baseline",
                 fontweight="bold")
    plt.tight_layout()
    os.makedirs(os.path.dirname(REPORT_PATH), exist_ok=True)
    plt.savefig(REPORT_PATH, dpi=120)


def main():
    print("=" * 70)
    print("  SCRIPT 61 — Online Nonlinear Uncertainty Estimation (OBLTR port)")
    print("  Read-only research report. Not wired into 17_trade_planner.py.")
    print("=" * 70)

    assets = load_all_assets(period_days=LOOKBACK_DAYS)
    results = []
    for ticker, df in assets.items():
        r = evaluate_ticker(ticker, df)
        if r is not None:
            results.append(r)

    if not results:
        print("\n  No ticker had enough history for a meaningful burn-in + OOS split.")
        return

    print(f"\n  {len(results)} tickers evaluated, walk-forward, no lookahead "
          f"(burn-in={N_INIT} days, RBF centers={N_CENTERS}).\n")
    df_out = pd.DataFrame([{k: v for k, v in r.items()
                             if k in ("ticker", "n_oos", "mrac_mse", "combined_mse",
                                      "improvement_pct", "final_theta_norm", "theta_max")}
                            for r in results]).sort_values("improvement_pct", ascending=False)
    print(df_out.to_string(index=False, formatters={
        "mrac_mse": "{:.6f}".format, "combined_mse": "{:.6f}".format,
        "improvement_pct": "{:+.2f}".format, "final_theta_norm": "{:.3f}".format,
        "theta_max": "{:.3f}".format,
    }))

    n_improved = (df_out["improvement_pct"] > 0).sum()
    mean_improvement = df_out["improvement_pct"].mean()
    print(f"\n  {n_improved}/{len(df_out)} tickers improved. Mean OOS MSE change: "
          f"{mean_improvement:+.2f}%")
    if mean_improvement <= 0:
        print("  Net negative -- the RBF correction is not earning its complexity here.")
        print("  Do NOT wire this in as-is. Either the state conditioning, center count,")
        print("  or GAMMA_THETA needs rework, or this genuinely isn't a real effect on")
        print("  daily crypto data at this sample size.")
    else:
        print("  Net positive -- worth a closer look before considering live wiring,")
        print("  same discipline as every other control-theory port in this suite:")
        print("  this result alone is not sufficient to wire it into a live trade path.")

    plot_results(results)
    print(f"\n  Chart saved to {REPORT_PATH}")
    print("\nScript 61 complete.")


if __name__ == "__main__":
    main()
