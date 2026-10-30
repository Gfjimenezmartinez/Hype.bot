"""
================================================================
Script 52 — Control-Theory Noise Filtering for Forecasts
================================================================
Ported from the sibling Stocks.Quant.Main.3 project's
control_noise_filtering.py -- a control-theory noise-filtering suite
this project (Crypto.Quant.AI) has nothing equivalent to. Applies MRAC
robustness modifications from aeronautical control theory to noise
reduction in the forecast engine. Pure math on forecasts/errors --
asset-class-agnostic, ports unchanged.

Directly ports four concepts from control design:

  1. DEAD-ZONE: freeze adaptation when |error| < noise_floor
     -> Applied to (a) trading signals and (b) model parameter updates
     -> Prevents random-walk drift of estimates from gust-like errors

  2. sigma-MOD: exponential shrinkage toward zero (ridge regularization)
     -> what[t+1] = (1-sigma*dt)*what[t] + Gamma*dt*update
     -> Prevents overconfident point estimates on noisy data

  3. e-MOD: error-proportional shrinkage (adaptive sigma-mod)
     -> sigma proportional to recent_OOS_error
     -> Model stops believing itself when it's wrong, automatically

  4. NOISE-TO-TRADE: falsification test on null-distribution
     -> Generate null paths (no signal) and count trades
     -> Answer: how much turnover does your pipeline create from pure noise?

Reference:
  • Lavretsky & Wise, "Robust and Adaptive Control" (2013), Ch 4-5

STATUS (corrected 2026-08-05 -- this docstring previously claimed the
opposite): IS wired into the live trading path. 17_trade_planner.py
imports ControlFilteredForecast and uses control_result["should_trade"]
+ control_result["adaptive_lambda"] to gate/scale conviction (see that
file's control_weight block). Found stale during an audit of which of
this suite's control-theory ports actually reach a live trade vs. which
are still standalone research -- if you touch this file's live-wiring
behavior, update 17_trade_planner.py's usage in the same change, not
just this comment.
================================================================
"""

import numpy as np
import pandas as pd
from typing import Tuple, Dict, List, Optional
import warnings
warnings.filterwarnings("ignore")


# ============================================================
# 1. DEAD-ZONE LAYER
# ============================================================
class DeadZoneController:
    """
    Freeze forecasts and model updates when innovation is within noise floor.

    In control theory, dead-zone prevents integrator windup from gust-like
    disturbances. Here, it prevents models from fitting on noise.

    Parameters:
      • trading_threshold: only trade when |forecast| > k × forecast_error_std
      • estimation_threshold: only update params when |error| > threshold
    """

    def __init__(self, trading_threshold: float = 1.5,
                 estimation_threshold: float = 1.0):
        self.trading_threshold = trading_threshold
        self.estimation_threshold = estimation_threshold
        self.recent_errors = []

    def update_error_history(self, errors: np.ndarray, window: int = 30):
        """Track recent OOS errors to calibrate dead zone adaptively."""
        self.recent_errors = list(errors[-window:])

    def noise_floor(self) -> float:
        """Estimate noise floor as median absolute error."""
        if not self.recent_errors:
            return 0.01  # default fallback
        return float(np.median(np.abs(self.recent_errors)))

    def should_trade(self, forecast: float, forecast_error_std: float) -> Tuple[bool, float]:
        """
        Return (should_trade, thresholded_forecast).

        Trading gate: only trade if |forecast| > k × σ_forecast_error
        This is the quantitative version of "trade only signal extremes."
        """
        threshold = self.trading_threshold * forecast_error_std
        should_trade = abs(forecast) > threshold
        # If trading, keep the forecast; else zero it (no position).
        thresholded_fc = forecast if should_trade else 0.0
        return should_trade, thresholded_fc

# ============================================================
# 2. σ-MOD SHRINKAGE LAYER
# ============================================================
class SigmaMod:
    """
    Exponential shrinkage of forecast coefficients toward zero (ridge reg).

    Discrete form:  weight[t] = (1 - σ·Δt) * weight[t-1] + γ·Δt·update

    In MRAC, this prevents parameter bursts when excitation is poor.
    In forecasting, this prevents +26% forecasts from 300 noisy points.
    """

    def __init__(self, sigma: float = 0.01, gamma: float = 0.1, dt: float = 1.0):
        """
        Parameters:
          • sigma: exponential decay rate (higher = faster drift toward zero)
          • gamma: update gain (determines speed of adaptation)
          • dt: discrete timestep (usually 1.0 for daily data)
        """
        self.sigma = sigma
        self.gamma = gamma
        self.dt = dt
        self.weights = {}

    def apply_shrinkage(self, key: str, update: float) -> float:
        """
        Apply one step of shrinkage:
        w[t] = (1 - σ·Δt) * w[t-1] + γ·Δt * update
        """
        if key not in self.weights:
            self.weights[key] = 0.0

        decay = (1.0 - self.sigma * self.dt)
        adaptation = self.gamma * self.dt * update
        self.weights[key] = decay * self.weights[key] + adaptation
        return self.weights[key]

# ============================================================
# 3. e-MOD ADAPTIVE SHRINKAGE LAYER
# ============================================================
class EMod:
    """
    Error-proportional shrinkage: σ ∝ recent_OOS_error.

    When model is tracking well (error small), let it adapt freely.
    When tracking error blows up, drain gains hard.

    Discrete form: λ[t] = λ₀ / (1 + c·recent_MAE)
    """

    def __init__(self, lambda0: float = 1.0, c: float = 10.0):
        """
        Parameters:
          • lambda0: base shrinkage factor (usually 1.0 = no base shrinkage)
          • c: sensitivity to recent error (higher = more aggressive shrinking when wrong)
        """
        self.lambda0 = lambda0
        self.c = c
        self.recent_mae = 0.0

    def update_recent_error(self, errors: np.ndarray, window: int = 20):
        """Track mean absolute error over recent walk-forward window."""
        if len(errors) > 0:
            self.recent_mae = float(np.mean(np.abs(errors[-window:])))

    def get_adaptive_shrinkage(self) -> float:
        """
        Return λ(t) = λ₀ / (1 + c·MAE[t])

        High recent error → small λ → system stops believing itself
        Low recent error → λ → λ₀ → system allowed to adapt freely
        """
        return self.lambda0 / (1.0 + self.c * self.recent_mae)


# ============================================================
# 4. WALK-FORWARD HARNESS & SHRINKAGE CALIBRATION
# ============================================================
# ============================================================
# 5. NOISE-TO-TRADE TEST (Null Distribution)
# ============================================================
# ============================================================
# 6. INTEGRATION: Complete Control-Filtered Forecast
# ============================================================
class ControlFilteredForecast:
    """
    Composite used live by 17_trade_planner.generate_plan(): (1) dead-zone
    trading gate, (2) e-mod adaptive shrinkage.

    2026-10-28 wiring audit: the planner builds a FRESH instance per call, so
    the recursive σ-mod state never carried across cycles -- one step from 0
    just scaled the forecast by gamma (0.1), and nothing read that output. The
    walk-forward validator and null tester were constructed every call and
    never used. All three are dropped from the composite; the validator and
    null-tester classes, never used anywhere, were deleted (SigmaMod stays,
    used by this module's own demo). The planner's conviction factor -- should_trade and
    adaptive_lambda -- is computed exactly as before.
    """

    def __init__(self, params: dict = None):
        """
        params: optional dict (dead_zone_threshold, sigma_mod_decay,
        sigma_mod_gamma, emod_c, walk_forward_train, walk_forward_test).
        None (default) uses the module's own hardcoded defaults below.
        """
        p = params or {}
        self.dead_zone = DeadZoneController(
            trading_threshold=p.get("dead_zone_threshold", 1.5),
            estimation_threshold=1.0)
        self.e_mod = EMod(lambda0=1.0, c=p.get("emod_c", 10.0))

    def filter_forecast(self,
                        raw_forecast: float,
                        forecast_error_std: float,
                        recent_oos_errors: np.ndarray) -> Dict:
        """
        Apply all mods and return filtered forecast + diagnostics.

        Returns:
          {
            'raw_forecast': float,
            'after_dead_zone': float,  # dead-zone gate applied
            'adaptive_lambda': float,   # e-mod shrinkage factor
            'final_forecast': float,    # fully filtered
            'should_trade': bool,
          }
        """
        # 1. Dead-zone gate
        should_trade, dz_forecast = self.dead_zone.should_trade(
            raw_forecast, forecast_error_std
        )


        # 3. e-mod adaptive shrinkage
        self.e_mod.update_recent_error(recent_oos_errors, window=20)
        lambda_emod = self.e_mod.get_adaptive_shrinkage()

        final_forecast = lambda_emod * dz_forecast

        return {
            'raw_forecast': raw_forecast,
            'after_dead_zone': dz_forecast,
            'adaptive_lambda': lambda_emod,
            'final_forecast': final_forecast,
            'should_trade': should_trade,
        }


if __name__ == "__main__":
    print("Control-Theory Noise Filtering Module (ported from Stocks.Quant.Main.3)")
    print("=" * 60)

    np.random.seed(42)
    oos_errors = np.random.normal(0, 0.02, 100)

    dz = DeadZoneController(trading_threshold=1.5)
    dz.update_error_history(oos_errors)

    forecast = 0.05
    fc_error_std = 0.025
    should_trade, thresholded = dz.should_trade(forecast, fc_error_std)
    print(f"\nDead-Zone Test:")
    print(f"  Forecast: {forecast:.4f}")
    print(f"  Forecast error std: {fc_error_std:.4f}")
    print(f"  Noise floor: {dz.noise_floor():.4f}")
    print(f"  Should trade: {should_trade}")
    print(f"  Thresholded forecast: {thresholded:.4f}")

    sm = SigmaMod(sigma=0.01, gamma=0.1)
    for i in range(5):
        update = 0.03
        shrunk = sm.apply_shrinkage(f'test_{i}', update)
        print(f"\nSigma-Mod step {i}: update={update:.4f} -> weight={shrunk:.4f}")

    em = EMod(lambda0=1.0, c=10.0)
    em.update_recent_error(np.random.normal(0, 0.02, 20))
    lambda_val = em.get_adaptive_shrinkage()
    print(f"\ne-Mod Adaptive Shrinkage: lambda = {lambda_val:.4f}")

    print("\n" + "=" * 60)
    print("Control-theory filtering ready for integration.")
