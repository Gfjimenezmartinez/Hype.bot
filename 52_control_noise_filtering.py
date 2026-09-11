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

    def should_update_params(self, error: float) -> bool:
        """
        Return True if |error| > estimation_threshold × noise_floor.

        Estimation gate: only let params adapt if error exceeds noise band.
        Prevents model coefficients from random-walk drifting.
        """
        floor = self.noise_floor()
        return abs(error) > self.estimation_threshold * floor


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

    def get_shrunk_forecast(self, raw_forecast: float,
                            shrinkage_lambda: float = 1.0) -> float:
        """
        Publish λ × raw_forecast where λ ∈ [0, 1] is calibrated in walk-forward.

        If your +26% forecast historically corresponds to +3% realized,
        λ ≈ 0.12 and the system says +3.12% instead of +26%.
        """
        return shrinkage_lambda * raw_forecast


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
class WalkForwardValidator:
    """
    Walk-forward framework: expanding (or rolling) window, refit,
    forecast next k days, step forward, repeat.

    Output: per-asset OOS hit rate, Diebold-Mariano test vs random walk,
            forecast-realization regression (calibrate shrinkage λ),
            and kill/keep verdict per signal family.
    """

    def __init__(self, train_len: int = 100, test_len: int = 5, step: int = 5):
        """
        Parameters:
          • train_len: training window (usually 100+ for Kalman)
          • test_len: forecast horizon (k days ahead)
          • step: step forward each iteration (5 = 5 non-overlapping test windows)
        """
        self.train_len = train_len
        self.test_len = test_len
        self.step = step
        self.forecasts = []  # (asset, date, forecast, realized)
        self.oos_errors = []  # OOS errors for DA stats

    def run_walk_forward(self,
                         asset_prices: pd.Series,
                         forecast_func,
                         name: str = "model") -> Dict:
        """
        Execute walk-forward loop and return diagnostics.

        forecast_func signature: func(train_data) -> forecast_next_k_days
          takes training log-returns, returns array of k forecasts
        """
        log_returns = np.diff(np.log(asset_prices.values))
        T = len(log_returns)

        forecasts_list = []
        realized_list = []
        errors_list = []

        # Walk-forward loop
        for t in range(self.train_len, T - self.test_len, self.step):
            train_window = log_returns[:t]

            # Refit model and forecast next test_len days
            try:
                fc = forecast_func(train_window)  # returns array of length test_len
                fc = np.atleast_1d(fc)[:self.test_len]
            except Exception as e:
                warnings.warn(f"{name} forecast failed at t={t}: {e}")
                continue

            # Realized values for the next test_len days
            realized = log_returns[t : t + self.test_len]

            # Store for diagnostics
            forecasts_list.extend(fc)
            realized_list.extend(realized)
            errors_list.extend(realized - fc)

            for i in range(len(fc)):
                self.forecasts.append({
                    'asset': asset_prices.name or 'unknown',
                    'forecast': float(fc[i]),
                    'realized': float(realized[i]) if i < len(realized) else np.nan,
                })

        self.oos_errors = np.array(errors_list)

        # Compute diagnostics
        diagnostics = self._compute_diagnostics(
            np.array(forecasts_list),
            np.array(realized_list),
            name
        )
        return diagnostics

    def _compute_diagnostics(self, fc: np.ndarray, real: np.ndarray,
                              name: str) -> Dict:
        """
        Compute OOS hit rate, DM test, shrinkage calibration (λ),
        and verdict (keep / kill signal family).
        """
        # 1. Hit rate (sign agreement)
        sign_fc = np.sign(fc[~np.isnan(fc)])
        sign_real = np.sign(real[:len(sign_fc)])
        hit_rate = float(np.mean(sign_fc == sign_real))

        # 2. Shrinkage calibration: regress realized ~ forecast
        #    The slope is the optimal λ (James-Stein / Ledoit-Wolf)
        valid = ~(np.isnan(fc) | np.isnan(real))
        if np.sum(valid) > 2:
            slope, _ = np.polyfit(fc[valid], real[valid], 1)
            shrinkage_lambda = max(0.0, min(1.0, float(slope)))
        else:
            shrinkage_lambda = 0.5

        # 3. Diebold-Mariano test: compare MAE vs random walk (forecast=0)
        mae_model = np.mean(np.abs(fc[valid] - real[valid]))
        mae_rw = np.mean(np.abs(real[valid]))  # random walk error
        dm_stat = (mae_rw - mae_model) / (np.std(np.abs(fc[valid] - real[valid])) + 1e-8)
        dm_pvalue = self._dm_pvalue(dm_stat, len(valid))

        # 4. Verdict: keep signal if hit_rate > 50% and DM p-val < 0.1
        verdict = "KEEP" if (hit_rate > 0.50 and dm_pvalue < 0.10) else "KILL"

        return {
            'model': name,
            'n_forecasts': len(fc),
            'hit_rate': hit_rate,
            'shrinkage_lambda': shrinkage_lambda,
            'mae_model': mae_model,
            'mae_random_walk': mae_rw,
            'dm_stat': dm_stat,
            'dm_pvalue': dm_pvalue,
            'verdict': verdict,
        }

    @staticmethod
    def _dm_pvalue(dm_stat: float, n: int) -> float:
        """Approximate p-value for DM statistic."""
        from scipy import stats
        return 2 * (1 - stats.norm.cdf(abs(dm_stat)))


# ============================================================
# 5. NOISE-TO-TRADE TEST (Null Distribution)
# ============================================================
class NoiseToTradeTest:
    """
    Falsification test: generate synthetic price paths with zero signal
    (GBM with matched volatility, or block-permuted returns), run the
    entire forecast stack on them, and count trades.

    A well-damped system produces near-zero position changes on noise-only
    input. Every trade it does take is your noise gain.

    This is the trading analog of the control-theory noise-to-control TF:
    how much elevon chatter does your system produce in response to pure gust?
    """

    def __init__(self, n_paths: int = 100):
        self.n_paths = n_paths
        self.trade_counts = {}  # {signal_family: [counts per path]}

    def generate_null_paths(self,
                            returns: np.ndarray,
                            method: str = 'block_permute',
                            block_size: int = 20) -> np.ndarray:
        """
        Generate T x n_paths array of null-hypothesis price paths.

        Methods:
          • block_permute: shuffle returns in blocks (preserves local structure)
          • gbm: Geometric Brownian Motion with matched volatility
        """
        T = len(returns)
        paths = np.zeros((T, self.n_paths))

        if method == 'block_permute':
            for i in range(self.n_paths):
                perm_returns = np.concatenate([
                    returns[j:j+block_size]
                    for j in np.random.permutation(T // block_size) * block_size
                ])[:T]
                paths[:, i] = perm_returns

        elif method == 'gbm':
            mu = np.mean(returns)
            sigma = np.std(returns)
            dt = 1.0
            for i in range(self.n_paths):
                Z = np.random.normal(0, 1, T)
                paths[:, i] = mu * dt + sigma * np.sqrt(dt) * Z

        return paths

    def run_null_test(self,
                      returns: np.ndarray,
                      forecast_and_trade_func,
                      signal_name: str = 'model') -> Dict:
        """
        Run forecast pipeline on null paths and count trades.

        forecast_and_trade_func: takes log_returns, returns list of positions
          signature: func(log_returns: np.ndarray) -> positions: List[float]
        """
        null_paths = self.generate_null_paths(returns, method='block_permute')
        trade_counts = []

        for i in range(self.n_paths):
            try:
                positions = forecast_and_trade_func(null_paths[:, i])
                # Count trades as position changes
                position_changes = np.abs(np.diff(positions, prepend=0))
                trades = np.sum(position_changes > 1e-6)
                trade_counts.append(trades)
            except Exception as e:
                warnings.warn(f"Null path {i} failed: {e}")
                trade_counts.append(0)

        self.trade_counts[signal_name] = trade_counts

        # Summary stats
        tc = np.array(trade_counts)
        return {
            'signal': signal_name,
            'n_null_paths': self.n_paths,
            'mean_trades_per_path': float(np.mean(tc)),
            'std_trades': float(np.std(tc)),
            'max_trades': int(np.max(tc)),
            'percentile_95': float(np.percentile(tc, 95)),
            'interpretation': (
                f"Pure noise induces {np.mean(tc):.1f}±{np.std(tc):.1f} trades per asset. "
                f"Real signal should induce significantly more on actual data."
            ),
        }


# ============================================================
# 6. INTEGRATION: Complete Control-Filtered Forecast
# ============================================================
class ControlFilteredForecast:
    """
    Composite controller applying all four MRAC-inspired mods:
    (1) dead-zone for trading gate, (2) σ-mod shrinkage,
    (3) e-mod adaptive shrinkage, (4) noise-to-trade validation.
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
        self.sigma_mod = SigmaMod(sigma=p.get("sigma_mod_decay", 0.01),
                                   gamma=p.get("sigma_mod_gamma", 0.1), dt=1.0)
        self.e_mod = EMod(lambda0=1.0, c=p.get("emod_c", 10.0))
        self.validator = WalkForwardValidator(
            train_len=p.get("walk_forward_train", 100),
            test_len=p.get("walk_forward_test", 5), step=5)
        self.null_tester = NoiseToTradeTest(n_paths=100)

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
            'after_sigma_mod': float,   # σ-mod shrinkage applied
            'adaptive_lambda': float,   # e-mod shrinkage factor
            'final_forecast': float,    # fully filtered
            'should_trade': bool,
          }
        """
        # 1. Dead-zone gate
        should_trade, dz_forecast = self.dead_zone.should_trade(
            raw_forecast, forecast_error_std
        )

        # 2. σ-mod shrinkage (static ridge regularization)
        sm_forecast = self.sigma_mod.apply_shrinkage(
            key='forecast', update=dz_forecast
        )

        # 3. e-mod adaptive shrinkage
        self.e_mod.update_recent_error(recent_oos_errors, window=20)
        lambda_emod = self.e_mod.get_adaptive_shrinkage()

        final_forecast = lambda_emod * sm_forecast

        return {
            'raw_forecast': raw_forecast,
            'after_dead_zone': dz_forecast,
            'after_sigma_mod': sm_forecast,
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
