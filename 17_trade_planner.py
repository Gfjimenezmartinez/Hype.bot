"""
================================================================
Script 17 — Trade Planner (Manual Execution)
================================================================
Synthesizes data from across the suite to produce exact,
actionable trade parameters for each asset:

  • Direction (LONG / SHORT / NO TRADE)
  • Leverage (1x–5x based on regime + vol + conviction)
  • Entry zone
  • Stop Loss 1 (tight) & Stop Loss 2 (disaster)
  • Take Profit 1 (conservative) & Take Profit 2 (full target)
  • Position size (% of capital)
  • Risk:Reward ratio
  • Confidence score

Data sources used:
  - Regime detection (Script 15) → trade/don't-trade gate
  - GARCH volatility (Script 9 approach) → adaptive SL/TP widths
  - Quantile levels (Script 14 approach) → support/resistance
  - ARIMA forecast (Script 4 approach) → directional bias
  - Monte Carlo VaR (Script 3 approach) → disaster stop
  - Trend detection → confirmation filter
================================================================
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from scipy.signal import butter, lfilter, lfilter_zi
import warnings
warnings.filterwarnings("ignore")

from data_loader import (load_all_assets, LOOKBACK_DAYS,
                          format_price, price_decimals, SYMBOLS, COMMON_SYMBOLS, load_all_funding,
                          CACHE_DIR, load_json_cache, drop_forming_bar)
import macro_events   # FOMC/crypto-policy calendar + live news dampener (2026-08-19) --
                       # see that module's docstring. generate_plan() is meanrevert's own
                       # signal generator -- the strategy that actually opened the SOL/AVAX
                       # shorts held straight through the 2026-08-19 White House summit with
                       # zero awareness it was happening. Was already wired into both
                       # momentum executors; this closes the gap on the OTHER, more heavily
                       # used strategy (30_live_executor.py's default, no --enable-momentum
                       # needed -- this is what "main" actually runs).

try:
    from importlib import import_module as _im
    _r15 = _im("15_regime_detection")
    detect_regime = _r15.detect_regime
    REGIME_NAMES = _r15.REGIME_NAMES
    REGIME_AVAILABLE = True
except Exception:
    REGIME_AVAILABLE = False
    REGIME_NAMES = {0: "Low-Vol Trend", 1: "Mean-Revert", 2: "Crisis"}
    def detect_regime(df, ticker=None):
        return 1, "Mean-Revert", "MEAN-REVERT"

try:
    _r18 = _im("18_copula_risk")
    get_concentration_adjustment = _r18.get_concentration_adjustment
    COPULA_AVAILABLE = True
except Exception:
    COPULA_AVAILABLE = False

try:
    _r20 = _im("20_adaptive_forecast")
    adaptive_forecast_fn = _r20.adaptive_forecast
    ADAPTIVE_AVAILABLE = True
except Exception:
    ADAPTIVE_AVAILABLE = False

try:
    _r21 = _im("21_optimal_control")
    get_optimal_position = _r21.get_optimal_position
    crisis_pilot_eligible = _r21.crisis_pilot_eligible
    CONTROL_AVAILABLE = True
except Exception:
    CONTROL_AVAILABLE = False

# Same lookahead concern as WALKFORWARD_MODEL_SELECTION below: which
# controller (LQR/RSLQR/H-inf) wins, and whether the Crisis pilot is
# eligible, both reflect TODAY's walk-forward-validated cache -- not what
# was knowable at any historical bar Script 16 backtests. Pinned off during
# backtesting (see 16_backtesting.py's strat_trade_planner).
CONTROLLER_WALKFORWARD_SELECTION = True

try:
    _r25 = _im("25_ml_forecast_signal")
    get_ml_signal      = _r25.get_ml_signal
    get_best_ml_signal = _r25.get_best_ml_signal
    ML_AVAILABLE = True
except Exception:
    ML_AVAILABLE = False

try:
    _r43 = _im("43_bayesian_detection_chernoff")
    beta_binomial_winrate  = _r43.beta_binomial_winrate
    BAYES_DETECT_AVAILABLE = True
except Exception:
    BAYES_DETECT_AVAILABLE = False

try:
    _r52 = _im("52_control_noise_filtering")
    ControlFilteredForecast = _r52.ControlFilteredForecast
    CONTROL_FILTER_AVAILABLE = True
except Exception:
    CONTROL_FILTER_AVAILABLE = False

try:
    _r1 = _im("1_density_distribution_analysis")
    fit_distributions = _r1.fit_distributions
    DENSITY_DISTRIBUTIONS = _r1.DISTRIBUTIONS   # name -> scipy.stats dist object
    DENSITY_FIT_AVAILABLE = True
except Exception:
    DENSITY_FIT_AVAILABLE = False

try:
    _r2 = _im("2_extreme_value_analysis")
    fit_gpd = _r2.fit_gpd
    tail_risk_gpd = _r2.tail_risk_gpd
    EVT_AVAILABLE = True
except Exception:
    EVT_AVAILABLE = False


def bayes_posterior(returns):
    """
    H0: return ~ N(-delta, sigma^2) vs H1 ~ N(+delta, sigma^2), prior P(up)
    from Script 31/43's real Beta-Binomial win-rate posterior (not an assumed
    50/50). Purely a function of `returns` -- no live/network fetch, so it's
    lookahead-safe to call on any truncated historical window, same as
    15_regime_detection.py's detect_regime() and 20_adaptive_forecast.py's
    adaptive_forecast(). Extracted from generate_plan()'s inline Bayesian
    confirmation block so the SAME formula backs both the live conviction
    modulator and (see 23_ml_alpha_model.py's add_causal_ensemble_features())
    the ML model's training features -- the two can never drift apart.

    Deliberately SYMMETRIC (0-1 loss) costs, not Script 43's own 2:1
    asymmetric costs: that asymmetry was designed for a risk-averse
    standalone diagnostic, and checked against real data it makes the
    decision "LONG" for nearly every input (verified: on ETH, the asymmetric
    threshold came out at -0.26, far outside any realistic daily return,
    because delta -- the mean-return magnitude in the denominator of Script
    43's closed-form threshold -- is intrinsically tiny). A confirmation
    signal feeding conviction should be a neutral second opinion, not skewed
    by a cost ratio that isn't about direction at all. Evaluates the
    posterior P(H1|x) directly from the two Gaussian likelihoods instead of
    Script 43's threshold-on-x formula, for the same reason -- no division
    by delta, so no blowup regardless of how small it is.

    Caller's responsibility: only call with len(returns) >= 60 (same floor
    generate_plan() applies) -- no internal length check here so this stays
    a pure function callers can also use in a tight historical-refit loop
    without extra branching.
    """
    delta  = float(np.abs(returns.mean()))
    sigma2 = float(returns.var(ddof=1))
    sigma  = np.sqrt(sigma2)
    wr = beta_binomial_winrate(returns)
    pi1, pi0 = wr["mean"], 1 - wr["mean"]
    latest_return = float(returns.iloc[-1])

    f0 = stats.norm.pdf(latest_return, -delta, sigma)
    f1 = stats.norm.pdf(latest_return, delta, sigma)
    p_up = (pi1 * f1) / (pi1 * f1 + pi0 * f0) if (f1 + f0) > 0 else pi1
    signal = "LONG" if p_up > 0.5 else "SHORT"
    confidence = float(abs(p_up - 0.5) * 2)   # 0 at the decision boundary, 1 at the extreme
    return {"signal": signal, "confidence": confidence, "p_up": p_up, "prior_p_up": pi1}

try:
    _r26 = _im("26_walkforward_validation")
    get_cached_best_model = _r26.get_cached_best_model
    wf_single_forecast    = _r26.single_forecast
    WALKFORWARD_AVAILABLE = True
except Exception:
    WALKFORWARD_AVAILABLE = False

try:
    from arch import arch_model
    ARCH_AVAILABLE = True
except ImportError:
    ARCH_AVAILABLE = False

from statsmodels.tsa.arima.model import ARIMA

PLOT_STYLE    = "seaborn-v0_8-darkgrid"
CAPITAL       = 100_000
RF            = 0.05
MAX_RISK_PCT  = 0.08       # max 8% of capital per trade (raised from 5%, itself
                            # raised from 2% -- small accounts were sizing risk-based
                            # positions under Hyperliquid's $10 minimum notional;
                            # see MIN_TRADE_NOTIONAL_FLOOR in 30_live_executor.py)
MAX_LEVERAGE  = 15.0       # hard leverage ceiling (raised from 5x) -- vol_scale in
                            # calc_leverage() still de-leverages high-vol/wide-stop
                            # tickers below this automatically
MAX_POSITION_PCT     = 100.0  # hard ceiling on any single position, % of capital
                                # (raised from 50.0, itself raised from 20.0 -- this,
                                # not leverage, is what actually caps position notional
                                # in practice; every trade so far has hit this cap, not
                                # MAX_RISK_PCT. NOTE: at 100% a single position can use
                                # the whole book -- MAX_GROSS_EXPOSURE_PCT (also 100%)
                                # no longer provides any additional diversification
                                # backstop once one ticket is sized this large)
MAX_GROSS_EXPOSURE_PCT = 100.0  # hard ceiling on sum of all position_pct across the book
FORECAST_SANITY_CLIP_SIGMAS = 4.0   # bounds forecast_return()'s output to this many
                                    # standard deviations of recent realized volatility
                                    # over the forecast horizon -- none of its four
                                    # fallback layers (walk-forward model, Kalman/MRAC,
                                    # ARIMA, hist-mean) bound their own output, so an
                                    # unstable fit or a regime-shift-lagged model
                                    # selection could otherwise produce an implausible
                                    # return that still flips generate_plan()'s
                                    # direction call. Doesn't affect quantile_levels()
                                    # (SL/TP) at all -- that's a separate fit over raw
                                    # returns, never reads fc_total.
MC_PATHS      = 10_000
MC_STEPS      = 21         # ~1 month of trading days
HORIZON_DAYS  = 21


# ============================================================
# Adaptive Signal Reliability — Beta-Bernoulli bandit over Script 29's
# graded track record (predictions_log.csv). Replaces each confirmation
# signal's fixed conviction-modulator weight with one that reflects how
# well THAT signal has actually performed, instead of an assumed
# constant. Beta(1,1) uninformative prior over "was this signal's call
# correct" means the posterior naturally starts at the FIXED_MODULATOR_
# WEIGHT fallback below and only moves once enough graded calls exist
# to say something real -- a brand-new or thin-data signal can't swing
# conviction on noise, and today's live behavior doesn't regress to
# zero just because the track record is still empty.
#
# ADAPTIVE_SIGNAL_WEIGHTS is a module-level toggle (same pattern as
# ML_AVAILABLE) so Script 16's walk-forward TradePlanner backtest can
# pin every call to the fixed fallback -- using TODAY's accumulated hit
# rate to weight a HISTORICAL bar would itself be lookahead, since that
# hit rate wasn't known back then.
# ============================================================
SUITE_DIR = os.path.dirname(os.path.abspath(__file__))
PRED_LOG_PATH = os.path.join(SUITE_DIR, "predictions_log.csv")

FIXED_MODULATOR_WEIGHT  = 0.3   # today's status-quo weight, used as fallback
MAX_MODULATOR_WEIGHT    = 0.6   # ceiling once a signal has a genuinely proven track record
MIN_GRADED_FOR_ADAPTIVE = 30    # below this, the empirical rate is too noisy to trust
ADAPTIVE_SIGNAL_WEIGHTS = True  # Script 16 sets this False for its backtest

# Same lookahead concern as ADAPTIVE_SIGNAL_WEIGHTS above, different
# mechanism: get_cached_best_model() reflects TODAY's walk-forward
# validation, which wasn't known at any historical bar. Script 16 pins
# this False for its backtest too.
WALKFORWARD_MODEL_SELECTION = True

# Per-THREAD overrides of ML_AVAILABLE / WALKFORWARD_MODEL_SELECTION /
# CONTROLLER_WALKFORWARD_SELECTION (2026-10-05, real live bug).
# 30_live_executor.py runs generate_plan() on a ThreadPoolExecutor and used
# to skip cold walk-forward sweeps by flipping these MODULE globals for one
# ticker -- which (a) disabled them for every other ticker planning
# concurrently, and (b) raced on save/restore (thread A saves True & sets
# False, B saves False, A restores True, B restores False) leaving them
# stuck False for the rest of the process. Net effect in the live log:
# ml_signal empty on 10,243 of 10,249 meanrevert rows since 9/16, with
# walk-forward forecast-model and controller selection likely off too.
# Reads go through _flag(): a thread-local override if set, else the
# module global (so 16_backtesting.py's process-wide pin still works).
import threading as _threading
from contextlib import contextmanager as _contextmanager

_flag_overrides = _threading.local()
_MISSING = object()


def _flag(name):
    return getattr(_flag_overrides, name, globals()[name])


@_contextmanager
def override_flags(**flags):
    """Set module flags for generate_plan() calls on THIS thread only, until
    the block exits. Nestable (restores the previous per-thread value, not
    just the global). Used by both 30_live_executor's cold-sweep skip and
    16_backtesting.trade_planner_lookahead_guard -- the latter runs inside
    live planning threads too, via a TradePlanner strategy override."""
    previous = {name: getattr(_flag_overrides, name, _MISSING) for name in flags}
    for name, value in flags.items():
        setattr(_flag_overrides, name, value)
    try:
        yield
    finally:
        for name, value in previous.items():
            if value is _MISSING:
                if hasattr(_flag_overrides, name):
                    delattr(_flag_overrides, name)
            else:
                setattr(_flag_overrides, name, value)


def skip_walkforward_selection_this_thread():
    """Disable ML + walk-forward model/controller selection on THIS thread."""
    return override_flags(ML_AVAILABLE=False, WALKFORWARD_MODEL_SELECTION=False,
                          CONTROLLER_WALKFORWARD_SELECTION=False)

_signal_hit_rate_cache = None


def _compute_signal_hit_rates():
    rates = {}
    if not os.path.exists(PRED_LOG_PATH):
        return rates
    try:
        log_df = pd.read_csv(PRED_LOG_PATH)
    except Exception:
        return rates
    for col in ("ml_correct", "bayes_correct"):
        if col not in log_df.columns:
            continue
        graded = log_df[col].dropna()
        if graded.empty:
            continue
        n_correct = int(graded.astype(bool).sum())
        n_total = len(graded)
        a_n, b_n = 1 + n_correct, 1 + (n_total - n_correct)   # Beta(1,1) prior
        rates[col] = {"hit_rate": a_n / (a_n + b_n), "n": n_total}
    return rates


def refresh_signal_weights():
    """Force a re-read of predictions_log.csv on the next lookup -- call
    at the top of a long --loop iteration to pick up calls Script 29
    graded since this process started."""
    global _signal_hit_rate_cache
    _signal_hit_rate_cache = None


def signal_modulator_weight(signal_col):
    """Beta-Bernoulli posterior-derived modulator weight for `signal_col`
    ('ml_correct' or 'bayes_correct'), falling back to
    FIXED_MODULATOR_WEIGHT until enough graded history exists or when
    ADAPTIVE_SIGNAL_WEIGHTS is off (Script 16's backtest)."""
    if not _flag("ADAPTIVE_SIGNAL_WEIGHTS"):
        return FIXED_MODULATOR_WEIGHT
    global _signal_hit_rate_cache
    if _signal_hit_rate_cache is None:
        _signal_hit_rate_cache = _compute_signal_hit_rates()
    info = _signal_hit_rate_cache.get(signal_col)
    if not info or info["n"] < MIN_GRADED_FOR_ADAPTIVE:
        return FIXED_MODULATOR_WEIGHT
    # hit_rate <= 0.5 (no better than chance) -> 0, not a fixed floor --
    # a disproven signal should lose its influence entirely, not just
    # shrink toward the old constant.
    return max(0.0, (info["hit_rate"] - 0.5) * 2) * MAX_MODULATOR_WEIGHT


# ============================================================
# Volatility Estimation (GARCH or rolling)
# ============================================================
def estimate_volatility(returns):
    ann_vol = float(returns.std() * np.sqrt(365))   # crypto trades 24/7
    daily_vol = float(returns.std())
    garch_vol = None

    if ARCH_AVAILABLE and len(returns) > 60:
        try:
            res = arch_model(returns * 100, mean="Constant", vol="GARCH",
                             p=1, q=1, dist="normal").fit(disp="off")
            # 2026-11-27: only trust a converged fit (0/232 daily windows failed
            # in a replay, but the hourly vol-breakout fit did fail live); a
            # failed one falls back to daily_vol like any other fit error.
            if res.convergence_flag == 0:
                garch_vol = float(np.sqrt(res.forecast(horizon=1)
                                  .variance.iloc[-1].values[0])) / 100
        except Exception:
            pass

    current_vol = garch_vol if garch_vol else daily_vol
    return {
        "ann_vol": ann_vol,
        "daily_vol": daily_vol,
        "garch_vol": garch_vol,
        "current_vol": current_vol,
    }


# ============================================================
# Forecast — Script 26's walk-forward-validated best model, falling
# back to the fixed adaptive (Script 20) -> ARIMA -> historical-mean
# order if walk-forward selection is unavailable/off or its chosen
# model can't produce a number this call.
# ============================================================
def forecast_return(returns, horizon=5, df=None, ticker=None):
    """Thin wrapper around _raw_forecast_return() that bounds its output to
    FORECAST_SANITY_CLIP_SIGMAS standard deviations of recent realized
    volatility over the horizon -- see that constant's comment for why.
    Doesn't change which fallback layer wins or how, only clamps the final
    number (and tags the source string when a clip actually fires)."""
    fc_total, fc_arr, source = _raw_forecast_return(returns, horizon, df, ticker)

    recent = returns.iloc[-30:] if len(returns) >= 30 else returns
    recent_vol = float(recent.std())
    max_plausible = FORECAST_SANITY_CLIP_SIGMAS * recent_vol * np.sqrt(horizon)
    if max_plausible > 0 and abs(fc_total) > max_plausible:
        scale = max_plausible / abs(fc_total)
        fc_total = float(np.sign(fc_total) * max_plausible)
        fc_arr = fc_arr * scale
        source = f"{source} (clipped)"

    return fc_total, fc_arr, source


def _raw_forecast_return(returns, horizon=5, df=None, ticker=None):
    # Walk-forward-validated model selection (Script 26) — replaces the
    # fixed "always try Kalman first" assumption below with whichever
    # model has actually been winning for THIS ticker recently. "Naive"
    # winning is meaningful too: it means nothing tested beats a
    # no-change forecast right now, so fc_total correctly comes back ~0
    # instead of leaning on a forecast that has no real edge.
    if (WALKFORWARD_AVAILABLE and _flag("WALKFORWARD_MODEL_SELECTION")
            and ticker is not None and len(returns) >= 90):
        try:
            best_model = get_cached_best_model(ticker, returns, horizon_days=horizon)
            fc_total = wf_single_forecast(best_model, returns, horizon_days=horizon, df=df)
            if fc_total is not None:
                return float(fc_total), np.full(horizon, fc_total / horizon), f"WalkForward:{best_model}"
        except Exception:
            pass

    # Try adaptive observer + MRAC first
    if ADAPTIVE_AVAILABLE and df is not None:
        try:
            result = adaptive_forecast_fn(df, horizon=horizon)
            last_price = float(df["close"].iloc[-1])
            fc_prices = result["fc_prices"]
            fc_rets = np.diff(np.log(np.concatenate([[last_price], fc_prices])))
            return float(np.sum(fc_rets)), fc_rets, "Adaptive (Kalman+MRAC)"
        except Exception:
            pass
    # ARIMA fallback
    try:
        res = ARIMA(returns.values, order=(1, 0, 1)).fit()
        fc  = np.asarray(res.forecast(horizon))
        return float(np.sum(fc)), fc, "ARIMA fallback"
    except Exception:
        return float(returns.mean() * horizon), np.full(horizon, returns.mean()), "HistMean fallback"


# ============================================================
# Quantile Levels
# ============================================================
def _narrow_dist_fit(r):
    """Original 4-distribution, AIC-only fit -- the fallback used when
    Script 1's fuller fit is unavailable, or when its AIC/BIC winners
    disagree (see quantile_levels() below for why a disagreement matters)."""
    best_dist, best_params, best_aic = None, None, np.inf
    for name, dist in [("t", stats.t), ("laplace", stats.laplace),
                       ("logistic", stats.logistic), ("norm", stats.norm)]:
        try:
            params = dist.fit(r)
            ll = float(np.sum(dist.logpdf(r, *params)))
            aic = 2 * len(params) - 2 * ll
            if aic < best_aic:
                best_aic, best_dist, best_params = aic, dist, params
        except Exception:
            continue
    return best_dist, best_params


def _fit_return_distribution(r):
    """Shared distribution fit behind both quantile_levels() (price-level
    SL/TP/support-resistance) and quantile_extreme_signal() (direction
    decision) -- one fit, two consumers, so they can never silently drift
    to different distributions for the same window.

    Prefers Script 1's richer 8-distribution AIC/BIC fit when available,
    but only trusts it when AIC and BIC agree on the same winner -- BIC's
    stronger complexity penalty disagreeing with AIC is a sign of a
    marginal/overfit pick, which matters more here than in Script 1's own
    report since a couple of its extra candidates (Cauchy, Pareto,
    GenPareto) can produce extreme quantile levels on a bad fit.
    Disagreement (or Script 1 being unavailable) falls back to the
    narrower, more conservative 4-distribution fit."""
    best_dist, best_params = None, None

    if DENSITY_FIT_AVAILABLE:
        try:
            results, best_aic_name, best_bic_name = fit_distributions(r)
            if best_aic_name and best_aic_name == best_bic_name:
                best_dist = DENSITY_DISTRIBUTIONS[best_aic_name]
                best_params = results[best_aic_name]["params"]
        except Exception:
            pass

    if best_dist is None:
        best_dist, best_params = _narrow_dist_fit(r)

    return best_dist, best_params


def quantile_extreme_signal(returns, lookback=60, extreme_pct=0.90):
    """Was this bar's REALIZED return itself extreme, relative to the
    recent return distribution? Compares like-to-like (return vs. return
    quantile, both in log-return space) -- unlike a price-vs-price-level
    check anchored to today's own price (which is circular: a price level
    built by multiplying today's price by a negative return quantile is
    mathematically guaranteed to sit below today's price, making a
    'price <= that level' check structurally almost unsatisfiable; fixed
    2026-07-27 after this was caught live-testing generate_plan(), where
    it meant the quantile-extreme branch essentially never fired).

    `extreme_pct` (default 0.90, every existing caller unaffected): the
    two-sided threshold -- triggers below the (1-extreme_pct) quantile or
    above the extreme_pct quantile. 30_live_executor.py's aggressive
    profile passes a stricter value (2026-07-30: same leverage/size tier
    should require a rarer, more extreme move before committing that much
    capital, not fire on the same everyday 90th-percentile wiggle main
    does -- "bigger bets on the same weak signal" isn't what higher
    leverage should buy you).

    Returns {"direction": "LONG"/"SHORT"/None, "last_return": float,
    "threshold": float or None}."""
    r = returns.iloc[-lookback:].values
    best_dist, best_params = _fit_return_distribution(r)
    last_return = float(returns.iloc[-1])

    if best_dist is None:
        return {"direction": None, "last_return": last_return, "threshold": None}

    q_lo = float(best_dist.ppf(1.0 - extreme_pct, *best_params))
    q_hi = float(best_dist.ppf(extreme_pct, *best_params))
    if last_return < q_lo:
        return {"direction": "LONG", "last_return": last_return, "threshold": q_lo}
    if last_return > q_hi:
        return {"direction": "SHORT", "last_return": last_return, "threshold": q_hi}
    return {"direction": None, "last_return": last_return, "threshold": None}


DEFAULT_QUANTILE_LEVELS = [0.02, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.98]


def quantile_levels(returns, price, lookback=60, quantiles=None):
    """`quantiles` (2026-09-14, added for the quantile-based tranche-
    averaging shadow test in 30_live_executor.py -- see that file's
    _log_shadow_quantile_tranche()): defaults to DEFAULT_QUANTILE_LEVELS,
    byte-for-byte what every existing caller already got, so this is a
    pure addition, not a behavior change for anyone not passing it. A
    caller wanting a finer step size (e.g. the shadow test's 0.60-0.90
    ladder, to check whether a smaller step than the coarse 0.75->0.90
    jump would actually get touched more often) passes its own list."""
    r = returns.iloc[-lookback:].values
    best_dist, best_params = _fit_return_distribution(r)

    levels = {}
    if best_dist:
        for q in (quantiles if quantiles is not None else DEFAULT_QUANTILE_LEVELS):
            qr = float(best_dist.ppf(q, *best_params))
            levels[q] = price * np.exp(qr)
    return levels


# ============================================================
# SL/TP Hit Probability
# ============================================================
# 2026-09-14, explicit user request: "shouldn't we have a mathematical
# formula that tells us the probability it will hit this SL or TP, and
# that should also influence our decision." Answers exactly that -- a
# closed-form probability, not a backtested win-rate estimate.

def barrier_hit_probability(entry, sl, tp, direction, sigma, mu=0.0):
    """P(price hits `tp` before `sl`), in closed form.

    Models log-price as an arithmetic Brownian motion (drift `mu`,
    volatility `sigma`, both per the SAME time unit -- e.g. both daily;
    the result, theta = 2*mu/sigma**2, is time-unit-invariant as long as
    mu/sigma are consistent, so no holding-period/horizon parameter is
    needed at all) and solves the classic two-absorbing-barrier hitting
    problem: f(x) with (sigma**2/2) f'' + mu f' = 0, f(lower)=0,
    f(upper)=1. This is the same closed-form result behind double-
    barrier/double-no-touch option pricing (Karlin & Taylor, "A First
    Course in Stochastic Processes", ch. 7's Brownian-motion-with-drift
    gambler's-ruin problem, continuous analogue of the discrete one).

    Working in LOG-price space (like quantile_levels()/
    quantile_extreme_signal() above) makes this scale-free -- a $1
    altcoin and BTC at $60k are directly comparable once distances are
    log-returns, not dollars.

    `mu` defaults to 0 (driftless) ON PURPOSE. This is the same point
    raised directly with the user: a return series' sample MEAN is a far
    noisier estimator than its standard deviation at any data scale this
    system realistically has (daily/weekly bars, tens to low hundreds of
    observations) -- "mu is unknowable, sigma is knowable." With mu=0
    (a driftless PRICE) this collapses to the optional-stopping result
    (entry-sl)/(tp-sl): a pure risk:reward-geometry probability, with NO
    dependency on sigma at all (log-space a/(a+b) until 2026-10-28, which
    silently assumed a driftless LOG-price and overstated P(TP)).
    That's deliberate -- it means this function reads as an honest
    "is this a mathematically sane bet size" check on the SL/TP levels
    generate_plan() already built, not a second, circular directional
    forecast stacked on top of the regime/quantile/trend signal that
    already picked the direction. Pass a nonzero mu only if you have a
    principled (not raw-sample-mean) reason to.

    Returns a float in [0, 1]. Degenerate inputs (SL/TP on the wrong
    side of entry, non-positive sigma) return 0.5 -- fail neutral, same
    convention as this file's other fail-open helpers."""
    if entry <= 0 or sl <= 0 or tp <= 0 or sigma is None or sigma <= 0 or np.isnan(sigma):
        return 0.5
    # mu is the PRICE drift (2026-10-28). A driftless price (a martingale) has
    # log drift -sigma^2/2 (Ito), so log-price is NOT driftless -- the old
    # a/(a+b) assumed it was and overstated P(TP) (0.35 vs the exact 0.333
    # for -5%/+10%). With this term, mu=0 reduces exactly to the price-space
    # ratio (entry-sl)/(tp-sl), still with no sigma dependence.
    log_drift = mu - 0.5 * sigma ** 2
    if direction == "LONG":
        a = np.log(entry / sl)    # log-distance down to the stop
        b = np.log(tp / entry)    # log-distance up to the target
        drift = log_drift
    elif direction == "SHORT":
        a = np.log(sl / entry)    # log-distance up to the stop
        b = np.log(entry / tp)    # log-distance down to the target
        drift = -log_drift
    else:
        return 0.5
    if a <= 0 or b <= 0:
        return 0.5   # SL/TP placed on the wrong side of entry -- degenerate plan

    if abs(drift) < 1e-12:
        return float(np.clip(a / (a + b), 0.0, 1.0))

    theta = 2.0 * drift / (sigma ** 2)
    # Branch on theta's sign so np.exp() only ever sees a <= 0 argument --
    # underflows silently to 0.0, never overflows to inf/nan. (An earlier
    # version clipped both exponents to a flat +-700 bound; for extreme
    # theta that clip made exp_a and exp_ab collide at the SAME saturated
    # value, e.g. saturating to P=1 instead of the correct P=0 -- caught
    # by test_barrier_hit_probability_extreme_drift_saturates_without_error.)
    if theta > 0:
        # -theta*a and -theta*(a+b) are both <= 0 here -- direct and safe.
        exp_a  = np.exp(-theta * a)
        exp_ab = np.exp(-theta * (a + b))
        denominator = 1.0 - exp_ab
        if abs(denominator) < 1e-300:
            return float(np.clip(a / (a + b), 0.0, 1.0))
        return float(np.clip((1.0 - exp_a) / denominator, 0.0, 1.0))
    else:
        # theta < 0: the naive (1-e^x)/(1-e^y) form has x=-theta*a>0 and
        # y=-theta*(a+b)>0, both potentially huge. Divide numerator and
        # denominator through by e^y first (algebraically identical,
        # verified by hand) so every exponent below is <= 0.
        theta_abs = -theta
        exp_negM = np.exp(-theta_abs * (a + b))   # e^-y, in [0, 1]
        exp_negThetaB = np.exp(-theta_abs * b)    # in (0, 1]
        denominator = exp_negM - 1.0
        if abs(denominator) < 1e-300:
            return float(np.clip(a / (a + b), 0.0, 1.0))
        return float(np.clip((exp_negM - exp_negThetaB) / denominator, 0.0, 1.0))


# Conservative -- see generate_plan()'s use of this constant for exactly
# which setups it actually catches (rare, by design: existing atr_mult_
# tp1/sl1 sizing already stays inside this floor; it mainly catches
# quantile-clamped tp1 targets pushed unusually far without sl1 moving
# with them).
HIT_PROBABILITY_FLOOR = 0.30


# ============================================================
# Monte Carlo Disaster Levels
# ============================================================
def mc_var_levels(price, daily_vol, horizon=MC_STEPS, n_paths=MC_PATHS):
    dt  = 1.0
    Z   = np.random.default_rng(42).standard_normal((n_paths, horizon))
    log_ret = (RF / 365 - 0.5 * daily_vol**2) * dt + daily_vol * np.sqrt(dt) * Z
    final   = price * np.exp(np.cumsum(log_ret, axis=1)[:, -1])

    var_95  = float(np.percentile(final, 5))
    var_99  = float(np.percentile(final, 1))
    upside_95 = float(np.percentile(final, 95))
    upside_99 = float(np.percentile(final, 99))
    return {
        "mc_var_95": var_95, "mc_var_99": var_99,
        "mc_up_95": upside_95, "mc_up_99": upside_99,
        "mc_median": float(np.median(final)),
    }


# ============================================================
# EVT/GPD Disaster Levels (2026-07-28)
# ============================================================
def gpd_var_levels(returns, price, horizon=MC_STEPS, quantile=0.95):
    """Peaks-Over-Threshold/GPD disaster bound (2_extreme_value_analysis.py's
    fit_gpd/tail_risk_gpd), fit on ACTUAL historical returns rather than
    mc_var_levels()'s Gaussian-shock Monte Carlo simulation -- crypto
    returns are fat-tailed, so a Gaussian GBM structurally understates how
    bad the 1st/5th percentile outcome really is, right when a disaster
    stop needs it most.

    Fits on ROLLING `horizon`-bar cumulative returns (default MC_STEPS,
    same ~21-bar horizon mc_var_levels() simulates forward), not single-bar
    returns -- fitting the tail of single-bar moves and comparing that
    directly against a 21-bar-ahead Monte Carlo simulation would be an
    apples-to-oranges horizon mismatch (confirmed empirically: a single-bar
    fit produced a materially TIGHTER, less protective bound than the
    horizon-matched MC estimate, the opposite of the intended "fat-tail-
    aware, at least as conservative" effect).

    Returns {"gpd_down": price_level, "gpd_up": price_level} (both
    directions computed, since either could be needed depending on
    LONG/SHORT), or None if the fit isn't possible (too little history,
    EVT_AVAILABLE False, or the fit itself raises) -- the caller falls
    back to today's existing MC+ATR ensemble either way, this never blocks
    a plan."""
    if not EVT_AVAILABLE:
        return None
    r = returns.values if hasattr(returns, "values") else np.asarray(returns)
    if len(r) < horizon + 90:   # real headroom above fit_gpd's own min_exceedances=30
        return None
    try:
        cum = pd.Series(r).rolling(horizon).sum().dropna().values   # rolling horizon-bar cumulative log return

        # Downside (LONG risk): big negative cumulative moves are the "loss".
        threshold_d, excesses_d, params_d = fit_gpd(-cum, quantile)
        var_d, _, _ = tail_risk_gpd(threshold_d, params_d, quantile, excesses_d, len(cum))
        gpd_down = price * float(np.exp(-var_d))

        # Upside (SHORT risk): big positive cumulative moves are the "loss".
        threshold_u, excesses_u, params_u = fit_gpd(cum, quantile)
        var_u, _, _ = tail_risk_gpd(threshold_u, params_u, quantile, excesses_u, len(cum))
        gpd_up = price * float(np.exp(var_u))

        return {"gpd_down": gpd_down, "gpd_up": gpd_up}
    except Exception:
        return None


# ============================================================
# Trend Detection — causal Butterworth low-pass filters, not SMA
# ============================================================
# fast/slow are now filter cutoff PERIODS in bars (attenuate oscillations
# faster than this many bars, pass slower/trend components), designed via
# scipy.signal.butter with an explicit, characterized frequency response
# (see trend_filter_response) -- rather than an arbitrary averaging window.
# An SMA(N) is itself just a boxcar FIR filter with well-known drawbacks
# (poor stopband attenuation, (N-1)/2-bar lag); a low-order Butterworth
# gets a comparable passband with an explicit, inspectable lag (group
# delay) and roll-off instead of an implicit one from the window length.
TREND_FILTER_ORDER = 3


def _butter_lowpass(cutoff_period, order=TREND_FILTER_ORDER, fs=1.0):
    """Design coefficients for a low-pass filter with cutoff period
    `cutoff_period` bars at sample rate fs=1 bar/sample."""
    nyq = fs / 2.0
    wn = min(1.0 / cutoff_period / nyq, 0.99)
    return butter(order, wn, btype="low")


def _butter_lowpass_causal(x, cutoff_period, order=TREND_FILTER_ORDER):
    """Causal filtering (lfilter, not filtfilt) -- a live trend read may
    never incorporate future bars, matching every other signal in this
    script. Initial conditions come from lfilter_zi scaled to x[0] so the
    filter starts near steady-state instead of ramping up from zero,
    which would otherwise bias early-window reads low."""
    b, a = _butter_lowpass(cutoff_period, order=order)
    zi = lfilter_zi(b, a) * x[0]
    y, _ = lfilter(b, a, x, zi=zi)
    return y


def detect_trend(close, fast=10, slow=30, min_strength=0.03):
    """min_strength floor added 2026-08-14 (real incident: TRUMP shorted
    live at conviction 0.34 off a "BEARISH" read whose strength was 0.0204
    -- price right at the fast/slow crossover boundary, essentially noise,
    not a confirmed multi-day move. Below min_strength, treat the crossover
    as NEUTRAL rather than a directional confirmation -- same bar every
    caller (generate_plan's trend veto/confirmation branches, scalp_trader,
    16_backtesting's walk-forward check) already applies to a NEUTRAL read.
    0.03 is a provisional starting point (rejects TRUMP's 0.0204, passes
    APT's 0.0608 and AVNT's 0.2302) -- see the same day's walk-forward
    backtest run for whether it holds up net across the full universe,
    same discipline the 2026-07-30 trend_lean revert used."""
    if len(close) < slow:
        return "NEUTRAL", 0.0
    c_arr = np.asarray(close, dtype=float)
    ma_f = float(_butter_lowpass_causal(c_arr, fast)[-1])
    ma_s = float(_butter_lowpass_causal(c_arr, slow)[-1])
    c    = float(c_arr[-1])
    if c > ma_f > ma_s:
        strength = (c - ma_s) / ma_s
        return ("BULLISH", strength) if strength >= min_strength else ("NEUTRAL", 0.0)
    if c < ma_f < ma_s:
        strength = (ma_s - c) / ma_s
        return ("BEARISH", strength) if strength >= min_strength else ("NEUTRAL", 0.0)
    return "NEUTRAL", 0.0


# 2026-08-07: tried a second, faster-firing "trend_lean" companion to
# detect_trend() (price vs a 10-bar filter alone, ignoring the slow filter)
# as an ADDITIONAL veto in generate_plan()'s regime_id==1 branch below,
# after confirming it would have caught a real incident (ADA read NEUTRAL
# here 2026-07-30/08-01 while price climbed, and repeated SHORTs fought
# that move). Reverted after validating against the fuller walk-forward
# record (38 signals, ~8 months, ADA/XPL/ENA/LIT/FARTCOIN): it DID catch
# that exact case, but net-blocked more good trades than bad ones overall
# -- the 14 signals it would have blocked averaged +0.96% (50% win rate) if
# taken anyway, while the 24 it let through averaged -0.09% (42%). With it:
# -2.25% total. Without: +11.20%. The faster filter is too trigger-happy on
# short-term noise to reliably separate "this is really turning" from
# "this is a normal wiggle" -- see this file's git history / conversation
# log for the full comparison, not just this summary.


# ============================================================
# Leverage — LQR optimal + regime scaling
# ============================================================
def calc_leverage(regime_id, ann_vol, conviction, df=None, ticker=None, max_leverage=MAX_LEVERAGE):
    """
    Base leverage from regime + vol + conviction (always meaningful).
    Optimal-control signal (Script 21) acts as a secondary modulator
    reflecting the controller's directional conviction, scaled via tanh
    so it never collapses to a constant floor. Which controller
    (LQR/RSLQR/H-inf) is used is walk-forward validated per regime by
    Script 21 itself when `ticker` is given -- see
    get_cached_best_controller there; falls back to plain LQR otherwise.

    `max_leverage` defaults to this module's own MAX_LEVERAGE (today's
    single-tier behavior, unchanged) -- 30_live_executor.py passes a
    per-profile override so the SAME controller stack gets a different
    ceiling to work within per risk tier (see its RISK_PROFILES), without
    changing how the controller itself decides anything.
    """
    regime_cap = {0: max_leverage, 1: max_leverage * 0.6, 2: 1.0}.get(regime_id, 1.0)
    # Floor lowered from 0.3 to 0.15: crypto's per-ticker vol spans
    # ~29%-151% annualized in this universe (vs equities' typical 20-40%),
    # and a 0.3 floor was pinning every ticker above ~100% vol (ZEC,
    # PENGU, LIT all measured at the same floored multiplier despite ZEC
    # running at 151% vol vs PENGU's 115%) -- the formula wants to
    # de-leverage them further but the floor wouldn't let it. Given
    # Hyperliquid's leverage ceiling is the whole reason for extra
    # caution here, let genuinely extreme-vol names keep scaling down.
    vol_scale  = max(0.15, min(1.0, 0.30 / max(ann_vol, 0.05)))
    conv_scale = 0.5 + conviction * 0.5
    leverage   = regime_cap * vol_scale * conv_scale
    method_used = "heuristic"

    if CONTROL_AVAILABLE and df is not None:
        try:
            wf_ticker = ticker if _flag("CONTROLLER_WALKFORWARD_SELECTION") else None
            wf_regime = regime_id if _flag("CONTROLLER_WALKFORWARD_SELECTION") else None
            ctrl = get_optimal_position(df, method="lqr", ticker=wf_ticker, regime_id=wf_regime)
            # Raw LQR pull is tiny by construction (heavily cost-penalized);
            # tanh-squash it into a [0.7, 1.0] modulator instead of letting
            # it dominate or collapse to a useless floor.
            lqr_pull = abs(ctrl["position_frac"])
            ctrl_mod = 0.7 + 0.3 * np.tanh(lqr_pull * 200)
            leverage *= ctrl_mod
            method_used = ctrl["method"]   # whichever of lqr/rslqr/hinf actually sized this
        except Exception:
            pass

    return round(max(1.0, min(leverage, max_leverage)), 1), method_used


# ============================================================
# Position Sizing
# ============================================================
def calc_position_size(capital, price, stop_pct, leverage, max_risk_pct=MAX_RISK_PCT,
                        max_position_pct=MAX_POSITION_PCT):
    if capital <= 0:
        return 0.0, 0.0   # nothing to size a position with -- e.g. live equity is genuinely $0
    risk_amount = capital * max_risk_pct
    # 2026-10-01, real bug found live: this used to be `if risk_per_share <
    # 0.001: return 0.0, 0.0` -- an ABSOLUTE dollar-per-share floor that
    # implicitly assumed "normal" asset prices. For a legitimately cheap,
    # sub-cent asset (confirmed live: KBONK at $0.00386, PUMP at $0.0057,
    # both whole-units-only on Hyperliquid) an entirely ordinary 3-6% stop
    # produces risk_per_share well under $0.001 even though nothing about
    # the trade is degenerate -- shares = risk_amount / risk_per_share is
    # SUPPOSED to come out large for a cheap asset (thousands of units,
    # not an error), and the leverage/max_position_pct cap just below
    # already clamps that back down safely regardless of how large it
    # starts. The floor was silently zeroing every KBONK/PUMP candidate
    # system-wide (confirmed: 153+ "size rounds to 0" skips in one
    # session) while adding no real protection the capped_pct clamp
    # doesn't already provide. The ACTUAL degenerate cases -- a non-
    # positive price or a zero/negative stop distance, either of which
    # would divide by zero or point the position the wrong way -- are
    # what this guards against now instead.
    if price <= 0 or stop_pct == 0:
        return 0.0, 0.0
    risk_per_share = price * abs(stop_pct)
    shares = risk_amount / risk_per_share
    notional = shares * price
    position_pct = notional / capital * 100

    capped_pct = min(position_pct, leverage * 100, max_position_pct)
    if position_pct > 0:
        shares *= capped_pct / position_pct

    return round(shares, 4), round(capped_pct, 1)


STRATEGY_OVERRIDE_CACHE_PATH = os.path.join(CACHE_DIR, "strategy_selection.json")
OVERRIDE_CONVICTION_MIN = 0.6    # a switch that barely cleared the walk-forward bar
                                   # (won exactly WINDOW_MAJORITY_FRACTION of windows,
                                   # e.g. 3/4) -- same flat value this used to always be
OVERRIDE_CONVICTION_MAX = 0.85   # a switch that won EVERY window (4/4) -- same ceiling
                                   # class as this file's own other conviction caps
                                   # (e.g. the regime_id==1 fc_total branches' 0.85)
# FIXED 2026-09-12 (real evidence, found analyzing 62_strategy_selector.py's own
# full-universe run the same night): every validated override used this exact
# same flat conviction regardless of how strongly it was validated -- a ticker
# that barely cleared 3/4 windows (ARB, SUI, VVV, BTC) got sized identically to
# one that won all 4 with a wide margin (ZEC, CHIP, DOGE, TRX, UNI, and 5 more).
# That threw away real information 62_strategy_selector.py already computed.
# Now scales linearly between the two constants above by how many windows the
# winning candidate actually won (62_strategy_selector.py persists this
# alongside the strategy name specifically so this can use it) -- a strategy
# right at the pass/fail line gets the same conservative value as before
# (nothing gets WORSE than the old flat behavior), one with unanimous
# cross-period agreement gets sized up toward the ceiling.
WINDOW_MAJORITY_FRACTION_FLOOR = 0.75   # mirrors 62_strategy_selector.py's own
                                          # WINDOW_MAJORITY_FRACTION -- the scale's zero point


def _get_strategy_override(ticker):
    """Reads 62_strategy_selector.py's own cache for a validated per-ticker
    engine switch. Returns (strategy_name, conviction) if a validated,
    non-default switch exists for this ticker, else (None, None).
    Missing/stale/corrupt cache is a fully supported no-op -- same
    fail-open contract as 57_regime_method_selector.py's
    is_regime_method_cached(), never blocks a plan from generating."""
    try:
        cache = load_json_cache(STRATEGY_OVERRIDE_CACHE_PATH)
        entry = cache.get(ticker)
        if not entry:
            return None, None
        value = entry.get("value")
        # Backward-compatible with the bare-string cache shape this used to
        # write, in case an older entry hasn't been re-validated yet under
        # the current (dict-shaped) format -- falls back to the old flat
        # conviction rather than erroring or silently no-op'ing.
        if isinstance(value, str):
            name, frac = value, None
        elif isinstance(value, dict):
            name, frac = value.get("strategy"), value.get("windows_won_frac")
        else:
            return None, None
        if not name or name == "TradePlanner":
            return None, None
        if frac is None:
            return name, OVERRIDE_CONVICTION_MIN
        span = max(1.0 - WINDOW_MAJORITY_FRACTION_FLOOR, 1e-9)
        scale = min(1.0, max(0.0, (frac - WINDOW_MAJORITY_FRACTION_FLOOR) / span))
        conviction = OVERRIDE_CONVICTION_MIN + scale * (OVERRIDE_CONVICTION_MAX - OVERRIDE_CONVICTION_MIN)
        return name, conviction
    except Exception:
        return None, None


# ============================================================
# Core: Generate Trade Plan
# ============================================================
def generate_plan(ticker, df, capital=CAPITAL, max_risk_pct=MAX_RISK_PCT,
                   max_leverage=MAX_LEVERAGE, max_position_pct=MAX_POSITION_PCT,
                   quantile_returns_override=None, quantile_extreme_pct=0.90,
                   fc_total_threshold=0.005, bigger_picture_confirm_fn=None):
    """`max_risk_pct`/`max_leverage`/`max_position_pct` default to this
    module's own constants (today's single-tier behavior, every existing
    caller -- 16_backtesting.py, 29_live_accuracy_check.py, run.py's manual
    sheet -- unaffected). 30_live_executor.py passes per-profile overrides
    (see its RISK_PROFILES) so the identical signal/controller stack runs
    at a different risk-tier ceiling per bot, without duplicating this
    function three times.

    `quantile_extreme_pct` (default 0.90, unaffected for every existing
    caller): threaded straight through to quantile_extreme_signal() below
    -- see that function's own docstring. A higher-leverage profile can
    pass e.g. 0.97 to require a rarer/more extreme move before its
    quantile-extreme branches fire at all, instead of taking the same
    everyday signal main does just sized up.

    `quantile_returns_override`: an alternate log-return Series (e.g. 1h/4h
    bars) for ONLY the quantile-extreme direction check
    (quantile_extreme_signal() calls below) -- lets 30_live_executor.py
    feed in a ticker's own best-backtested interval (see 16_backtesting.py's
    get_cached_quantile_timeframe) without changing what `df`/`returns`
    everything else in this function (regime, vol, forecast, SL/TP
    quantile_levels) still runs on. None (every existing caller) means
    today's exact behavior -- the quantile check uses the same daily
    `returns` as everything else.

    `fc_total_threshold` (default 0.005, unaffected for every existing
    caller -- nothing in this suite currently passes anything else): the
    bar the regime_id==1 fc_total fallback branches (below) must clear to
    fire. Measured live 2026-08-10 that this branch (not qsig) actually
    decides direction 87% of the time across a real 45-signal walk-forward
    sample (ADA/XPL/ENA/LIT/FARTCOIN), underperforming qsig's own 13%
    (-0.09% mean return vs qsig's +0.93%) -- the hypothesis this parameter
    was added to test was that a stricter bar would filter out the weak
    fc_total calls and keep the strong ones. Tested at 0.015 (3x): WRONG.
    n=45->43, total return +1.87%->-23.63%, win rate 40%->37% -- the
    stricter bar cut two of the sample's biggest winners (FARTCOIN
    +15.86%/+11.52%) along with the losers, net worse, not better. Left as
    a real, working parameter (not reverted to a hardcoded constant) since
    a DIFFERENT value might still be worth testing later -- but don't
    re-test 0.015 specifically, that number is already disproven, and
    don't enable any value live without redoing this same walk-forward
    check first.

    `bigger_picture_confirm_fn` (2026-09-14, None for every existing
    caller -- 16_backtesting.py, 29_live_accuracy_check.py, run.py all
    unaffected, byte-for-byte, on purpose): optional `(ticker, side) ->
    bool` callable, checked ONLY on the regime_id==1 quantile-extreme
    LONG/SHORT branches below, requiring a BIGGER-timeframe (e.g. weekly)
    confirmation before a daily-return extreme is trusted as a real
    reversion setup -- explicit user critique: "shouldn't it look at
    weekly or monthly... otherwise we are always entering at median...
    just mean reversion... going back after a spike." `side="high"` for
    the SHORT branch (fading an extreme UP daily move), `side="low"` for
    LONG (fading an extreme DOWN move) -- same convention 30_live_
    executor.py's own _weekly_fade_confirmed() already uses for
    momentum's structure-fade entries, which is what this file passes in.
    None (the default) means "no bigger-picture check" -- unchanged
    behavior. Injected as a callable rather than importing data_loader/
    doing the fetch directly in here specifically so backtesting/
    walk-forward scripts that call generate_plan() many times over
    historical data are NEVER at risk of this making a live network call
    or changing their own results -- only 30_live_executor.py ever
    supplies a real function."""
    price   = float(df["close"].iloc[-1])
    # Signals are judged on CLOSED bars only (2026-11-26). df's last row is
    # today's still-forming daily candle in live use (fetch_ohlcv keeps it);
    # every replay/backtest of these rules judges closed bars, and a partial-
    # day quantile signal at 04:00 UTC survived to the close only 57% of the
    # time (58 coins, 4h-bar check). `price` (entry anchor, SL/TP levels)
    # stays the latest value. Historical windows are unchanged -- their last
    # bar is already closed, see data_loader.drop_forming_bar.
    sig_df = drop_forming_bar(df)
    if len(sig_df) < 30:
        sig_df = df
    returns = sig_df["log_return"].dropna()
    quantile_returns = quantile_returns_override if quantile_returns_override is not None else returns

    # 1. Regime -- ticker passed through 2026-07-30 so detect_regime() can
    # consult 57_regime_method_selector.py's per-ticker significance-tested
    # KMeans-vs-HMM cache instead of always defaulting to HMM (see that
    # function's own docstring). No-op for any ticker not in the cache.
    regime_id, regime_name, regime_strat = detect_regime(sig_df, ticker=ticker)

    # 2. Volatility
    vol = estimate_volatility(returns)

    # 3. Forecast (walk-forward-validated best model → adaptive → ARIMA fallback)
    fc_total, fc_daily, fc_source = forecast_return(returns, horizon=5, df=sig_df, ticker=ticker)
    # v2 forecast (MLE drift filter + RLS + shrinkage, 20_adaptive_forecast.py),
    # computed alongside and logged only -- never drives direction -- so the
    # shadow log scores both forecasts on the same live decisions.
    fc_v2 = None
    if ADAPTIVE_AVAILABLE:
        try:
            _v2 = _r20.adaptive_forecast_v2(sig_df, horizon=5)
            fc_v2 = float(np.log(_v2["fc_prices"][-1] / float(sig_df["close"].iloc[-1])))
        except Exception:
            fc_v2 = None

    # 4. Quantile levels (60-day and 20-day)
    q60 = quantile_levels(returns, price, lookback=60)
    q20 = quantile_levels(returns, price, lookback=20)

    # 5. Monte Carlo + EVT/GPD disaster bounds (two independent estimates
    # of the same "how bad can this get" question -- MC assumes Gaussian
    # shocks, GPD fits actual historical tail behavior; sl2 combines both
    # further down, same "combine multiple independent estimates" pattern
    # q60/q20 already use for SL/TP clamps).
    mc = mc_var_levels(price, vol["current_vol"])
    gpd = gpd_var_levels(returns, price)

    # 6. Trend
    # 2026-08-14 fix (real incident: APT LONG kept re-firing for 8+ hours
    # live while price fell steadily) -- df's last row is TODAY's
    # still-forming bar (data_loader's fetch_ohlcv/ccxt daily candle
    # updates continuously intraday, not just at close), so a trend read
    # off the full series can sit in NEUTRAL (which vetoes nothing, see
    # the fc_total branches below) and get whipsawed as today's price
    # moves, instead of reflecting the actual multi-day picture it's
    # supposed to anchor against. Excluding it makes this a genuine
    # higher-timeframe confirmation: "what did price do through yesterday's
    # close," not "what is it doing right now." Applies identically in
    # backtest (window.iloc[:i+1] in 16_backtesting.py's walk-forward --
    # df's last row there is day i's own already-closed bar, so this shifts
    # the trend read to i-1-and-earlier there too) -- same logic, live and
    # backtested, not two different behaviors.
    trend, trend_strength = detect_trend(df["close"].iloc[:-1])

    # ── Direction Decision ──────────────────────────────────
    direction = "NO TRADE"
    conviction = 0.0
    crisis_pilot = False
    # True only for the two quantile-extreme branches below (regime_id==1,
    # price at/beyond the 10th/90th percentile) -- NOT the fc_total fallback
    # branches in the same regime, and not the crisis-pilot quantile check
    # above (that one's already separately tagged via crisis_pilot). Lets
    # 30_live_executor.py/29_live_accuracy_check.py track this specific
    # signal's own hit rate, same as ml_signal/bayes_signal already are.
    quantile_signal = False
    override_name = None   # set below if 62_strategy_selector.py has validated a
                             # different engine for this ticker -- see that block's
                             # own comment further down for the full rationale

    if regime_id == 2:
        direction = "NO TRADE"
        conviction = 0.0
        # Narrow pilot: Crisis is otherwise a blanket no-trade regime.
        # Only take a (heavily capped) trade here if Script 21's
        # walk-forward validation has specifically found H-inf -- not
        # LQR/RSLQR -- to win this ticker's Crisis regime, backed by
        # enough out-of-sample days to trust it (see crisis_pilot_eligible).
        # Entry logic mirrors the mean-reversion regime below: extreme
        # quantile levels are the same "is this overextended" signal,
        # just gated far more strictly before it's allowed to fire here.
        if CONTROL_AVAILABLE and _flag("CONTROLLER_WALKFORWARD_SELECTION"):
            try:
                eligible, _ = crisis_pilot_eligible(ticker, sig_df)
            except Exception:
                eligible = False
            if eligible:
                crisis_qsig = quantile_extreme_signal(quantile_returns, lookback=60,
                                                       extreme_pct=quantile_extreme_pct)
                # Trend veto added 2026-07-28 -- this branch had NO check
                # against `trend` at all, the exact gap already found and
                # fixed (2026-07-24) on the regime_id==1 quantile-extreme
                # branch below. Currently dormant (LIVE_EXECUTE_CRISIS_PILOT
                # is False in 30_live_executor.py, paper-tracked only via
                # Script 29), but fixed now rather than left as a live
                # landmine for whenever that flag is flipped. Same bar as
                # the regime_id==1 branch: NEUTRAL still passes, only a
                # direct contradiction with the confirmed trend is blocked.
                if crisis_qsig["direction"] == "LONG" and trend != "BEARISH":
                    direction = "LONG"
                    conviction = min(0.4 + abs(crisis_qsig["last_return"] - crisis_qsig["threshold"]) * 10, 1.0)
                    crisis_pilot = True
                elif crisis_qsig["direction"] == "SHORT" and trend != "BULLISH":
                    direction = "SHORT"
                    conviction = min(0.4 + abs(crisis_qsig["last_return"] - crisis_qsig["threshold"]) * 10, 1.0)
                    crisis_pilot = True
    elif regime_id == 0:  # trending
        if trend == "BULLISH" and fc_total > 0:
            direction = "LONG"
            conviction = min(0.3 + trend_strength * 5 + abs(fc_total) * 4, 1.0)
        elif trend == "BEARISH" and fc_total < 0:
            direction = "SHORT"
            conviction = min(0.3 + trend_strength * 5 + abs(fc_total) * 4, 1.0)
    elif regime_id == 1:  # mean-reverting
        # Trend veto added 2026-07-24: this quantile-extreme branch used to
        # fire on "price near a 60d high/low" with NO check against `trend`
        # at all, unlike the fc_total branch just below it -- confirmed
        # causing a real live loss (XMR shorted here while trend was
        # genuinely BULLISH for 3+ straight days; the position was fighting
        # a real, sustained move, not calling a range-bound reversion).
        # Requiring the trend NOT actively confirm the opposite direction
        # doesn't require agreement (NEUTRAL still passes, same bar the
        # fc_total branch already uses) -- it only blocks the case where
        # the quantile signal and the trend filter directly contradict
        # each other.
        #
        # Fixed 2026-07-27: this used to compare `price` against a PRICE
        # level built from `price` itself (q60.get(0.10) = price *
        # exp(qr)), which is circular -- since qr (the 10th percentile of
        # returns) is almost always negative, that level is *by
        # construction* almost always below price, making the LONG check
        # here nearly unsatisfiable (confirmed empirically: BTC/ETH/SOL all
        # showed q60[0.10] < price and q60[0.90] > price, and a live scan
        # found 0/58 tickers ever setting quantile_signal). Now compares
        # the REALIZED return against the return-distribution's quantile
        # directly via quantile_extreme_signal() -- same unit on both
        # sides, no circularity.
        qsig = quantile_extreme_signal(quantile_returns, lookback=60, extreme_pct=quantile_extreme_pct)
        if (qsig["direction"] == "LONG" and trend != "BEARISH"
                and (bigger_picture_confirm_fn is None or bigger_picture_confirm_fn(ticker, "low"))):
            direction = "LONG"
            conviction = min(0.4 + abs(qsig["last_return"] - qsig["threshold"]) * 10, 1.0)
            quantile_signal = True
        elif (qsig["direction"] == "SHORT" and trend != "BULLISH"
                and (bigger_picture_confirm_fn is None or bigger_picture_confirm_fn(ticker, "high"))):
            direction = "SHORT"
            conviction = min(0.4 + abs(qsig["last_return"] - qsig["threshold"]) * 10, 1.0)
            quantile_signal = True
        elif fc_total > fc_total_threshold and trend in ("BULLISH", "NEUTRAL"):
            direction = "LONG"
            conviction = min(0.2 + abs(fc_total) * 3, 0.85)
        elif fc_total < -fc_total_threshold and trend in ("BEARISH", "NEUTRAL"):
            direction = "SHORT"
            conviction = min(0.2 + abs(fc_total) * 3, 0.85)

    # ── Per-ticker validated strategy override (2026-09-12) ──────
    # 62_strategy_selector.py walk-forward + Bonferroni-bootstrap validates
    # each ticker's engine against THIS function (TradePlanner) as the
    # default, across all 16_backtesting.py's STRATEGIES -- see that
    # script's own module docstring for the full methodology (paired daily-
    # return bootstrap, most-robust-CI-lower-bound wins, burden of proof on
    # the challenger). Checked here, once, right where the direction/
    # conviction this function's own branches above just decided is still
    # live but nothing downstream (ML/Bayes/control-filter/macro
    # confirmation, leverage, SL/TP) has run yet -- so an override
    # participates in every one of those exactly like a normal signal
    # would, not bolted on after the fact.
    #
    # Deliberately does NOT apply inside regime_id==2 (Crisis) -- that
    # blanket no-trade default (and the narrow, separately-validated
    # crisis_pilot exception above) is a deliberate, hard-won safety
    # decision, not something a simpler alternate strategy's backtested
    # edge (measured across ALL regimes pooled, not specifically validated
    # FOR crisis conditions) should be allowed to override.
    #
    # No native confidence score exists for the alternate strategies (they
    # emit a bare -1/0/+1, not a calibrated conviction) -- override_conviction
    # is scaled off how cleanly the switch cleared 62_strategy_selector.py's
    # own cross-period consistency check (OVERRIDE_CONVICTION_MIN/MAX's own
    # comment above), not a single flat guess. Fails open on any missing
    # cache/import/malformed-signal error -- falls through to whatever
    # direction the branches above already decided, same contract as every
    # other confirmation layer in this function.
    if regime_id != 2:
        override_name, override_conviction = _get_strategy_override(ticker)
        if override_name:
            try:
                _r16 = _im("16_backtesting")
                live_sig = float(_r16.STRATEGIES[override_name](sig_df)[-1])
                if live_sig > 0:
                    direction, conviction = "LONG", override_conviction
                elif live_sig < 0:
                    direction, conviction = "SHORT", override_conviction
                else:
                    direction, conviction = "NO TRADE", 0.0
                quantile_signal = False
                crisis_pilot = False
            except Exception:
                override_name = None   # fail open -- report no override took effect

    # ── No trade → return early ─────────────────────────────
    if direction == "NO TRADE":
        return {
            "ticker": ticker, "price": price, "direction": direction,
            "regime": regime_name, "trend": trend, "conviction": 0,
            "leverage": 1.0, "entry": "-", "sl1": "-", "sl2": "-",
            "tp1": "-", "tp2": "-", "position_pct": 0, "shares": 0,
            "rr": 0, "vol": vol, "mc": mc, "gpd": gpd, "q60": q60, "q20": q20,
            "fc_total": fc_total, "fc_v2": fc_v2, "fc_source": fc_source, "ml": None, "bayes_detect": None,
            "control_filter": None,
            "crisis_pilot": False, "quantile_signal": False, "controller_method": "n/a",
            "event_risk": {"active": False}, "strategy_override": override_name,
            "hit_probability": None,
        }

    # ── ML confirmation (Script 25) — bounded conviction modulator ──
    # Same pattern as the LQR leverage modulator below: a validated
    # secondary signal that sharpens or softens conviction, never a
    # replacement for the regime/trend/quantile decision above and
    # never enough on its own to flip a trade. Modulator weight is
    # adaptive (see signal_modulator_weight above) -- starts at the old
    # fixed 30% and moves toward this signal's own proven track record
    # once Script 29 has graded enough of its calls; conviction stays
    # capped at 1.0.
    # Layer trace (2026-10-05, architecture review #1): conviction after each
    # modulator plus each one's raw (pre-clip) factor, carried on the plan so
    # 30_live_executor logs it on every candidate row. Logging only -- lets
    # layer_ablation_report.py replay "what if layer X were 1.0".
    layer_trace = {"conv_base": conviction, "ml_factor": 1.0, "bayes_factor": 1.0,
                   "control_factor": 1.0, "macro_factor": 1.0,
                   "ml_ran": False, "ml_weight": None, "bayes_weight": None, "control_weight": None}

    ml_result = None
    if _flag("ML_AVAILABLE"):
        try:
            symbol = SYMBOLS.get(ticker) or COMMON_SYMBOLS.get(ticker)
            ml_result = (get_best_ml_signal(symbol, ticker_df=sig_df) if symbol
                         else get_ml_signal(sig_df))
            agrees    = (ml_result["signal"] == "LONG"  and direction == "LONG") or \
                        (ml_result["signal"] == "SHORT" and direction == "SHORT")
            disagrees = (ml_result["signal"] == "LONG"  and direction == "SHORT") or \
                        (ml_result["signal"] == "SHORT" and direction == "LONG")
            ml_weight = signal_modulator_weight("ml_correct")
            layer_trace["ml_ran"], layer_trace["ml_weight"] = True, ml_weight
            if agrees:
                layer_trace["ml_factor"] = 1.0 + ml_weight * ml_result["confidence"]
                conviction = min(conviction * (1.0 + ml_weight * ml_result["confidence"]), 1.0)
            elif disagrees:
                layer_trace["ml_factor"] = 1.0 - ml_weight * ml_result["confidence"]
                conviction = conviction * (1.0 - ml_weight * ml_result["confidence"])
            # ml_result["signal"] == "FLAT" -> model itself isn't confident, no adjustment
        except Exception:
            pass

    # ── Bayesian detection confirmation (Script 43) — same bounded-
    # conviction-modulator pattern as ML above, a second and differently-
    # derived opinion. H0: return ~ N(-delta, sigma^2) vs H1 ~
    # N(+delta, sigma^2), prior P(up) from Script 31's real Beta-Binomial
    # win-rate posterior (not an assumed 50/50). Purely a function of
    # this ticker's own return history -- no live/network fetch, so
    # unlike the ML block above it's already lookahead-safe for Script
    # 16's TradePlanner backtest.
    #
    # Deliberately uses SYMMETRIC (0-1 loss) costs here, not Script 43's
    # own 2:1 asymmetric costs: that asymmetry was designed for a
    # risk-averse standalone diagnostic, and checked against real data
    # it makes the decision "LONG" for nearly every input (verified: on
    # ETH, the asymmetric threshold came out at -0.26, far outside any
    # realistic daily return, because delta -- the mean-return magnitude
    # in the denominator of Script 43's closed-form threshold -- is
    # intrinsically tiny). A confirmation signal feeding conviction
    # should be a neutral second opinion, not skewed by a cost ratio
    # that isn't about direction at all. Evaluates the posterior
    # P(H1|x) directly from the two Gaussian likelihoods instead of
    # Script 43's threshold-on-x formula, for the same reason -- no
    # division by delta, so no blowup regardless of how small it is.
    bayes_result = None
    if BAYES_DETECT_AVAILABLE and len(returns) >= 60:
        try:
            bayes_result = bayes_posterior(returns)
            bayes_signal = bayes_result["signal"]
            bayes_confidence = bayes_result["confidence"]

            agrees    = (bayes_signal == "LONG"  and direction == "LONG") or \
                        (bayes_signal == "SHORT" and direction == "SHORT")
            disagrees = (bayes_signal == "LONG"  and direction == "SHORT") or \
                        (bayes_signal == "SHORT" and direction == "LONG")
            bayes_weight = signal_modulator_weight("bayes_correct")
            layer_trace["bayes_weight"] = bayes_weight
            if agrees:
                layer_trace["bayes_factor"] = 1.0 + bayes_weight * bayes_confidence
                conviction = min(conviction * (1.0 + bayes_weight * bayes_confidence), 1.0)
            elif disagrees:
                layer_trace["bayes_factor"] = 1.0 - bayes_weight * bayes_confidence
                conviction = conviction * (1.0 - bayes_weight * bayes_confidence)
        except Exception:
            pass

    # ── Control-filter confirmation (Script 52) — same bounded-
    # conviction-modulator pattern as ML/Bayes above. Ported from the
    # Stocks.Quant.AI sibling project's control-theory noise-filtering
    # suite (dead-zone gate + sigma-mod/e-mod shrinkage), which this
    # project had no equivalent of. The dead-zone gate answers a
    # different question than ML/Bayes: not "does a second model agree
    # with my direction" but "does the underlying forecast even clear
    # the noise floor, or is this move indistinguishable from the
    # asset's own recent chatter". should_trade=True is treated as
    # agreement (boosts conviction, scaled by the e-mod adaptive_lambda
    # as a confidence proxy); should_trade=False is treated as
    # disagreement (dampens conviction) -- same as a disagreeing ML/Bayes
    # call, never a hard veto. signal_modulator_weight("control_correct")
    # falls back to FIXED_MODULATOR_WEIGHT today (no "control_correct"
    # column exists yet in predictions_log.csv) -- becomes adaptive for
    # free once Script 29's logging is extended to grade it, same as
    # ML/Bayes did.
    control_result = None
    if CONTROL_FILTER_AVAILABLE:
        try:
            controller = ControlFilteredForecast()
            # NOT out-of-sample forecast errors (2026-10-28 wiring audit): no
            # graded per-ticker forecast history exists (predictions_log.csv was
            # archived at the 10/9 reset), so e-mod's lambda = 1/(1+10*MAE) runs
            # on de-meaned recent returns -- in practice a volatility damper
            # (~0.76 at 4% daily vol). Swap in real errors once they exist.
            recent_return_deviations = returns.iloc[-30:].values - returns.iloc[-30:].mean()
            control_result = controller.filter_forecast(
                raw_forecast=fc_total, forecast_error_std=vol["daily_vol"],
                recent_oos_errors=recent_return_deviations)
            control_weight = signal_modulator_weight("control_correct")
            layer_trace["control_weight"] = control_weight
            if control_result["should_trade"]:
                layer_trace["control_factor"] = 1.0 + control_weight * control_result["adaptive_lambda"]
                conviction = min(conviction * (1.0 + control_weight * control_result["adaptive_lambda"]), 1.0)
            else:
                layer_trace["control_factor"] = 1.0 - control_weight
                conviction = conviction * (1.0 - control_weight)
        except Exception:
            pass

    # ── Macro-event confirmation (Script 45... no, macro_events.py) ──
    # Same bounded-conviction-modulator pattern as ML/Bayes/control-filter
    # above (2026-08-19) -- checks the FOMC/crypto-policy calendar AND live
    # RSS headlines (news_feed.py) for this ticker. Bidirectional (applies
    # to LONG and SHORT alike, unlike seasonal_bias.py's one-sided dampener
    # elsewhere in this suite) -- event-day risk is elevated volatility
    # either way, not a directional bet. Never flips direction to NO TRADE
    # by itself, same "dampen, don't veto" philosophy as the three
    # modulators above -- direction is meanrevert's own call; this only
    # says "trust it a bit less, size it down" while something real is
    # happening. Skipped entirely (no-op) when direction is already NO
    # TRADE -- nothing to dampen.
    event_risk = {"active": False}
    if direction != "NO TRADE":
        try:
            event_risk = macro_events.get_event_risk(ticker)
            if event_risk["active"]:
                layer_trace["macro_factor"] = event_risk["conviction_mult"]
                conviction = conviction * event_risk["conviction_mult"]
        except Exception:
            pass   # a feed/calendar hiccup should never block a plan generate_plan()
                   # would otherwise have produced -- same fail-open philosophy as
                   # every other confirmation layer in this function.

    # ── Leverage ────────────────────────────────────────────
    # calc_leverage's own regime_cap (1.0 for regime_id==2) combined with its
    # max(1.0, ...) floor already forces exactly 1x for any Crisis-regime
    # call, pilot or not -- no separate clamp needed here.
    leverage, controller_method = calc_leverage(regime_id, vol["ann_vol"], conviction, df=sig_df, ticker=ticker,
                                                 max_leverage=max_leverage)

    # ── Stop Loss & Take Profit ─────────────────────────────
    cv = vol["current_vol"]
    # TP multipliers scale with conviction: stronger setups get wider
    # profit targets, so R:R reflects actual signal strength instead of
    # being a fixed constant.
    #
    # 2026-08-07: tried halving TP1/TP2 off a real-but-small sample (11
    # trades over one week across ADA/XPL/ENA/LIT/FARTCOIN, where TP was
    # only reached 2/11 times) on the theory that these targets are sized
    # for a hold longer than any position actually gets. Reverted after
    # validating against the FULLER walk-forward record (38 signals, ~8
    # months, same 5 tickers): the halved TP1 did reach target more often
    # (16/38 -> 18/38) and nudged win rate up (45% -> 50%), but cutting the
    # reward on every win roughly in half cost far more than the better
    # hit-rate gained -- total walk-forward return went from +11.41% (this,
    # the original sizing) to -60.34% (halved). The bad one-week stretch
    # that motivated the change was real but not representative -- see
    # this file's git history / conversation log for the full comparison,
    # not just this comment's summary. Left unchanged pending a fix that
    # targets the actual cause (an emerging-trend detection lag letting
    # counter-trend entries through -- see 15_regime_detection.py /
    # detect_trend()'s known gap) rather than the symptom.
    atr_mult_sl1 = 1.5
    atr_mult_sl2 = 3.0
    atr_mult_tp1 = 1.5 + conviction * 1.5   # R:R ranges ~1.0R to ~2.0R
    atr_mult_tp2 = 3.0 + conviction * 3.0   # R:R2 ranges ~2.0R to ~4.0R

    if direction == "LONG":
        entry = price
        sl1   = price * (1 - atr_mult_sl1 * cv)
        sl2   = max(mc["mc_var_95"], price * (1 - atr_mult_sl2 * cv))
        if gpd:
            # GPD is fit on ACTUAL historical tail behavior, not a Gaussian
            # shock assumption -- same "take the least extreme of multiple
            # independent estimates" combination as mc_var_95/ATR above,
            # just adding a fat-tail-aware third input.
            sl2 = max(sl2, gpd["gpd_down"])
        tp1   = price * (1 + atr_mult_tp1 * cv)
        tp2   = min(q60.get(0.90, price * 1.10),
                    price * (1 + atr_mult_tp2 * cv))

        # Clamp TP to quantile resistance if lower
        if q60.get(0.75):
            tp1 = max(tp1, q60[0.75])
        if q60.get(0.95):
            tp2 = min(tp2, q60[0.95]) if q60[0.95] > tp1 else tp2

        # Clamp SL to quantile support if higher
        if q20.get(0.05):
            sl2 = max(sl2, q20[0.05])

    else:  # SHORT
        entry = price
        sl1   = price * (1 + atr_mult_sl1 * cv)
        sl2   = min(mc["mc_up_95"], price * (1 + atr_mult_sl2 * cv))
        if gpd:
            sl2 = min(sl2, gpd["gpd_up"])
        tp1   = price * (1 - atr_mult_tp1 * cv)
        tp2   = max(q60.get(0.10, price * 0.90),
                    price * (1 - atr_mult_tp2 * cv))

        if q60.get(0.25):
            tp1 = min(tp1, q60[0.25])
        if q60.get(0.05):
            tp2 = max(tp2, q60[0.05]) if q60[0.05] < tp1 else tp2

        if q20.get(0.95):
            sl2 = min(sl2, q20[0.95])

    # ── SL/TP Hit Probability (2026-09-14, see barrier_hit_probability()
    # docstring -- explicit user request: "a mathematical formula that
    # tells us the probability it will hit this SL or TP, and that
    # should also influence our decision"). Computed here, right after
    # entry/sl1/tp1 are final and before position sizing, so it can
    # actually influence that sizing below rather than being a purely
    # cosmetic number attached after the fact.
    # TP1 is always the NEARER target (2026-10-28). tp2's cap above is a ONE-day
    # return quantile (~1.3 daily vols) while tp1 is 1.5-3 vols out, so tp2
    # landed inside tp1 on 99.4% of live meanrevert orders -- an inverted
    # ladder, and "TP1 hit" logic (e.g. cancelling a resting tranche-2 add)
    # fired on the wrong fill. Exit prices are unchanged, only their order.
    if abs(tp2 - entry) < abs(tp1 - entry):
        tp1, tp2 = tp2, tp1

    hit_probability = barrier_hit_probability(entry, sl1, tp1, direction, sigma=returns.std())
    if hit_probability < HIT_PROBABILITY_FLOOR:
        # Geometry alone says this is a bad bet (tp1 sits far more than
        # ~2.3x farther than sl1, in log-price terms) regardless of how
        # the regime/quantile/trend signal above scored it -- reject
        # rather than size it like every other trade. Same dict shape as
        # the early "NO TRADE" return above.
        return {
            "ticker": ticker, "price": price, "direction": "NO TRADE",
            "regime": regime_name, "trend": trend, "conviction": 0,
            "leverage": 1.0, "entry": "-", "sl1": "-", "sl2": "-",
            "tp1": "-", "tp2": "-", "position_pct": 0, "shares": 0,
            "rr": 0, "vol": vol, "mc": mc, "gpd": gpd, "q60": q60, "q20": q20,
            "fc_total": fc_total, "fc_v2": fc_v2, "fc_source": fc_source, "ml": ml_result, "bayes_detect": bayes_result,
            "control_filter": control_result,
            "crisis_pilot": False, "quantile_signal": False, "controller_method": "n/a",
            "event_risk": event_risk, "strategy_override": override_name,
            "hit_probability": round(hit_probability, 3),
        }

    # ── Position Sizing ─────────────────────────────────────
    # Risk-per-trade scaled by this trade's own conviction instead of a
    # flat MAX_RISK_PCT for every ticker -- a high-conviction setup (e.g.
    # ZEC on a strong breakout) gets up to 1.5x the base risk budget, a
    # marginal one (e.g. a weak ETH signal) as little as 0.5x. Reuses the
    # conviction score already computed above (regime/trend/quantile,
    # sharpened by Script 25's ML confirmation) rather than a new metric.
    # Then modestly nudged by hit_probability above: favorable geometry
    # (tp1 closer than sl1, hit_probability above the neutral 0.5) grows
    # the budget up to +15%, unfavorable-but-still-above-the-floor
    # geometry shrinks it up to -30% -- bounded so this never dominates
    # the regime/quantile/trend conviction that set the base value, an
    # adjustment on top of the existing decision, not a second decision.
    stop_pct = abs(entry - sl1) / entry
    hit_prob_factor = float(np.clip(hit_probability / 0.5, 0.7, 1.15))
    risk_scale = (0.5 + conviction) * hit_prob_factor
    layer_trace.update({"conv_final": conviction, "hit_probability": hit_probability,
                        "hit_prob_factor": hit_prob_factor, "risk_scale": risk_scale})
    shares, position_pct = calc_position_size(capital, price, stop_pct, leverage,
                                               max_risk_pct=max_risk_pct * risk_scale,
                                               max_position_pct=max_position_pct)

    # ── Risk:Reward ─────────────────────────────────────────
    risk   = abs(entry - sl1)
    reward = abs(tp1 - entry)
    rr     = round(reward / risk, 2) if risk > 1e-9 * entry else 0.0   # relative, not a $0.001 floor -- was always 0 on cheap coins

    return {
        "ticker": ticker, "price": price, "direction": direction,
        "regime": regime_name, "trend": trend,
        "conviction": round(conviction, 2),
        "leverage": leverage,
        # Precision must scale with price, not a fixed 2 decimals -- see
        # price_decimals()'s docstring for why a sub-cent token otherwise
        # gets its stop-loss silently rounded to the same value as entry.
        "entry": round(entry, price_decimals(entry)),
        "sl1": round(sl1, price_decimals(sl1)), "sl2": round(sl2, price_decimals(sl2)),
        "tp1": round(tp1, price_decimals(tp1)), "tp2": round(tp2, price_decimals(tp2)),
        "position_pct": position_pct, "shares": shares,
        "rr": rr, "hit_probability": round(hit_probability, 3), "layer_trace": layer_trace,
        "vol": vol, "mc": mc, "gpd": gpd, "q60": q60, "q20": q20,
        "fc_total": fc_total, "fc_v2": fc_v2, "fc_source": fc_source, "ml": ml_result, "bayes_detect": bayes_result,
        "control_filter": control_result,
        "crisis_pilot": crisis_pilot, "quantile_signal": quantile_signal,
        "controller_method": controller_method,
        "event_risk": event_risk, "strategy_override": override_name,
    }


# ============================================================
# Portfolio-Level Risk Adjustment
# ============================================================
def apply_portfolio_risk_adjustments(trades, assets_data=None):
    """Gross exposure cap + copula concentration adjustment, applied
    in-place to a list of actionable (LONG/SHORT) plans. Shared by the
    manual sheet (main()) and Script 30's live executor so real orders
    get the same book-wide risk treatment as the printed plan."""
    if not trades:
        return trades

    raw_total_alloc = sum(p["position_pct"] for p in trades)
    if raw_total_alloc > MAX_GROSS_EXPOSURE_PCT:
        weights = [p["position_pct"] * max(p["conviction"], 0.05) for p in trades]
        total_weight = sum(weights)
        for p, w in zip(trades, weights):
            new_pct = min(MAX_GROSS_EXPOSURE_PCT * w / total_weight, MAX_POSITION_PCT)
            scale = new_pct / p["position_pct"] if p["position_pct"] > 0 else 0.0
            p["position_pct"] = new_pct
            p["shares"] *= scale
        # NOTE: this is raw leveraged notional (sum of shares*entry / capital
        # across THIS cycle's new candidate trades, before dividing by each
        # trade's leverage) -- not real margin/capital committed. It will
        # routinely run into the hundreds of percent at 10-15x leverage even
        # when actual portfolio margin utilization (checked separately,
        # against a much lower ceiling) is nowhere near it. This step only
        # rescales the batch of new candidates by conviction; it's not a
        # portfolio-wide overexposure alarm.
        print(f"\n  !! RAW LEVERAGED NOTIONAL (pre-margin, this cycle's new "
              f"candidates) {raw_total_alloc:.1f}% exceeds {MAX_GROSS_EXPOSURE_PCT:.0f}% "
              f"pre-scaling cap — redistributing by conviction (higher-conviction "
              f"trades keep more, weaker ones cut more). NOT the same as real "
              f"portfolio margin utilization, printed separately.")

    if COPULA_AVAILABLE and assets_data is not None:
        print(f"\n  {'─'*56}")
        print("  CONCENTRATION RISK CHECK (Copula Tail Dependence)")
        print(f"  {'─'*56}")
        try:
            positions = [(p["ticker"], p["direction"], p["position_pct"])
                         for p in trades]
            risk_mult, pair_risks = get_concentration_adjustment(
                assets_data, positions)
            print(f"  Risk multiplier: {risk_mult:.2f}x")
            if risk_mult > 1.3:
                adj_factor = 1.0 / risk_mult
                print(f"  !! CONCENTRATED — reduce all positions by {(1-adj_factor)*100:.0f}%")
                for p in trades:
                    p["position_pct"] *= adj_factor
                    p["shares"] *= adj_factor
            else:
                print("  Concentration OK — no adjustment needed.")
            if pair_risks:
                print("  Correlated pairs (tail dep > 15%):")
                for pair, td in sorted(pair_risks.items(), key=lambda x: -x[1]):
                    print(f"    {pair}: {td:.3f}")
        except Exception as e:
            print(f"  Copula check failed: {e}")

    return trades


# ============================================================
# Display
# ============================================================
def print_plan(plan):
    t = plan["ticker"]
    d = plan["direction"]

    icon = {"LONG": ">>", "SHORT": "<<", "NO TRADE": "--"}.get(d, "--")
    print(f"\n{'='*60}")
    print(f"  {icon}  {t}  |  {d}  |  {format_price(plan['price'])}")
    print(f"{'='*60}")
    print(f"  Regime:     {plan['regime']}")
    print(f"  Trend:      {plan['trend']}")
    print(f"  Conviction: {plan['conviction']:.0%}")
    fc_target = plan['price'] * np.exp(plan['fc_total'])
    print(f"  5d Forecast:{plan['fc_total']:+.4f} ({plan['fc_total']*100:+.2f}%)  "
          f"-> {format_price(fc_target)}")
    fc_src = plan["fc_source"]   # forecast_return() always supplies a non-empty source string
    lev_src = {"lqr": "LQR optimal", "rslqr": "RSLQR optimal", "hinf": "H-inf optimal"}.get(
        plan.get("controller_method"), plan.get("controller_method", "heuristic"))
    print(f"  Sources:    forecast={fc_src}  leverage={lev_src}")
    ml = plan.get("ml")
    if ml:
        print(f"  ML confirm: {ml['signal']}  (conf={ml['confidence']:.0%}, "
              f"recent_acc={ml['recent_test_acc']:.0%}, "
              f"interval={ml.get('interval_used', '1d')})")
    bd = plan.get("bayes_detect")
    if bd:
        print(f"  Bayes confirm: {bd['signal']}  (conf={bd['confidence']:.0%}, "
              f"P(up|x)={bd['p_up']:.0%}, prior_P(up)={bd['prior_p_up']:.0%})")

    if d == "NO TRADE":
        print("  Action:     STAY OUT — regime/conditions unfavorable")
        v = plan["vol"]
        print(f"  Vol:        daily={v['daily_vol']*100:.2f}%  ann={v['ann_vol']*100:.1f}%"
              f"  garch={'%.2f%%' % (v['garch_vol']*100) if v['garch_vol'] else 'N/A'}")
        return

    print(f"  {'─'*56}")
    print(f"  Leverage:   {plan['leverage']}x")
    print(f"  Entry:      {format_price(plan['entry']):>12}")
    print(f"  Stop Loss 1:{format_price(plan['sl1']):>12}  ({abs(plan['entry']-plan['sl1'])/plan['entry']*100:>+.2f}%)")
    print(f"  Stop Loss 2:{format_price(plan['sl2']):>12}  ({abs(plan['entry']-plan['sl2'])/plan['entry']*100:>+.2f}%)")
    print(f"  Take Profit1:{format_price(plan['tp1']):>11}  ({abs(plan['tp1']-plan['entry'])/plan['entry']*100:>+.2f}%)")
    print(f"  Take Profit2:{format_price(plan['tp2']):>11}  ({abs(plan['tp2']-plan['entry'])/plan['entry']*100:>+.2f}%)")
    print(f"  {'─'*56}")
    print(f"  Risk:Reward: {plan['rr']}R")
    print(f"  Position:    {plan['position_pct']:.1f}% of capital  ({plan['shares']:.4f} shares)")
    print(f"  Max Risk:    ${CAPITAL * MAX_RISK_PCT:,.0f} ({MAX_RISK_PCT*100:.0f}% of ${CAPITAL:,.0f})")

    v = plan["vol"]
    print(f"  Vol:         daily={v['daily_vol']*100:.2f}%  ann={v['ann_vol']*100:.1f}%"
          f"  garch={'%.2f%%' % (v['garch_vol']*100) if v['garch_vol'] else 'N/A'}")

    mc = plan["mc"]
    print(f"  MC 21d:      95%ile={format_price(mc['mc_var_95'])}–{format_price(mc['mc_up_95'])}"
          f"  median={format_price(mc['mc_median'])}")


def plot_plan(plan):
    if plan["direction"] == "NO TRADE":
        return

    plt.style.use(PLOT_STYLE)
    fig, ax = plt.subplots(figsize=(10, 4))
    t  = plan["ticker"]
    p  = plan["price"]
    d  = plan["direction"]

    levels = [
        ("SL2",  plan["sl2"], "#B71C1C", "--"),
        ("SL1",  plan["sl1"], "#F44336", "-"),
        ("Entry", plan["entry"], "white", "-"),
        ("TP1",  plan["tp1"], "#4CAF50", "-"),
        ("TP2",  plan["tp2"], "#1B5E20", "--"),
    ]
    if d == "SHORT":
        levels = levels[::-1]

    y_vals = [l[1] for l in levels]
    y_min, y_max = min(y_vals) * 0.995, max(y_vals) * 1.005

    for label, val, color, ls in levels:
        ax.axhline(val, color=color, linestyle=ls, lw=2, alpha=0.8)
        ax.text(0.02, val, f"  {label}: {format_price(val)}", transform=ax.get_yaxis_transform(),
                va="bottom" if val < p else "top", fontsize=9, fontweight="bold", color=color)

    # Fill zones
    ax.axhspan(plan["sl1"], plan["entry"], alpha=0.08, color="red")
    ax.axhspan(plan["entry"], plan["tp1"], alpha=0.08, color="green")

    mc = plan["mc"]
    ax.axhspan(mc["mc_var_95"], mc["mc_up_95"], alpha=0.04, color="blue",
               label="MC 95% range")

    ax.set_ylim(y_min, y_max)
    ax.set_xlim(0, 1)
    ax.set_xticks([])
    ax.set_ylabel("Price ($)", fontsize=9)
    ax.legend(fontsize=8, loc="upper right")
    ax.set_title(f"{t}  |  {d} {plan['leverage']}x  |  "
                 f"R:R={plan['rr']}  |  Conv={plan['conviction']:.0%}  |  "
                 f"{plan['regime']}", fontsize=11, fontweight="bold")
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.show()


# ============================================================
# Main
# ============================================================
def main():
    print("=" * 60)
    print("  TRADE PLANNER — MANUAL EXECUTION SHEET")
    print(f"  Capital: ${CAPITAL:,.0f}  |  Max Risk/Trade: {MAX_RISK_PCT*100:.0f}%")
    print(f"  Horizon: {HORIZON_DAYS}d  |  MC Paths: {MC_PATHS:,}")
    print("=" * 60)

    assets_data = load_all_assets(period_days=LOOKBACK_DAYS)
    if ML_AVAILABLE:
        # Pre-warm funding-rate cache once, in parallel, before the per-ticker
        # loop below -- get_best_ml_signal fetches funding per-ticker, and a
        # cold sequential fetch there (~18-80s/ticker) would multiply badly
        # across 9-10 tickers in a live run.
        load_all_funding(symbols={t: (SYMBOLS.get(t) or COMMON_SYMBOLS.get(t))
                                   for t in assets_data if (SYMBOLS.get(t) or COMMON_SYMBOLS.get(t))})
    plans = []

    for ticker, df in assets_data.items():
        try:
            plan = generate_plan(ticker, df)
            plans.append(plan)
            print_plan(plan)
            plot_plan(plan)
        except Exception as e:
            print(f"\n  {ticker}: Error — {e}")

    # ── Summary Table ───────────────────────────────────────
    trades   = [p for p in plans if p["direction"] != "NO TRADE"]
    no_trade = [p for p in plans if p["direction"] == "NO TRADE"]

    apply_portfolio_risk_adjustments(trades, assets_data)

    print(f"\n\n{'='*60}")
    print("  TRADE SHEET SUMMARY")
    print(f"{'='*60}")

    if trades:
        print(f"\n  ACTIONABLE ({len(trades)} assets):")
        print(f"  {'Ticker':<10} {'Dir':<6} {'Lev':>4} {'Entry':>12} "
              f"{'SL1':>12} {'TP1':>12} {'R:R':>5} {'Conv':>5} {'Pos%':>6}")
        print(f"  {'─'*78}")
        for p in sorted(trades, key=lambda x: -x["conviction"]):
            tag = "  [CRISIS PILOT]" if p.get("crisis_pilot") else ""
            print(f"  {p['ticker']:<10} {p['direction']:<6} {p['leverage']:>3.0f}x "
                  f"${p['entry']:>10,.2f} ${p['sl1']:>10,.2f} "
                  f"${p['tp1']:>10,.2f} {p['rr']:>4.1f}R "
                  f"{p['conviction']:>4.0%} {p['position_pct']:>5.1f}%{tag}")

    if no_trade:
        print(f"\n  NO TRADE ({len(no_trade)} assets): "
              f"{', '.join(p['ticker'] for p in no_trade)}")

    total_alloc = sum(p["position_pct"] for p in trades)
    print(f"\n  Total allocation: {total_alloc:.1f}% of capital")
    print(f"  Remaining cash:  {max(0, 100 - total_alloc):.1f}%")
    print(f"  Gross cap:       {MAX_GROSS_EXPOSURE_PCT:.0f}%  |  "
          f"Per-position cap: {MAX_POSITION_PCT:.0f}%")

    print("\nTrade planner complete.")


if __name__ == "__main__":
    main()
