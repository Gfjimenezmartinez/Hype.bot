"""
================================================================
Script 51 — Bidirectional Hawkes Cascade/Breakout Model
================================================================
Scripts 46 (critical-slowing-down) and 47 (LPPL bubble model) both
target "is this asset about to move violently" from two different
angles -- 46 came back NULL (indistinguishable from chance) on this
universe, and 47 was run live this session and produced ZERO confident
fits across BTC/ETH/SOL/DOGE/XRP on the available ~208 days of hourly
history. Both model different mechanisms (dynamical-systems critical
transition, herd-psychology finite-time-singularity bubble) than the
one described as the actual target here: a LIQUIDATION CASCADE --
price spiraling as each move forces more selling (or buying), each
event raising the probability of another one soon after. That's
SELF-EXCITATION, not herd psychology or a slowing-recovery precursor --
the textbook tool for it is a Hawkes process, and nothing like it
exists anywhere in this repo (grepped for hawkes/self-excit/point
process/intensity -- zero matches).

Deliberately bidirectional (2026-07-22 request): a blow-DOWN cascade
(forced liquidation spiral, e.g. a token collapsing over days) and a
blow-UP cascade (breakout momentum feeding on itself, e.g. a token
running hard on a catalyst) are fit as two SEPARATE univariate models,
not assumed symmetric.

Model: exponential-kernel Hawkes process per direction --
    lambda(t) = mu + alpha * sum_{t_i < t} exp(-beta*(t - t_i))
  mu:    baseline background jump rate
  alpha: excitation strength (how much one jump raises the near-term
         rate of another)
  beta:  decay rate of that excitation
  n = alpha/beta: the branching ratio -- the standard Hawkes stability
         diagnostic. n < 1 is a stationary (self-exciting but decaying)
         process; n >= 1 is literally explosive/non-stationary. Reported
         honestly per fit, same role as LPPL's R^2/is_bubble gate --
         a checkable number, not an assumed property.

Fit via the standard Ozaki (1979) O(n) recursive log-likelihood (no
per-event-pair loop, no numerical integration -- the exponential kernel
has a closed-form compensator).

Event definition reuses 3_montecarlo_options_pricing.py::estimate_params()'s
3-sigma-of-realized-vol jump threshold (that script's own Poisson jump-
diffusion calibration), split by sign into two independent event-time
series per ticker -- the starting point for "what counts as a jump" was
already in this repo, just never had a self-exciting intensity fit to it.

HONEST VALIDATION, same standard as Scripts 46/47: this does NOT assume
self-excitation predicts anything. validate_hawkes() walks forward
causally, computes each checkpoint's lambda(t)/mu ratio from only prior
events, and checks whether elevated-ratio checkpoints actually preceded
a large subsequent move (via find_extreme_events()-style forward-return
extrema, same non-overlapping-event pattern Script 46 already uses) more
often than a bootstrap baseline of random checkpoints would. A p-value
near what chance alone predicts means this isn't earning its keep here
either -- reported honestly, not assumed.

This script is a SIGNAL VALIDATOR ONLY -- like 46 and 47, it is not
wired into any live trading path. Whether to build a new bot around
this is a decision for after the real p-values are in, not before.
================================================================
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from scipy.optimize import minimize
import warnings
warnings.filterwarnings("ignore")

from data_loader import fetch_intraday, SYMBOLS, format_price

PLOT_STYLE = "seaborn-v0_8-darkgrid"
BAR_INTERVAL = "1h"
BAR_FETCH_LIMIT = 5000     # ~208 days of hourly bars -- practical ccxt fetch cap (same as 46/47)

JUMP_SIGMA = 3.0           # 3-sigma-of-realized-vol threshold, reused from
                           # 3_montecarlo_options_pricing.py::estimate_params()
VOL_WINDOW = 24 * 7        # rolling hourly-return std window (1 week) the jump threshold is measured against
MIN_VOL_PERIODS = 8        # was vol_window // 2 (84h/3.5 DAYS of warmup) -- fixed 2026-07-23:
                           # that excluded the first ~3.5 days of ANY series from jump detection
                           # entirely (NaN rolling std -> no events can be flagged there), which
                           # for a long-lived ticker is a small, tolerable loss but for a brand-
                           # new listing throws away exactly the window that matters most (the
                           # first-days blow-up/cascade dynamics this model exists to catch --
                           # confirmed empirically: CASHCAT/GRAM produced almost no fittable
                           # events at all under the old threshold). pandas' rolling(window,
                           # min_periods=N) already computes over whatever data IS available
                           # once N observations exist, growing toward the full window as more
                           # accumulates -- lowering min_periods alone fixes both cases: short
                           # series start getting real (noisier, but real) estimates almost
                           # immediately instead of waiting days, and long series still settle
                           # into the same full-window rolling behavior once enough history
                           # exists. The tradeoff is a noisier vol estimate (hence noisier jump
                           # threshold) in the first ~8 hours of any series -- a real cost, but
                           # far better than never checking those hours for jumps at all.

FIT_WINDOW_HOURS = 60 * 24        # trailing window each Hawkes fit uses (60 real days)
VALIDATION_HORIZON_HOURS = 5 * 24  # "did a big move follow" forward-return window
CHECKPOINT_STRIDE_HOURS = 3 * 24   # walk-forward validation checkpoint spacing
ELEVATED_RATIO_THRESHOLD = 3.0     # lambda(t)/mu this many times baseline counts as "elevated"
N_BOOTSTRAP = 2000
MIN_EVENTS_TO_FIT = 8              # too few jumps in the window -- not enough to fit 3 params on

NAMED_TICKERS = ["BTC", "ETH", "SOL", "DOGE", "XRP", "CASHCAT", "TRUMP"]


# ============================================================
# Event detection -- reuses 3_montecarlo_options_pricing.py's
# 3-sigma-of-realized-vol jump threshold, split by sign.
# ============================================================
def detect_jump_events(returns, sigma_mult=JUMP_SIGMA, vol_window=VOL_WINDOW,
                        min_periods=MIN_VOL_PERIODS):
    """Returns (up_idx, down_idx): integer positions of hourly returns
    exceeding +/- sigma_mult * trailing rolling std. Rolling (not a
    single full-sample std) so the threshold adapts to each ticker's
    OWN recent vol regime rather than a stale full-history number.
    min_periods is deliberately small (see MIN_VOL_PERIODS) -- large
    enough to exclude only the very first few hours of a series, not
    the first several days, since those early hours are exactly what
    matters most for a new listing."""
    r = pd.Series(returns)
    roll_std = r.rolling(vol_window, min_periods=min_periods).std()
    up_idx = np.where((r > sigma_mult * roll_std).values)[0]
    down_idx = np.where((r < -sigma_mult * roll_std).values)[0]
    return up_idx, down_idx


# ============================================================
# Hawkes process -- exponential kernel, Ozaki (1979) recursive
# likelihood.
# ============================================================
def _hawkes_neg_log_likelihood(params, event_times, T):
    mu, alpha, beta = params
    if mu <= 0 or alpha < 0 or beta <= 0:
        return 1e10
    n = len(event_times)
    if n == 0:
        return mu * T

    A = np.zeros(n)
    for i in range(1, n):
        A[i] = np.exp(-beta * (event_times[i] - event_times[i - 1])) * (A[i - 1] + 1.0)

    lam = mu + alpha * A
    if np.any(lam <= 0):
        return 1e10

    log_lik = np.sum(np.log(lam))
    compensator = mu * T + (alpha / beta) * np.sum(1.0 - np.exp(-beta * (T - event_times)))
    return -(log_lik - compensator)


def fit_hawkes(event_times, T, x0=None):
    """
    event_times: sorted array of event times (hours since window start),
    all < T. Returns {"mu", "alpha", "beta", "branching_ratio", "converged"}.
    """
    event_times = np.asarray(event_times, dtype=float)
    n = len(event_times)
    if n < MIN_EVENTS_TO_FIT:
        return None

    mean_gap = T / n
    if x0 is None:
        x0 = [n / T * 0.5, 0.3 / mean_gap, 1.0 / mean_gap]

    bounds = [(1e-6, 10.0 / mean_gap), (0.0, 50.0), (1e-6, 50.0 / mean_gap)]
    result = minimize(_hawkes_neg_log_likelihood, x0, args=(event_times, T),
                       method="L-BFGS-B", bounds=bounds)
    if not result.success:
        return None

    mu, alpha, beta = result.x
    return {"mu": float(mu), "alpha": float(alpha), "beta": float(beta),
            "branching_ratio": float(alpha / beta), "converged": True,
            "neg_log_lik": float(result.fun)}


def current_intensity(fit, event_times, t_now):
    """lambda(t_now) given a fitted (mu, alpha, beta) and event history up
    to (not including) t_now."""
    if fit is None:
        return None
    past = event_times[event_times < t_now]
    if len(past) == 0:
        return fit["mu"]
    excitation = np.sum(np.exp(-fit["beta"] * (t_now - past)))
    return fit["mu"] + fit["alpha"] * excitation


# ============================================================
# Ground truth for validation -- adapted from
# 46_critical_transition_indicators.py::find_extreme_events()
# (non-overlapping forward-return extrema), used here as a
# CONTINUOUS forward-return series per checkpoint rather than a
# fixed small set of global extrema, since validation needs a
# score at every walk-forward checkpoint, not just the 5 biggest
# moves in the whole series.
# ============================================================
def forward_return(close, idx, horizon):
    if idx + horizon >= len(close):
        return np.nan
    return close[idx + horizon] / close[idx] - 1.0


# ============================================================
# Walk-forward validation -- same bootstrap-p-value shape as
# validate_csd()/validate_lppl().
# ============================================================
def validate_hawkes(returns, close, direction, fit_window=FIT_WINDOW_HOURS,
                     horizon=VALIDATION_HORIZON_HOURS, stride=CHECKPOINT_STRIDE_HOURS,
                     elevated_threshold=ELEVATED_RATIO_THRESHOLD, n_bootstrap=N_BOOTSTRAP,
                     seed=0):
    """
    direction: "up" or "down". At each stride-spaced checkpoint, fits a
    Hawkes model on the trailing fit_window of jump events (causal --
    only data up to the checkpoint), computes lambda(t)/mu at the
    checkpoint, and flags it "elevated" if that ratio clears
    elevated_threshold. Scores elevated checkpoints by the forward
    horizon-bar return (signed to match direction: for "down", a more
    negative forward return is a "hit"; for "up", a more positive one
    is). Compares the observed mean forward move at elevated checkpoints
    against a bootstrap baseline of the SAME NUMBER of randomly chosen
    checkpoints, same as validate_lppl()'s random-Tc-guess baseline.
    """
    n = len(close)
    checkpoints = list(range(fit_window, n - horizon, stride))
    elevated_fwd_rets = []
    n_confident = 0

    for cp in checkpoints:
        window_returns = returns[cp - fit_window:cp]
        up_idx, down_idx = detect_jump_events(window_returns)
        idx = up_idx if direction == "up" else down_idx
        if len(idx) < MIN_EVENTS_TO_FIT:
            continue
        event_times = idx.astype(float)   # in hours, window-relative
        fit = fit_hawkes(event_times, float(fit_window))
        if fit is None or fit["branching_ratio"] >= 1.0:
            continue   # non-stationary/degenerate fit -- not a usable checkpoint

        n_confident += 1
        lam_now = current_intensity(fit, event_times, float(fit_window))
        ratio = lam_now / fit["mu"] if fit["mu"] > 0 else np.nan
        if not np.isfinite(ratio) or ratio < elevated_threshold:
            continue

        fwd = forward_return(close, cp, horizon)
        if np.isnan(fwd):
            continue
        elevated_fwd_rets.append(fwd if direction == "up" else -fwd)

    if not elevated_fwd_rets:
        return {"n_checkpoints": len(checkpoints), "n_confident": n_confident,
                "n_scored": 0, "mean_signed_fwd_return": np.nan, "p_value": np.nan}

    rng = np.random.default_rng(seed)
    all_fwd = np.array([forward_return(close, cp, horizon) for cp in checkpoints])
    all_fwd = all_fwd[np.isfinite(all_fwd)]
    all_fwd_signed = all_fwd if direction == "up" else -all_fwd
    observed_mean = float(np.mean(elevated_fwd_rets))
    k = len(elevated_fwd_rets)
    boot_means = np.array([
        np.mean(rng.choice(all_fwd_signed, size=k, replace=True))
        for _ in range(n_bootstrap)
    ])
    p_value = float(np.mean(boot_means >= observed_mean))

    return {"n_checkpoints": len(checkpoints), "n_confident": n_confident,
            "n_scored": k, "mean_signed_fwd_return": observed_mean,
            "p_value": p_value, "boot_means": boot_means}


# ============================================================
# Plotting
# ============================================================
def plot_dashboard(ticker, dates, close, live_fits, val_results):
    plt.style.use(PLOT_STYLE)
    fig = plt.figure(figsize=(16, 9))
    gs = GridSpec(2, 2, figure=fig, hspace=0.35, wspace=0.25)

    ax0 = fig.add_subplot(gs[0, :])
    ax0.plot(dates, close, color="royalblue", lw=1.2)
    ax0.set_title(f"{ticker} — close price")
    ax0.set_ylabel("Price")

    for col, direction in enumerate(["up", "down"]):
        ax = fig.add_subplot(gs[1, col])
        ax.axis("off")
        fit = live_fits.get(direction)
        val = val_results.get(direction)
        rows = []
        if fit is not None:
            rows.append(["mu", f"{fit['mu']:.5f}"])
            rows.append(["alpha", f"{fit['alpha']:.5f}"])
            rows.append(["beta", f"{fit['beta']:.5f}"])
            rows.append(["branching ratio (alpha/beta)", f"{fit['branching_ratio']:.3f}"])
        else:
            rows.append(["live fit", "not enough events"])
        if val["n_scored"] > 0:
            rows.append(["checkpoints / confident / scored",
                         f"{val['n_checkpoints']}/{val['n_confident']}/{val['n_scored']}"])
            rows.append(["mean signed fwd return @ elevated", f"{val['mean_signed_fwd_return']:+.4f}"])
            rows.append(["p-value vs random baseline", f"{val['p_value']:.3f}"])
        else:
            rows.append(["validation", "nothing scorable"])
        tbl = ax.table(cellText=rows, colLabels=[f"{direction.upper()}-direction Hawkes", ""],
                        loc="center", cellLoc="left")
        tbl.auto_set_font_size(False)
        tbl.set_fontsize(9)
        tbl.scale(1, 1.6)

    fig.suptitle(f"Bidirectional Hawkes Cascade Model — {ticker}", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.show()


# ============================================================
# Main
# ============================================================
def main():
    print("=" * 70)
    print("BIDIRECTIONAL HAWKES CASCADE/BREAKOUT MODEL")
    print(f"Bar interval: {BAR_INTERVAL}  |  fit window: {FIT_WINDOW_HOURS//24}d  "
          f"|  validation horizon: {VALIDATION_HORIZON_HOURS//24}d")
    print("=" * 70)

    summary = []
    tickers = [t for t in NAMED_TICKERS if t in SYMBOLS]
    missing = [t for t in NAMED_TICKERS if t not in SYMBOLS]
    if missing:
        print(f"\n  Not in current universe, skipped: {missing}")

    for ticker in tickers:
        symbol = SYMBOLS[ticker]
        df = fetch_intraday(symbol, interval=BAR_INTERVAL, limit=BAR_FETCH_LIMIT)
        min_needed = FIT_WINDOW_HOURS + VALIDATION_HORIZON_HOURS + CHECKPOINT_STRIDE_HOURS
        if df is None or len(df) < min_needed:
            print(f"\n  {ticker}: skipped -- insufficient hourly history "
                  f"(need >= {min_needed} bars, have {0 if df is None else len(df)})")
            continue

        close = df["close"].values
        returns = np.diff(np.log(close))
        dates = df.index[1:]
        close_r = close[1:]   # align with returns (1 shorter)
        n = len(returns)

        live_fits, val_results = {}, {}
        for direction in ["up", "down"]:
            up_idx, down_idx = detect_jump_events(returns[-FIT_WINDOW_HOURS:])
            idx = up_idx if direction == "up" else down_idx
            fit = fit_hawkes(idx.astype(float), float(FIT_WINDOW_HOURS)) if len(idx) >= MIN_EVENTS_TO_FIT else None
            live_fits[direction] = fit

            val = validate_hawkes(returns, close_r, direction)
            val_results[direction] = val

            if fit is not None:
                lam_now = current_intensity(fit, idx.astype(float), float(FIT_WINDOW_HOURS))
                ratio = lam_now / fit["mu"] if fit["mu"] > 0 else float("nan")
                # same rule validate_hawkes() uses: n >= 1 is a non-stationary
                # (explosive) fit, so lambda(t)/mu is not interpretable -- flag it
                # instead of printing it as a live ELEVATED reading
                unstable = fit["branching_ratio"] >= 1.0
                tag = ("  !! UNSTABLE FIT (branching >= 1, non-stationary) -- intensity not interpretable"
                       if unstable else
                       "  !! ELEVATED" if ratio >= ELEVATED_RATIO_THRESHOLD else "")
                print(f"\n  {ticker} [{direction}]: LIVE branching_ratio={fit['branching_ratio']:.3f}  "
                      f"lambda(t)/mu={ratio:.2f}x baseline{tag}")
            else:
                print(f"\n  {ticker} [{direction}]: not enough jump events to fit "
                      f"(need >= {MIN_EVENTS_TO_FIT})")

            if val["n_scored"] > 0:
                print(f"    Validation: {val['n_confident']}/{val['n_checkpoints']} confident fits, "
                      f"{val['n_scored']} scorable, mean_signed_fwd_return="
                      f"{val['mean_signed_fwd_return']:+.4f}, p={val['p_value']:.3f}")
            else:
                print(f"    Validation: {val['n_confident']}/{val['n_checkpoints']} confident fits, "
                      f"none scorable")

            summary.append({
                "Ticker": ticker, "Direction": direction,
                "BranchingRatio": f"{fit['branching_ratio']:.3f}" if fit else "n/a",
                "LiveRatio": ("unstable" if fit["branching_ratio"] >= 1.0 else f"{ratio:.2f}") if fit else "n/a",
                "N_Confident": val["n_confident"], "N_Scored": val["n_scored"],
                "P_value": f"{val['p_value']:.3f}" if val["p_value"] == val["p_value"] else "n/a",
            })

        plot_dashboard(ticker, dates, close_r, live_fits, val_results)

    if summary:
        print("\n" + "=" * 70)
        print("HAWKES CASCADE MODEL SUMMARY")
        print("=" * 70)
        print(pd.DataFrame(summary).to_string(index=False))
        n_sig = sum(1 for s in summary if s["P_value"] not in ("n/a",) and float(s["P_value"]) < 0.05)
        n_scored_total = sum(1 for s in summary if s["N_Scored"] > 0)
        print(f"\n  (Ticker, direction) pairs where elevated intensity significantly "
              f"predicted the subsequent move: {n_sig}/{n_scored_total} scorable pairs")
        print("  (If this is near what chance alone predicts at alpha=0.05, self-excitation")
        print("   isn't earning its keep here either -- reported honestly, not assumed.)")

    print("\nHawkes cascade model analysis complete.")


if __name__ == "__main__":
    main()
