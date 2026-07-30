"""
================================================================
Script 28 — Statistical Arbitrage: Cointegration & Pairs Trading
================================================================
Scripts 15/18 already build correlation and regime infrastructure across
the whole universe, but nothing tests for COINTEGRATION — a much
stronger, more tradeable relationship than correlation. Two assets can
be cointegrated (their price spread is stationary / mean-reverting)
even with modest correlation, and that spread is exactly what a
market-neutral pairs trade exploits.

Pipeline:
  1. Engle-Granger two-step test on every pair's log-price series.
  2. For the most cointegrated pairs, estimate the hedge ratio via OLS
     and build the (stationary, if cointegrated) spread.
  3. Z-score the spread on a rolling window; trade mean-reversion of the
     z-score (entry at |z|>2, exit at |z|<0.5) with a transaction cost.
================================================================
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from itertools import combinations
from statsmodels.tsa.stattools import coint
from scipy.signal import periodogram
import warnings
warnings.filterwarnings("ignore")

from data_loader import load_all_assets, LOOKBACK_DAYS, CACHE_DIR, get_or_refresh_cache

PLOT_STYLE  = "seaborn-v0_8-darkgrid"
ANN         = 365   # crypto trades 24/7
ZWINDOW     = 40   # fallback only -- used when a pair's spread doesn't clear
                    # MIN_CYCLE_PERIOD*4 rows or has no periodogram peak in-band
ENTRY_Z     = 2.0
EXIT_Z      = 0.5
COST_RATE   = 0.001
PVAL_CUTOFF = 0.05
TOP_N_TRADE = 4
MIN_CYCLE_PERIOD = 5     # bars -- shorter "cycles" are mostly noise, not tradeable
MAX_CYCLE_PERIOD = 120   # bars -- longer ones are drift/non-stationarity, not a
                          # mean-reversion cycle a z-score window should track


# ============================================================
# Cointegration Screen
# ============================================================
def test_all_pairs(log_prices, names):
    results = []
    for i, j in combinations(range(len(names)), 2):
        a, b = log_prices[:, i], log_prices[:, j]
        try:
            score, pvalue, _ = coint(a, b)
        except Exception:
            continue
        results.append({"A": names[i], "B": names[j], "score": float(score), "pvalue": float(pvalue)})
    return sorted(results, key=lambda r: r["pvalue"])


# ============================================================
# Spread + Signal Construction
# ============================================================
def compute_spread(price_a, price_b, method="tls"):
    """
    OLS regresses A on B, i.e. assumes all the noise is in price_a and
    price_b is known exactly — there's no reason to trust one leg's price
    over the other's, so that asymmetry biases the hedge ratio toward
    zero (attenuation bias) whenever both legs carry noise, which they
    always do. Total least squares (orthogonal regression) fits the line
    minimizing PERPENDICULAR distance to both series instead of vertical
    distance to price_a alone.

    TLS via SVD: center both series and stack them as columns of M =
    [price_b_c, price_a_c]. The right singular vector for the SMALLEST
    singular value, [n1, n2], is the direction in which the (centered)
    data has least variance — i.e. the normal to the best-fit line — so
    points on the line satisfy n1*price_b_c + n2*price_a_c = 0, giving
    beta = -n1/n2.
    """
    a_mean, b_mean = np.mean(price_a), np.mean(price_b)
    if method == "tls":
        M = np.column_stack([price_b - b_mean, price_a - a_mean])
        _, _, Vt = np.linalg.svd(M, full_matrices=False)
        n1, n2 = Vt[-1]
        beta = -n1 / n2 if abs(n2) > 1e-12 else np.inf
        alpha = a_mean - beta * b_mean
    else:  # "ols" — kept for comparison
        X = np.column_stack([np.ones(len(price_b)), price_b])
        beta_hat, *_ = np.linalg.lstsq(X, price_a, rcond=None)
        alpha, beta = beta_hat
    spread = price_a - (alpha + beta * price_b)
    return spread, float(alpha), float(beta)


def estimate_mean_reversion_cycle(spread, min_period=MIN_CYCLE_PERIOD,
                                   max_period=MAX_CYCLE_PERIOD):
    """
    Estimates the spread's dominant mean-reversion cycle via a
    periodogram (Fourier power spectrum) instead of assuming every pair
    reverts on the same fixed ZWINDOW -- the "steady-state response to a
    periodic input" idea applied to picking a lookback that matches this
    specific spread's own oscillation period. Restricted to
    [min_period, max_period] bars: periods below min_period are mostly
    noise, and periods above max_period reflect slow drift/
    non-stationarity in the spread rather than a tradeable cycle.

    Returns the dominant period in bars (float), or None if the spread
    is too short or has no clear peak inside that band (caller should
    fall back to ZWINDOW).
    """
    s = np.asarray(spread, dtype=float)
    s = s - np.mean(s)
    n = len(s)
    if n < min_period * 4:
        return None
    freqs, power = periodogram(s)
    with np.errstate(divide="ignore"):
        periods = np.where(freqs > 0, 1.0 / freqs, np.inf)
    band = (periods >= min_period) & (periods <= max_period)
    if not band.any():
        return None
    dominant_idx = np.argmax(power[band])
    return float(periods[band][dominant_idx])


def resolve_window(spread):
    """Shared window-resolution rule used by both main()'s backtest and
    screen_live_pairs()'s live screen, so the two can't silently diverge on
    which window a given spread trades with."""
    cycle_period = estimate_mean_reversion_cycle(spread)
    if not cycle_period:
        return ZWINDOW, cycle_period
    return int(np.clip(round(cycle_period), MIN_CYCLE_PERIOD, MAX_CYCLE_PERIOD)), cycle_period


def spread_trend_series(spread, fast=10, slow=30):
    """Is the spread itself drifting (cointegration under stress) rather
    than genuinely mean-reverting? Same MA-crossover shape as
    14_quantile_trading.py's detect_trend(), applied to the spread series
    instead of price. A z-score entry bets on reversion; if the spread is
    actually trending further away rather than plateauing, that bet fights
    the same kind of prevailing move that burned the momentum exhaustion/
    explosion signals (2026-07-28 fix, same missing-veto bug class) --
    z-score alone can't tell "extended, about to revert" from "breaking
    out into a genuine regime shift."

    Precomputed once as a full series (not per-bar) so zscore_signals()'s
    backtest loop and screen_live_pairs()'s live screen share the exact
    same rule and neither recomputes rolling means per bar."""
    s = pd.Series(spread, dtype=float)
    ma_fast = s.rolling(fast).mean()
    ma_slow = s.rolling(slow).mean()
    bullish = (s > ma_fast) & (ma_fast > ma_slow)
    bearish = (s < ma_fast) & (ma_fast < ma_slow)
    trend = pd.Series("NEUTRAL", index=s.index)
    trend[bullish] = "BULLISH"
    trend[bearish] = "BEARISH"
    return trend


def zscore_signals(spread, window=ZWINDOW, entry=ENTRY_Z, exit_z=EXIT_Z):
    s = pd.Series(spread)
    roll_mean = s.rolling(window).mean()
    roll_std = s.rolling(window).std().replace(0, np.nan)
    z = (s - roll_mean) / roll_std
    trend = spread_trend_series(spread)

    position = np.zeros(len(z))
    pos = 0
    for t in range(len(z)):
        zt = z.iloc[t]
        if np.isnan(zt):
            position[t] = pos
            continue
        if pos == 0:
            tt = trend.iloc[t]
            if zt > entry and tt != "BULLISH":
                pos = -1   # spread too rich -> short A, long B
            elif zt < -entry and tt != "BEARISH":
                pos = 1    # spread too cheap -> long A, short B
        elif abs(zt) < exit_z:
            pos = 0
        position[t] = pos
    return z.values, position


def screen_live_pairs(assets_data, pval_cutoff=PVAL_CUTOFF, top_n=TOP_N_TRADE,
                       entry=ENTRY_Z, exit_z=EXIT_Z):
    """
    Live/daily analog of main()'s backtest screen: cointegration-tests
    the current universe and, for the top `top_n` cointegrated pairs,
    reports TODAY's z-score and an entry signal (LONG_SPREAD/
    SHORT_SPREAD/FLAT) using each pair's FFT-estimated window (see
    estimate_mean_reversion_cycle). Same position-sign convention as
    zscore_signals: LONG_SPREAD (spread below its mean, expect it to
    rise) mirrors pos=+1, SHORT_SPREAD mirrors pos=-1.

    Deliberately stateless -- does not track open/closed position state
    across calls. That lifecycle (entry/exit/timeout) is Script 29's
    job (mirrors how Script 17's signals are stateless per call and
    Script 29 owns trade_outcomes_log.csv's OPEN/CLOSED bookkeeping).
    Paper-tracking only: nothing here places or sizes a real order --
    not wired into Script 30.
    """
    names = list(assets_data.keys())
    if len(names) < 3:
        return []
    min_len = min(len(df) for df in assets_data.values())
    log_prices = np.column_stack([
        np.log(assets_data[n]["close"].values[-min_len:]) for n in names
    ])
    results = test_all_pairs(log_prices, names)
    tradeable = [r for r in results if r["pvalue"] < pval_cutoff][:top_n]

    signals = []
    for r in tradeable:
        i, j = names.index(r["A"]), names.index(r["B"])
        pa, pb = log_prices[:, i], log_prices[:, j]
        spread, alpha, beta = compute_spread(pa, pb, method="tls")
        window, cycle_period = resolve_window(spread)
        z, _ = zscore_signals(spread, window=window, entry=entry, exit_z=exit_z)
        z_today = float(z[-1]) if np.isfinite(z[-1]) else float("nan")
        spread_trend = spread_trend_series(spread).iloc[-1]
        if not np.isfinite(z_today):
            signal = "FLAT"
        elif z_today < -entry and spread_trend != "BEARISH":
            signal = "LONG_SPREAD"
        elif z_today > entry and spread_trend != "BULLISH":
            signal = "SHORT_SPREAD"
        else:
            signal = "FLAT"
        signals.append({
            "pair": f"{r['A']}/{r['B']}", "ticker_a": r["A"], "ticker_b": r["B"],
            "pvalue": r["pvalue"], "alpha": alpha, "beta": beta, "window": window,
            "z_today": z_today, "spread_trend": spread_trend, "signal": signal,
        })
    return signals


# ============================================================
# Cached wrapper -- screen_live_pairs() runs an O(n^2) cointegration test
# across the whole universe (~1,600+ pairs at this suite's current size).
# Which pairs are cointegrated is a slow-moving property (hedge ratios and
# cointegration relationships don't meaningfully change run-to-run), so this
# mirrors Scripts 21/25/26's TTL-cache pattern instead of recomputing the
# full screen every call.
# ============================================================
PAIRS_SCREEN_CACHE_PATH = os.path.join(CACHE_DIR, "pairs_screen_cache.json")
PAIRS_SCREEN_CACHE_TTL_HOURS = 6.0


def get_cached_live_pairs_signals(assets_data, ttl_hours: float = PAIRS_SCREEN_CACHE_TTL_HOURS):
    """Cached wrapper around screen_live_pairs() -- re-screens the universe
    at most once per ttl_hours, not on every call."""
    return get_or_refresh_cache(PAIRS_SCREEN_CACHE_PATH, ttl_hours,
                                 lambda: screen_live_pairs(assets_data))


def backtest_pair(spread, position, cost_rate=COST_RATE):
    d_spread = np.diff(spread, prepend=spread[0])
    gross_pnl = position * d_spread
    trades = np.abs(np.diff(position, prepend=0.0))
    spread_scale = max(np.std(spread), 1e-8)
    costs = trades * cost_rate * spread_scale
    net_pnl = gross_pnl - costs
    equity = np.cumsum(net_pnl)

    n_trades = int(np.sum(trades > 0) / 2)  # entries+exits -> round trips
    sharpe = float(np.mean(net_pnl) / max(np.std(net_pnl), 1e-10) * np.sqrt(ANN))
    return {"equity": equity, "net_pnl": net_pnl, "n_trades": n_trades,
            "sharpe": sharpe, "total_pnl": float(equity[-1])}


# ============================================================
# Plotting
# ============================================================
def plot_pairs_screen(results, names):
    plt.style.use(PLOT_STYLE)
    fig, ax = plt.subplots(figsize=(10, max(4, len(results[:20]) * 0.3)))
    top = results[:20]
    labels = [f"{r['A']}/{r['B']}" for r in top]
    pvals = [r["pvalue"] for r in top]
    colors = ["forestgreen" if p < PVAL_CUTOFF else "steelblue" for p in pvals]
    ax.barh(labels[::-1], pvals[::-1], color=colors[::-1], alpha=0.85)
    ax.axvline(PVAL_CUTOFF, color="red", ls="--", lw=1, label=f"p={PVAL_CUTOFF}")
    ax.set_xlabel("Engle-Granger p-value (lower = stronger cointegration)")
    ax.set_title(f"Cointegration Screen — {len(results)} pairs tested, top 20 shown", fontsize=11)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, axis="x")
    plt.tight_layout()
    plt.show()


def plot_pair_trade(pair_name, dates, spread, z, position, bt, window=None, cycle_period=None):
    plt.style.use(PLOT_STYLE)
    fig = plt.figure(figsize=(15, 11))
    gs = GridSpec(4, 1, figure=fig, hspace=0.5)

    ax0 = fig.add_subplot(gs[0])
    ax0.plot(dates, spread, color="steelblue", lw=1)
    ax0.set_title(f"{pair_name} — Spread (log-price, TLS hedge ratio)", fontsize=10)
    ax0.grid(alpha=0.3)

    ax1 = fig.add_subplot(gs[1])
    ax1.plot(dates, z, color="darkorange", lw=1)
    ax1.axhline(ENTRY_Z, color="red", ls="--", lw=0.8)
    ax1.axhline(-ENTRY_Z, color="red", ls="--", lw=0.8)
    ax1.axhline(0, color="gray", lw=0.5)
    ax1.fill_between(dates, z, 0, where=(position != 0), alpha=0.15, color="green")
    win_label = f"window={window}d" if window else f"window={ZWINDOW}d (fixed)"
    ax1.set_title(f"Z-Score (entry=±{ENTRY_Z}, exit=±{EXIT_Z}, {win_label}) — shaded = in position",
                  fontsize=10)
    ax1.grid(alpha=0.3)

    ax2 = fig.add_subplot(gs[2])
    ax2.plot(dates, bt["equity"], color="forestgreen", lw=1.3)
    ax2.set_title(f"Cumulative P&L (spread units)  |  Sharpe={bt['sharpe']:.2f}  "
                  f"trades={bt['n_trades']}  net={bt['total_pnl']:+.3f}", fontsize=10)
    ax2.grid(alpha=0.3)

    ax3 = fig.add_subplot(gs[3])
    freqs, power = periodogram(np.asarray(spread) - np.mean(spread))
    with np.errstate(divide="ignore"):
        periods = np.where(freqs > 0, 1.0 / freqs, np.inf)
    valid = np.isfinite(periods) & (periods <= len(spread) / 2) & (periods >= 2)
    ax3.plot(periods[valid], power[valid], color="purple", lw=1)
    ax3.set_xscale("log")
    if cycle_period:
        ax3.axvline(cycle_period, color="red", ls="--", lw=1,
                    label=f"dominant cycle ~{cycle_period:.0f}d")
        ax3.legend(fontsize=8)
    ax3.set_xlabel("Period (bars, log scale)")
    ax3.set_title("Spread Periodogram (Fourier power spectrum)", fontsize=10)
    ax3.grid(alpha=0.3)

    fig.suptitle(f"Pairs Trade — {pair_name}", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.show()


# ============================================================
# Main
# ============================================================
def main():
    print("=" * 65)
    print("STATISTICAL ARBITRAGE — COINTEGRATION & PAIRS TRADING")
    print("Engle-Granger two-step test + z-score mean-reversion")
    print("=" * 65)

    assets_data = load_all_assets(period_days=LOOKBACK_DAYS)
    names = list(assets_data.keys())
    if len(names) < 3:
        print("\n  Need >= 3 assets for a meaningful pairs screen — skipping.")
        return

    min_len = min(len(df) for df in assets_data.values())
    log_prices = np.column_stack([
        np.log(assets_data[n]["close"].values[-min_len:]) for n in names
    ])
    dates = assets_data[names[0]].index[-min_len:]
    print(f"\n  Aligned prices: {min_len} days x {len(names)} assets  "
          f"({len(names)*(len(names)-1)//2} pairs to test)\n")

    results = test_all_pairs(log_prices, names)
    n_sig = sum(1 for r in results if r["pvalue"] < PVAL_CUTOFF)
    print(f"  {n_sig}/{len(results)} pairs cointegrated at p<{PVAL_CUTOFF}\n")
    print(f"  {'Pair':<20}{'p-value':>10}{'EG stat':>10}")
    for r in results[:10]:
        flag = "  <<" if r["pvalue"] < PVAL_CUTOFF else ""
        print(f"  {r['A']+'/'+r['B']:<20}{r['pvalue']:>10.4f}{r['score']:>10.3f}{flag}")

    plot_pairs_screen(results, names)

    tradeable = [r for r in results if r["pvalue"] < PVAL_CUTOFF][:TOP_N_TRADE]
    if not tradeable:
        print(f"\n  No pairs cointegrated at p<{PVAL_CUTOFF} — nothing to backtest.")
        print("\nPairs trading analysis complete.")
        return

    print(f"\n{'='*65}")
    print(f"BACKTESTING TOP {len(tradeable)} COINTEGRATED PAIRS")
    print(f"{'='*65}")
    summary = []
    for r in tradeable:
        i, j = names.index(r["A"]), names.index(r["B"])
        pa, pb = log_prices[:, i], log_prices[:, j]
        spread, alpha, beta = compute_spread(pa, pb, method="tls")
        _, _, beta_ols = compute_spread(pa, pb, method="ols")
        window, cycle_period = resolve_window(spread)
        z, position = zscore_signals(spread, window=window)
        bt = backtest_pair(spread, position)

        pair_name = f"{r['A']}/{r['B']}"
        window_note = f"{window}d (FFT)" if cycle_period else f"{window}d (fallback)"
        print(f"  {pair_name:<15} hedge_ratio(beta)={beta:+.3f} (OLS={beta_ols:+.3f})  "
              f"p={r['pvalue']:.4f}  window={window_note}  "
              f"trades={bt['n_trades']:>3}  sharpe={bt['sharpe']:>6.2f}  "
              f"net_pnl={bt['total_pnl']:+.4f}")

        summary.append({"Pair": pair_name, "PValue": f"{r['pvalue']:.4f}",
                         "Beta(TLS)": f"{beta:.3f}", "Beta(OLS)": f"{beta_ols:.3f}",
                         "Window": window_note, "Trades": bt["n_trades"],
                         "Sharpe": f"{bt['sharpe']:.2f}", "NetPnL": f"{bt['total_pnl']:+.4f}"})

        plot_pair_trade(pair_name, dates, spread, z, position, bt,
                         window=window, cycle_period=cycle_period)

    print("\n" + "=" * 65)
    print("PAIRS TRADING SUMMARY")
    print("=" * 65)
    print(pd.DataFrame(summary).to_string(index=False))

    print("\nPairs trading analysis complete.")


if __name__ == "__main__":
    main()
