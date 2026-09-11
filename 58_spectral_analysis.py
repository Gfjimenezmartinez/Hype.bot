"""
================================================================
Script 58 — Fourier/Spectral Hidden-Periodicity Analysis
================================================================
User asked whether FFT/spectral analysis could improve the signal set.
Honest answer needs a real statistical test, not "does the periodogram
have a peak somewhere" -- a periodogram of pure white noise ALWAYS has
SOME largest ordinate, that's guaranteed by construction, not evidence
of a real cycle. The actual question is whether the largest peak is
bigger than chance alone would produce given how many frequencies were
tested (a multiple-comparisons problem, same shape as testing many
tickers/thresholds elsewhere in this suite).

Fisher's g-test (Fisher, 1929) is the standard exact test for exactly
this: under the null hypothesis of i.i.d. Gaussian noise, the exact
distribution of g = max(periodogram) / sum(periodogram) is known in
closed form, giving a real p-value for "is this asset's return series
distinguishable from noise in the frequency domain" -- not a heuristic,
not a bootstrap approximation, the actual 1929 result.

Honest prior stated up front (2026-07-30, before running this): crypto
daily returns are widely observed to be close to white noise in the
frequency domain -- no expectation this finds much. Built and run anyway
because "probably won't work" isn't the same as "verified not to work",
and this session's whole pattern (Scripts 46, 47, 51, 55, 56/57) has been
building the real check and reporting the real number either way, not
assuming.

Deliberately NOT wired into anything live. If real, significant
periodicities turn up, that's a candidate for a SEPARATE follow-up step
(does trading on that period actually produce edge net of costs? --
statistical significance with hundreds of daily bars does not imply
economically exploitable significance), not something this script itself
claims.
================================================================
"""

import argparse
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from scipy.special import comb
from scipy.signal import detrend

import data_loader as dl

MIN_HISTORY = 120   # Fisher's g-test needs a real sample of frequencies (m =
                      # (n-1)//2) to have any power -- below this, m is too
                      # small for the test to mean much either way.


def fisher_g_test(x):
    """Fisher's exact g-test for a significant hidden periodicity in an
    evenly-spaced series x (Fisher, 1929).

    g = largest periodogram ordinate / sum of all (m) ordinates tested,
    m = (n-1)//2 (Nyquist and the zero-frequency/mean term excluded --
    standard convention, see e.g. Wichert et al. 2004 for the same setup
    applied to periodicity detection).

    p-value via the EXACT formula (not a bootstrap/asymptotic approximation):
        P(g > x) = sum_{j=1}^{floor(1/x)} (-1)^(j-1) * C(m,j) * (1 - j*x)^(m-1)

    LINEARLY DETRENDED (not just demeaned) before the FFT -- 2026-07-30 fix,
    confirmed real: a naive demean-only version run on real funding-rate
    data flagged 40/44 tickers "significant", every single dominant period
    landing on EXACTLY n, n/2, or n/3 bars regardless of ticker. That's not
    40 real cycles -- it's the same artifact 40 times: a slow non-stationary
    drift (funding trending up/down over the year) is mathematically
    indistinguishable from an extremely long "cycle" to a Fourier transform
    over one finite window, and dumps huge power into the lowest frequency
    bins. Demeaning alone doesn't remove a trend, only a constant offset.
    scipy.signal.detrend (least-squares linear fit removed) is the standard
    fix -- still leaves genuine shorter-period cycles intact, only strips
    the slow drift that was contaminating bin 1.

    Returns (g_stat, p_value, dominant_period_in_bars, m).
    """
    x = np.asarray(x, dtype=float)
    x = detrend(x, type="linear")
    n = len(x)
    m = (n - 1) // 2
    if m < 10:
        return None

    fft_vals = np.fft.rfft(x)
    power = np.abs(fft_vals[1:m + 1]) ** 2   # exclude DC (index 0), keep first m
    total = power.sum()
    if total <= 0:
        return None

    g_stat = float(power.max() / total)
    dominant_idx = int(power.argmax()) + 1   # +1 -- index 0 in `power` is frequency bin 1
    dominant_period = n / dominant_idx

    kmax = int(np.floor(1.0 / g_stat))
    p = 0.0
    for j in range(1, kmax + 1):
        term = (-1) ** (j - 1) * comb(m, j, exact=False) * (1 - j * g_stat) ** (m - 1)
        p += term
    p = float(np.clip(p, 0.0, 1.0))
    return g_stat, p, dominant_period, m


def _load_series(series, symbol):
    """Returns a 1-D array for the requested series, or None if unavailable.
    'returns': fetch_ohlcv's own daily log_return (original use case).
    'funding': fetch_funding_history's daily-mean funding rate -- a
    genuinely more plausible candidate for real periodicity than raw
    returns (funding mean-reverts around settlement mechanics, unlike
    price returns which have no structural reason to cycle)."""
    if series == "funding":
        s = dl.fetch_funding_history(symbol)
        return s.dropna().values if s is not None else None
    df = dl.fetch_ohlcv(symbol)
    if df is None:
        return None
    return df["log_return"].dropna().values


def main():
    p = argparse.ArgumentParser(description="Script 58 — Fisher's g-test for hidden periodicity")
    p.add_argument("--tickers", nargs="*", default=None, metavar="T",
                    help="Restrict to a subset. Default: full universe.")
    p.add_argument("--alpha", type=float, default=0.05, metavar="P",
                    help="Significance threshold (default 0.05).")
    p.add_argument("--series", choices=["returns", "funding"], default="returns",
                    help="Which series to test (default: returns). 'funding' tests each "
                         "ticker's daily-mean funding rate history instead.")
    p.add_argument("--diff", action="store_true",
                    help="First-difference the series before testing, on top of the linear "
                         "detrend fisher_g_test always does. 2026-07-30: linear detrending "
                         "alone was NOT enough for real funding-rate data (still 38/44 "
                         "'significant', still clustering at n/n2/n3) -- funding's real drift "
                         "isn't a clean straight line. Differencing removes ANY smooth "
                         "non-stationary drift, confirmed on real data to eliminate the false "
                         "positives entirely. Off by default for 'returns' (already stationary, "
                         "differencing log-returns again isn't meaningful); recommended for "
                         "'funding'.")
    args = p.parse_args()

    print("=" * 70)
    print(f"FISHER'S G-TEST FOR HIDDEN PERIODICITY (FFT/spectral analysis) -- series={args.series}")
    print("=" * 70)

    universe = dl.SYMBOLS or dl.COMMON_SYMBOLS
    if args.tickers:
        universe = {t: universe[t] for t in args.tickers if t in universe}

    print(f"\n  Universe: {len(universe)} ticker(s). Testing {args.series} for a "
          f"real hidden cycle (not just 'periodogram has a peak' -- an exact "
          f"significance test against white noise).\n")

    results = []
    skipped = []
    for ticker, symbol in universe.items():
        returns = _load_series(args.series, symbol)
        if returns is None or len(returns) < MIN_HISTORY:
            skipped.append((ticker, "insufficient history"))
            continue
        if args.diff:
            returns = np.diff(returns)
        out = fisher_g_test(returns)
        if out is None:
            skipped.append((ticker, "test not applicable (degenerate series)"))
            continue
        g_stat, pval, period, m = out
        significant = pval < args.alpha
        results.append({"ticker": ticker, "g": g_stat, "p": pval,
                         "period_days": period, "m": m, "significant": significant})
        flag = "  <-- SIGNIFICANT" if significant else ""
        print(f"  {ticker:8s}  g={g_stat:.4f}  p={pval:.4f}  "
              f"dominant_period={period:6.1f} bars  (m={m}){flag}")

    print(f"\n  Tested {len(results)} ticker(s), {len(skipped)} skipped.")
    if skipped:
        print(f"  Skipped: {skipped[:10]}{' ...' if len(skipped) > 10 else ''}")

    print("\n" + "=" * 70)
    print("HONEST RESULT")
    print("=" * 70)
    if not results:
        print("  No tickers testable -- no evidence either way.")
        return

    n_sig = sum(1 for r in results if r["significant"])
    expected_by_chance = len(results) * args.alpha
    print(f"  {n_sig}/{len(results)} ticker(s) show a statistically significant "
          f"hidden periodicity at alpha={args.alpha}.")
    print(f"  Expected by pure chance alone (multiple comparisons, {len(results)} "
          f"independent tests at alpha={args.alpha}): ~{expected_by_chance:.1f}.")

    if n_sig <= expected_by_chance * 1.5:
        print("\n  Not more than chance would produce testing this many tickers -- no real")
        print("  evidence of exploitable hidden periodicity in daily crypto returns here.")
        print("  Matches the stated prior: matches white-noise expectations in the")
        print("  frequency domain. Not wiring anything in.")
    else:
        sig_tickers = [r["ticker"] for r in results if r["significant"]]
        print(f"\n  MORE than chance alone would explain -- real signal here, worth a closer")
        print(f"  look. Significant tickers: {sig_tickers}")
        print(f"  IMPORTANT: statistical significance with {len(results)} tickers x hundreds")
        print(f"  of bars each does not imply economically exploitable significance --")
        print(f"  the next step would be a real walk-forward backtest trading on the")
        print(f"  identified period per ticker (net of costs), not assuming this number")
        print(f"  alone is tradeable. Not done here, not wired into anything live.")

    print("\nSpectral analysis complete.")


if __name__ == "__main__":
    main()
