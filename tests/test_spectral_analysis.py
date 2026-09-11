"""
Unit tests for 58_spectral_analysis.py's Fisher's g-test implementation.
Two properties any correct implementation must have:
  1. Correctly calibrated under the null (white noise): roughly alpha
     fraction of trials should be flagged significant at threshold alpha,
     not more (an inflated false-positive rate would mean the p-value
     formula itself is wrong, not just "this asset happens to have a
     cycle").
  2. Real statistical power: a strong, real injected periodicity should
     be detected with high significance and the correct period.
"""
import importlib

import numpy as np

spectral = importlib.import_module("58_spectral_analysis")


def test_fisher_g_test_null_calibration_on_white_noise():
    rng = np.random.default_rng(42)
    n_trials = 300
    alpha = 0.05
    false_positives = sum(
        1 for _ in range(n_trials)
        if spectral.fisher_g_test(rng.normal(0, 1, 250))[1] < alpha
    )
    rate = false_positives / n_trials
    # Should be close to alpha (0.05) -- allow a generous band since this
    # is itself a stochastic simulation, not an exact check.
    assert 0.01 <= rate <= 0.12, f"false-positive rate {rate:.3f} is not close to alpha={alpha}"


def test_fisher_g_test_detects_a_real_injected_cycle():
    rng = np.random.default_rng(7)
    n = 300
    t = np.arange(n)
    signal = 3.0 * np.sin(2 * np.pi * t / 20) + rng.normal(0, 1, n)
    g_stat, pval, period, m = spectral.fisher_g_test(signal)
    assert pval < 1e-6
    assert abs(period - 20) < 1.0


def test_fisher_g_test_returns_none_on_degenerate_input():
    assert spectral.fisher_g_test(np.zeros(50)) is None


def test_fisher_g_test_not_fooled_by_a_pure_trend():
    """2026-07-30 regression: a strong linear drift with no real cycle used
    to come back 'significant' with a suspicious dominant period landing
    exactly on n (the whole window) -- Fourier can't tell a slow trend from
    an extremely long cycle in one finite window. Confirmed on real funding-
    rate data (40/44 tickers falsely flagged, periods clustering at exactly
    n, n/2, n/3). Detrending (not just demeaning) must fix this."""
    rng = np.random.default_rng(3)
    n = 300
    t = np.arange(n)
    trending = 0.05 * t + rng.normal(0, 1, n)   # strong drift, zero real periodicity
    g_stat, pval, period, m = spectral.fisher_g_test(trending)
    assert pval > 0.05, (
        f"pure trend falsely flagged significant (p={pval:.4f}, period={period:.1f}/{n}) "
        f"-- detrending regressed")


def test_fisher_g_test_still_detects_a_real_cycle_riding_on_a_trend():
    """Detrending must not throw out a genuine shorter-period cycle just
    because it's superimposed on a slow drift -- only the drift itself
    should be removed."""
    rng = np.random.default_rng(11)
    n = 300
    t = np.arange(n)
    signal = 0.03 * t + 3.0 * np.sin(2 * np.pi * t / 20) + rng.normal(0, 1, n)
    g_stat, pval, period, m = spectral.fisher_g_test(signal)
    assert pval < 1e-6
    assert abs(period - 20) < 1.0
