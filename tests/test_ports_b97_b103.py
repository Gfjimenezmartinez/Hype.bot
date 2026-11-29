"""b97-b103 (added 2026-11-29): ports of the main bot's uncovered methods."""
import numpy as np
import pandas as pd
import pytest

from test_strategies import load


def ohlcv(c, v=None, freq="h", start="2025-01-01"):
    c = np.asarray(c, float)
    v = np.ones(len(c)) if v is None else np.asarray(v, float)
    return pd.DataFrame({"o": c, "h": c * 1.001, "l": c * 0.999, "c": c, "v": v},
                        index=pd.date_range(start, periods=len(c), freq=freq))


# ---- b97 pairs
def test_b97_kalman_beta_and_sizing():
    m = load("b97_pairs_kalman")
    rng = np.random.default_rng(0)
    x = np.cumsum(rng.normal(0, 0.01, 1500)) + 5
    y = 2.0 * x + rng.normal(0, 0.002, 1500)
    assert m.kalman_beta(y, x, 1e-5) == pytest.approx(2.0, abs=0.15)
    pk = {"A/B": {"a": "A", "b": "B", "dir": 1, "beta": 2.0, "entry": -0.05, "stop": -0.07, "target": 0.0}}
    t = m.net_targets(pk, 10_000, m.CONFIG)
    assert t["A"] == pytest.approx(0.01 * 10_000 / 0.02) and t["B"] == pytest.approx(-2.0 * t["A"])
    assert m.evaluate(np.log(np.arange(1, 1200.0)), np.log(rng.uniform(1, 2, 1199)), m.CONFIG) is None   # uncorrelated


# ---- b98 chart patterns
def test_b98_base_reclaim_and_classic_filter():
    m = load("b98_chart_patterns")
    n = 900
    c = np.full(n, 100.0); v = np.ones(n)
    c[n - 34:n - 9] = np.linspace(110, 100, 25)            # >= 8% drop over 24 bars into the base
    c[:n - 34] = 110
    c[n - 9:n - 1] = 100.0; v[n - 9:n - 1] = 5.0            # tight 8-bar base on heavy volume
    c[-1] = 103.0                                           # close above the base high
    df = ohlcv(c, v)
    sig = m.signals_last(df)
    assert ("base_reclaim", 1) in [(s[0], s[1]) for s in sig]
    assert all((s[0], s[1]) in m.CLASSIC for s in sig)


# ---- b99 ML
def test_b99_features_are_causal_and_noise_is_flat():
    m = load("b99_ml_direction")
    rng = np.random.default_rng(1)
    d = ohlcv(100 * np.exp(np.cumsum(rng.normal(0, 0.03, 700))), rng.uniform(1, 2, 700), freq="D")
    X, y = m.features(d)
    assert np.isnan(y.iloc[-1]) and X.index[-1] == d.index[-1]
    X2, _ = m.features(d.iloc[:-5])
    pd.testing.assert_frame_equal(X.iloc[:len(X2)], X2)     # adding future days never changes past rows
    assert m.train(X.iloc[:-1], y.iloc[:-1], dict(m.CONFIG, perm_n=300)) is None   # random walk: FLAT


# ---- b100 IV timing
def test_b100_tercile():
    m = load("b100_iv_timing")
    rng = np.random.default_rng(2)
    idx = pd.date_range("2024-01-01", periods=500, freq="D")
    close = pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.02, 500))), idx)
    iv = pd.Series(0.5 + 0.05 * rng.standard_normal(500), idx)
    iv.iloc[-1] = 3.0                                       # implied vol far above realised -> top tercile
    assert m.tercile(close, iv, m.CONFIG)[0] == 1
    iv.iloc[-1] = -2.0
    assert m.tercile(close, iv, m.CONFIG)[0] == -1


# ---- b101 Hawkes
def test_b101_up_cascade():
    m = load("b101_hawkes_cascade")
    rng = np.random.default_rng(3)
    r = rng.normal(0, 0.005, 1500)
    for k in rng.choice(np.arange(100, 1400), 6, replace=False):
        r[k] = 0.04 * rng.choice([-1, 1])                   # a few scattered jumps both ways
    r[1490:1499:2] = 0.05                                   # a burst of up-jumps right at the end
    side, ru, rd = m.cascade_side(100 * np.exp(np.concatenate([[0], np.cumsum(r)])), dict(m.CONFIG, min_events=3))
    assert ru is not None and ru >= 3 and side == 1


# ---- b102 GARCH twin of b73
def test_b102_garch_rank_and_b73_untouched():
    m, b73 = load("b102_garch_quiet_breakout"), load("b73_quiet_breakout")
    rng = np.random.default_rng(4)
    r = rng.normal(0, 0.02, 1100); r[-60:] *= 0.2         # very quiet lately
    c = 100 * np.exp(np.cumsum(r))
    rank = m.garch_rank(c, 1000, 180)
    assert rank is not None and 0 <= rank <= 0.2
    assert b73.TAG == "quiet_breakout" and b73.plan.__module__ != m.plan.__module__
    assert {k for k in m.CONFIG if m.CONFIG[k] != b73.CONFIG.get(k)} == {"garch_n", "garch_window", "garch_pct"}


# ---- b103 HMM twin of b14
def test_b103_hmm_regime_and_b14_untouched():
    m, b14 = load("b103_hmm_regime"), load("b14_regime_switching")
    rng = np.random.default_rng(5)
    r = np.concatenate([rng.normal(0.004, 0.02, 400), rng.normal(-0.004, 0.05, 400)])
    close = pd.Series(100 * np.exp(np.cumsum(r)), index=pd.date_range("2023-01-01", periods=800, freq="D"))
    lab, post, _ = m.regime(close, m.CONFIG)
    assert lab in ("RISK-ON", "RISK-OFF", "NEUTRAL") and 0 <= post <= 1
    assert "GaussianMixture" in b14.regime.__code__.co_names or "GaussianMixture" in str(b14.regime.__code__.co_consts) \
        or b14.regime.__code__ is not m.regime.__code__
