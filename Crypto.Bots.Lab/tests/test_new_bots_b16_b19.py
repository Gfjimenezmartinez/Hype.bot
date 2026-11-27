"""b16-b19 (added 2026-11-26): pure signal functions."""
import numpy as np
import pytest

from core import drift
from test_strategies import load


def walk(drift_=0.0, n=365, vol=0.02, seed=0):
    rng = np.random.default_rng(seed)
    return 100 * np.exp(np.cumsum(drift_ + rng.standard_t(4, n) * vol / np.sqrt(2)))


def test_b16_score_and_basket():
    m = load("b16_xsec_reversal_1d")
    c = list(walk(n=60))
    assert m.score(c + [c[-1] * 1.2]) > 3 and m.score(c + [c[-1] * 0.8]) < -3
    scores = {f"C{i}": float(i) for i in range(30)}
    tg = m.targets(scores, 10_000, m.CONFIG)
    k = m.CONFIG["k"]
    assert {c for c in tg if tg[c] > 0} == {f"C{i}" for i in range(k)}          # long the losers
    assert {c for c in tg if tg[c] < 0} == {f"C{i}" for i in range(30 - k, 30)}
    assert sum(abs(v) for v in tg.values()) == pytest.approx(10_000 * m.CONFIG["gross"])


def test_b17_noise_rarely_trades_and_drift_is_faded():
    m = load("b17_drift_reversal")
    noise = [m.signal(walk(seed=s), m.CONFIG)[0] for s in range(10)]
    assert sum(1 for x in noise if x) <= 3
    up = [m.signal(walk(0.006, seed=s), m.CONFIG) for s in range(10)]
    sides = [s for s, _ in up if s]
    assert sides and all(s == -1 for s in sides)                                  # fade the up-drift
    assert m.signal(walk(n=100), m.CONFIG) == (0, None)


def test_drift_forecast_shrinks_noise_to_zero():
    fcs = [drift.forecast(walk(seed=s), 5)["fc"] for s in range(10)]
    assert np.median(np.abs(fcs)) < 0.002


def test_b18_crowding_z_and_side():
    m = load("b18_funding_crowding_fade")
    rng = np.random.default_rng(0)
    hist = list(1e-5 + rng.normal(0, 2e-6, 480))
    z, c = m.crowding_z(hist + [5e-5] * 8)
    assert z > 3 and c > 0 and m.side_for(z, c, 3.0) == -1
    z, c = m.crowding_z(hist + [-3e-5] * 8)
    assert z < -3 and m.side_for(z, c, 3.0) == 1
    z, c = m.crowding_z(hist + [1e-5] * 8)
    assert m.side_for(z, c, 3.0) == 0
    assert m.crowding_z([1e-5] * 50) is None


def test_b19_spike_needs_prior_drop():
    m = load("b19_spike_continuation")
    rng = np.random.default_rng(0)
    base = list(100 * np.exp(np.cumsum(rng.normal(0, 0.005, 760))))
    dropped = base[:-25] + list(np.linspace(base[-26], base[-26] * 0.94, 25))
    ev = m.event(dropped + [dropped[-1] * 1.05], m.CONFIG)
    assert ev is not None and ev[2] < -0.03
    assert m.event(base + [base[-1] * 1.05], m.CONFIG) is None or \
        np.log(base[-1] / base[-25]) < -0.03                                     # no drop -> no event
    assert m.event(dropped + [dropped[-1] * 1.001], m.CONFIG) is None              # drop but no spike
