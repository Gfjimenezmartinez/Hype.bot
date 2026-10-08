"""
GMM regime candidate + forced-fit hook + three-way selection (2026-10-08).
"""
import importlib

import numpy as np
import pandas as pd
import pytest

r15 = importlib.import_module("15_regime_detection")
r57 = importlib.import_module("57_regime_method_selector")


def _features(seed=0):
    rng = np.random.default_rng(seed)
    blocks = [rng.normal([0.0, v, 0.0], 0.001, size=(200, 3)) for v in (0.01, 0.03, 0.08)]
    return np.vstack(blocks)


def test_gmm_labels_are_ordered_by_volatility():
    states, info = r15._fit_gmm(_features(), 3)
    vols = [_features()[states == s, 1].mean() for s in range(3)]
    assert vols == sorted(vols) and info["method"] == "gmm"


def test_forced_fit_fn_overrides_the_cache(monkeypatch):
    df = pd.DataFrame({"log_return": np.random.default_rng(1).normal(0, 0.02, 400)})
    monkeypatch.setattr(r15, "_cached_regime_method", lambda t: "KMeans")
    called = []

    def forced(feat):
        called.append(True)
        return np.zeros(len(feat), dtype=int), {}
    monkeypatch.setattr(r15, "FORCED_FIT_FN", forced)
    monkeypatch.setattr(r15, "_fit_manual", lambda *a: pytest.fail("cache must not bypass the forced fitter"))
    r15.detect_regime(df, ticker="ARB")
    assert called


def _fake_run_one(returns_by_fn):
    def run_one(ticker, df, fn, return_equity=False):
        r = returns_by_fn[fn.__name__]
        equity = 100 * np.cumprod(1 + np.asarray(r))
        return {"sharpe": float(np.mean(r) / np.std(r) * np.sqrt(365))}, equity
    return run_one


@pytest.mark.parametrize("gmm_edge,km_edge,expected", [
    (0.004, 0.0, "GMM"),      # GMM clearly beats HMM
    (0.0, 0.004, "KMeans"),   # KMeans clearly beats HMM
    (0.0, 0.0, "HMM"),        # nothing beats HMM -> default
])
def test_three_way_selection(monkeypatch, gmm_edge, km_edge, expected):
    rng = np.random.default_rng(3)
    base = rng.normal(0.0005, 0.01, 400)
    noise = lambda: rng.normal(0, 0.0005, 400)
    rets = {"_force_hmm": base, "_force_kmeans": base + km_edge + noise(), "_force_gmm": base + gmm_edge + noise()}
    monkeypatch.setattr(r57._r56, "run_one", _fake_run_one(rets))
    monkeypatch.setitem(r57._r16.TRADE_PLANNER_CONFIG, "min_history", 10)
    method, sig = r57.best_regime_method_for_ticker("X", pd.DataFrame({"close": np.ones(400)}))
    assert method == expected
    assert set(sig["edges"]) == {"KMeans", "GMM"}
