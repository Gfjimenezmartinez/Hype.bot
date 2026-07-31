"""
Regression tests for the 2026-07-30 wiring of 57_regime_method_selector.py's
per-ticker KMeans-vs-HMM cache into detect_regime(). Confirms:
  - a ticker the cache says significantly favors KMeans actually dispatches
    to _fit_manual (KMeans), not fit_hmm
  - a ticker cached as HMM (or not cached at all) still dispatches to
    fit_hmm -- today's unconditional default, unchanged
  - omitting ticker entirely (every pre-existing caller) is byte-for-byte
    the same as before this feature existed

All synthetic data, no network calls -- offline and fast.
"""
import importlib
import json

import numpy as np
import pandas as pd
import pytest

regime = importlib.import_module("15_regime_detection")


def _synthetic_df(n=150, seed=0):
    rng = np.random.default_rng(seed)
    returns = rng.normal(0, 0.02, n)
    close = 100 * np.exp(np.cumsum(returns))
    return pd.DataFrame({"close": close, "log_return": returns})


@pytest.fixture
def spy_fits(monkeypatch):
    calls = []
    original_manual = regime._fit_manual
    original_hmm = regime._fit_hmmlearn

    def spy_manual(*a, **kw):
        calls.append("kmeans")
        return original_manual(*a, **kw)

    def spy_hmm(*a, **kw):
        calls.append("hmm")
        return original_hmm(*a, **kw)

    monkeypatch.setattr(regime, "_fit_manual", spy_manual)
    monkeypatch.setattr(regime, "_fit_hmmlearn", spy_hmm)
    return calls


@pytest.fixture
def fake_regime_cache(tmp_path, monkeypatch):
    _r57 = importlib.import_module("57_regime_method_selector")
    cache_path = tmp_path / "regime_method_selection.json"
    monkeypatch.setattr(_r57, "REGIME_METHOD_CACHE_PATH", str(cache_path))

    def _write(entries):
        now = pd.Timestamp.now().timestamp()
        cache = {t: {"ts": now, "value": v} for t, v in entries.items()}
        cache_path.write_text(json.dumps(cache))

    return _write


def test_detect_regime_dispatches_to_kmeans_when_cache_says_significant(spy_fits, fake_regime_cache):
    fake_regime_cache({"ARB": "KMeans"})
    df = _synthetic_df()
    regime.detect_regime(df, ticker="ARB")
    assert spy_fits == ["kmeans"]


def test_detect_regime_dispatches_to_hmm_when_cache_says_hmm(spy_fits, fake_regime_cache):
    fake_regime_cache({"BTC": "HMM"})
    df = _synthetic_df()
    regime.detect_regime(df, ticker="BTC")
    assert spy_fits == ["hmm"]


def test_detect_regime_defaults_to_hmm_for_uncached_ticker(spy_fits, fake_regime_cache):
    fake_regime_cache({"ARB": "KMeans"})   # cache exists, just not for this ticker
    df = _synthetic_df()
    regime.detect_regime(df, ticker="SOME_OTHER_TICKER")
    assert spy_fits == ["hmm"]


def test_detect_regime_without_ticker_is_unchanged_default(spy_fits, fake_regime_cache):
    fake_regime_cache({"ARB": "KMeans"})
    df = _synthetic_df()
    regime.detect_regime(df)   # no ticker at all -- every pre-existing caller
    assert spy_fits == ["hmm"]


def test_cached_regime_method_missing_cache_file_returns_hmm(tmp_path, monkeypatch):
    _r57 = importlib.import_module("57_regime_method_selector")
    monkeypatch.setattr(_r57, "REGIME_METHOD_CACHE_PATH", str(tmp_path / "nonexistent.json"))
    assert regime._cached_regime_method("ANYTHING") == "HMM"
