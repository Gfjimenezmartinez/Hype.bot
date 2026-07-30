"""
Tests for the 2026-07-28 tree-model addition: 24_classification_signals.py's
fit_hgb() and 25_ml_forecast_signal.py's get_ml_signal() 3-way
logistic/mlp/hgb comparison.
"""
import importlib

import numpy as np
import pandas as pd
import pytest

classification_signals = importlib.import_module("24_classification_signals")
ml_forecast_signal = importlib.import_module("25_ml_forecast_signal")


def test_fit_hgb_returns_a_fitted_classifier_with_predict_proba():
    rng = np.random.default_rng(5)
    X = pd.DataFrame(rng.standard_normal((200, 4)), columns=["a", "b", "c", "d"])
    y = pd.Series(np.where(X["a"] + X["b"] > 0, 1, -1))   # learnable linear-ish pattern

    clf = classification_signals.fit_hgb(X, y)
    proba = clf.predict_proba(X)
    assert proba.shape == (200, 2)
    # A learnable pattern fit on its own training data should clearly beat chance.
    preds = clf.predict(X)
    assert (preds == y.values).mean() > 0.7


def test_get_ml_signal_picks_among_three_candidates_on_real_cached_data():
    # Integration-style: real cached daily OHLCV (data_loader's own 12h
    # parquet cache makes a second run of this fast), real feature
    # engineering, real 3-way fit -- proving the selection actually works
    # end to end, not just that fit_hgb() in isolation is valid. Slower
    # than the rest of this suite by design (fits 3 real models), same
    # tradeoff test_trade_planner.py already documents accepting for
    # data_loader's own import-time cost.
    dl = importlib.import_module("data_loader")
    df = dl.fetch_ohlcv("BTC/USDC:USDC", period_days=365)
    if df is None or len(df) < 200:
        pytest.skip("insufficient cached BTC history to run a real 3-way ML comparison")

    sig = ml_forecast_signal.get_ml_signal(df)

    assert sig["model_used"] in ("logistic", "mlp", "hgb", None)
    assert sig["signal"] in ("LONG", "SHORT", "FLAT")
    assert 0.0 <= sig["confidence"] <= 1.0
    # top_features is only ever populated when logistic specifically won.
    if sig["model_used"] != "logistic":
        assert sig["top_features"] == []
