"""
Tests for the 2026-07-28 forecast-model-selection metric fix:
26_walkforward_validation.py's best_model_for_ticker() now ranks by
directional HitRate (not RMSE), with significance tested against a fixed
50% chance baseline (not "beat the runner-up" or "beat Naive specifically"
-- both were tried and rejected, see the function's own docstring/comments
for why).
"""
import importlib

import numpy as np
import pandas as pd
import pytest

walkforward = importlib.import_module("26_walkforward_validation")


def test_best_model_for_ticker_ranks_by_hitrate_not_rmse(monkeypatch):
    # A model with WORSE RMSE but BETTER HitRate should now win -- the
    # direct regression guard for this fix (the old code would have picked
    # "MagnitudeWinner" here; the new code must pick "DirectionWinner").
    h_label = "5d"
    n = 200
    fake_actual = {h_label: np.ones(n)}   # every actual outcome is a small positive move
    fake_fc = {
        "Naive":            {h_label: np.zeros(n)},
        "DirectionWinner":  {h_label: np.full(n, 0.5)},    # right sign, big magnitude miss
        "MagnitudeWinner":  {h_label: np.full(n, -0.01)},  # wrong sign, tiny magnitude miss
    }
    fake_metrics = {
        h_label: {
            "Naive":           {"RMSE": 1.0,  "MAE": 1.0,  "HitRate": 0.0},
            "DirectionWinner": {"RMSE": 0.5,  "MAE": 0.5,  "HitRate": 1.0},   # worse RMSE, perfect HitRate
            "MagnitudeWinner": {"RMSE": 0.05, "MAE": 0.05, "HitRate": 0.0},   # best RMSE, zero HitRate
        }
    }
    monkeypatch.setattr(walkforward, "walk_forward_forecasts_multi",
                         lambda *a, **k: (fake_actual, fake_fc))
    monkeypatch.setattr(walkforward, "compute_metrics_multi",
                         lambda *a, **k: fake_metrics)

    best, metrics, significance = walkforward.best_model_for_ticker(
        pd.Series(np.zeros(n)), horizon_days=5, min_train=0)

    assert best == "DirectionWinner"
    assert significance["tested"] is True
    assert significance["runner_up"] == "chance (50%)"


def test_best_model_for_ticker_falls_back_to_naive_when_not_significant(monkeypatch):
    # HitRate barely above 0.5 with high variance -- shouldn't clear the
    # bootstrap CI against chance.
    h_label = "5d"
    n = 40
    rng = np.random.default_rng(11)
    actual_vals = rng.choice([-1.0, 1.0], size=n)
    # A "coin flip" forecast: right about half the time, no real skill.
    coinflip_fc = actual_vals * rng.choice([-1.0, 1.0], size=n)
    fake_actual = {h_label: actual_vals}
    fake_fc = {"Naive": {h_label: np.zeros(n)}, "CoinFlip": {h_label: coinflip_fc}}
    fake_metrics = {h_label: {
        "Naive":    {"RMSE": 1.0, "MAE": 1.0, "HitRate": 0.0},
        "CoinFlip": {"RMSE": 1.0, "MAE": 1.0, "HitRate": float((np.sign(actual_vals) == np.sign(coinflip_fc)).mean())},
    }}
    monkeypatch.setattr(walkforward, "walk_forward_forecasts_multi",
                         lambda *a, **k: (fake_actual, fake_fc))
    monkeypatch.setattr(walkforward, "compute_metrics_multi",
                         lambda *a, **k: fake_metrics)

    best, metrics, significance = walkforward.best_model_for_ticker(
        pd.Series(np.zeros(n)), horizon_days=5, min_train=0)

    assert best == "Naive"
    assert significance["significant"] is False


def test_best_model_for_ticker_runs_on_real_cached_data():
    dl = importlib.import_module("data_loader")
    df = dl.fetch_ohlcv("BTC/USDC:USDC", period_days=365)
    if df is None or len(df) < 120:
        pytest.skip("insufficient cached BTC history")
    returns = df["log_return"].dropna()
    best, metrics, significance = walkforward.best_model_for_ticker(returns, horizon_days=5)
    assert best in metrics or best == "Naive"
    assert significance["tested"] in (True, False)
