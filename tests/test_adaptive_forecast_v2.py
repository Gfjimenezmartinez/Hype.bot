import importlib

import numpy as np
import pandas as pd
import pytest

af = importlib.import_module("20_adaptive_forecast")


def _df(ret):
    d = pd.DataFrame({"close": 100 * np.exp(np.cumsum(ret))})
    d["log_return"] = np.log(d["close"]).diff()
    return d


def _fc(res, d):
    return float(np.log(res["fc_prices"][-1] / d["close"].iloc[-1]))


def test_pure_noise_gives_near_zero_forecast():
    rng = np.random.default_rng(0)
    fcs = [_fc(af.adaptive_forecast_v2(d := _df(rng.standard_t(4, 365) * 0.014), 5), d) for _ in range(15)]
    assert np.median(np.abs(fcs)) < 0.002          # v1 gave ~5% medians on real data


def test_real_drift_is_detected_with_right_sign():
    rng = np.random.default_rng(1)
    fcs = [_fc(af.adaptive_forecast_v2(d := _df(rng.standard_t(4, 365) * 0.014 + 0.004), 5), d)
           for _ in range(15)]
    assert np.mean(np.array(fcs) > 0) >= 0.8


def test_innovations_are_white_on_random_walk():
    rng = np.random.default_rng(2)
    res = af.adaptive_forecast_v2(_df(rng.normal(0, 0.02, 365)), 5)
    assert abs(res["v2"]["innov_ac1"]) < 0.15       # v1: ~0.85


def test_same_keys_as_v1_and_flag_dispatch(monkeypatch):
    rng = np.random.default_rng(3)
    d = _df(rng.normal(0, 0.02, 365))
    v1 = af.adaptive_forecast(d, horizon=5)
    v2 = af.adaptive_forecast_v2(d, horizon=5)
    assert set(v1) <= set(v2)
    assert v2["x_hat"].shape == (len(d), 4)         # 21_optimal_control reads x_hat[:, 1]
    assert len(v2["fc_prices"]) == 5 and np.all(v2["fc_lower"] < v2["fc_upper"])
    monkeypatch.setattr(af, "ADAPTIVE_FORECAST_V2", True)
    assert "v2" in af.adaptive_forecast(d, horizon=5)
    monkeypatch.setattr(af, "ADAPTIVE_FORECAST_V2", False)
    assert "v2" not in af.adaptive_forecast(d, horizon=5)


def test_too_little_history_raises():
    with pytest.raises(ValueError):
        af.adaptive_forecast_v2(_df(np.zeros(20)), 5)
