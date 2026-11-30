"""b137-b140: ports of Crypto.Quant.AI.Bot.Auto scripts 20/42, 37, 59, 24."""
import importlib.util
import os

import numpy as np
import pandas as pd

LAB = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(LAB, "bots", name, "bot.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_kalman_slope_t_has_the_trend_sign_and_no_lookahead():
    b = load("b137_kalman_trend")
    rng = np.random.default_rng(0)
    up = 100 * np.exp(np.cumsum(0.004 + rng.normal(0, 0.01, 300)))
    t_up = b.slope_t(up, b.CONFIG)
    assert t_up[-1] > 2
    assert b.slope_t(1e4 / up, b.CONFIG)[-1] < -2
    # forward only: the value at bar 200 does not change when later bars are added
    assert b.slope_t(up[:201], b.CONFIG)[-1] == t_up[200]


def test_residual_momentum_beta_and_neutral_book():
    b = load("b139_residual_momentum")
    rng = np.random.default_rng(1)
    rb = rng.normal(0, 0.03, 70)
    rc = 2.0 * rb + rng.normal(0, 0.01, 70)
    score, beta = b.residual_score(rc, rb, b.CONFIG)
    assert abs(beta - 2.0) < 0.2 and score is not None
    coins = [f"C{i}" for i in range(20)]
    score = {c: float(i) for i, c in enumerate(coins)}
    w = b.book_weights(score, {c: 0.8 for c in coins}, {c: 1.5 for c in coins}, b.CONFIG)
    assert w["C19"] > 0 and w["C0"] < 0                              # long winners, short losers
    assert abs(sum(w[c] * (1.5 if c != "BTC" else 1.0) for c in w)) < 1e-9   # zero beta with the BTC leg


def test_gp_forecast_follows_a_smooth_trend():
    b = load("b138_gp_forecast")
    x = np.arange(130)
    up = 100 * np.exp(0.01 * x + 0.002 * np.sin(x / 3))
    z, mu, sd = b.gp_z(up, b.CONFIG)
    assert z > 0 and sd > 0


def test_rf_trains_on_pooled_coins_without_label_leak():
    b = load("b140_rf_direction")
    rng = np.random.default_rng(2)
    idx = pd.date_range("2024-01-01", periods=700, freq="D")
    btc = pd.DataFrame({"c": 100 * np.exp(np.cumsum(rng.normal(0, 0.02, 700)))}, index=idx)
    frames = {}
    for k in range(4):
        c = pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.03, 700))), index=idx)
        frames[k] = (b.features(pd.DataFrame({"c": c}), btc), c)
    model, acc = b.train(frames, b.CONFIG)
    assert model is not None and 0.3 < acc < 0.7                    # random data: no skill
