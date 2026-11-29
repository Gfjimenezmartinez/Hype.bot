"""b120-b123 (added 2026-11-29): risk parity, squeeze combo, S/R bounce, SPRT trend."""
import numpy as np
import pandas as pd
import pytest

from test_strategies import load


def test_b120_equal_risk_contributions_and_vol_target():
    m = load("b120_risk_parity")
    cov = np.array([[0.64, 0.30, 0.0], [0.30, 0.36, 0.0], [0.0, 0.0, 0.04]])
    w = m.erc_weights(cov)
    rc = w * (cov @ w)
    assert w.sum() == pytest.approx(1.0) and (w > 0).all()
    assert rc / rc.sum() == pytest.approx(np.ones(3) / 3, abs=1e-6)       # equal risk contributions
    assert w[2] > w[0]                                                  # the low-vol asset gets the most weight
    rng = np.random.default_rng(0)
    rets = pd.DataFrame(rng.normal(0, [0.04, 0.05, 0.01], (200, 3)), columns=["BTC", "SOL", "PAXG"])
    ws = m.weights(rets, m.CONFIG)
    assert sum(ws.values()) <= m.CONFIG["max_gross"] + 1e-9 and ws["PAXG"] > ws["SOL"]


def test_b121_crowding_compression_breakout():
    m = load("b121_squeeze_combo")
    funds = {f"c{i}": 1e-5 for i in range(20)}
    funds.update({"neg": -5e-4, "pos": 6e-4})
    sc, lc = m.crowd_sets(funds, 0.15)
    assert "neg" in sc and "pos" in lc and "c0" not in sc
    rng = np.random.default_rng(1)
    r = rng.normal(0, 0.01, 800); r[-40:] *= 0.1                       # quiet lately
    c = 100 * np.exp(np.cumsum(r))
    assert m.compressed(c, m.CONFIG)
    df = pd.DataFrame({"h": c * 1.001, "l": c * 0.999, "c": c})
    df.iloc[-1, df.columns.get_loc("c")] = df["h"].iloc[-25:-1].max() * 1.01
    assert m.breakout(df, 24)[0] == 1


def test_b122_tested_and_held_support():
    m = load("b122_sr_bounce")
    c = np.r_[np.linspace(120, 100, 40), np.linspace(100, 130, 40), np.linspace(130, 108, 30)]
    c[39] = 95.0                                                        # a swing low at 95, 70 days ago
    h, l = c * 1.01, c * 0.99
    l[39] = 95.0
    h[-1], l[-1], c[-1] = 109.0, 95.2, 101.0                            # test 95.2 (within 0.5%), close above
    side, lvl = m.bounce(h, l, c, m.CONFIG)
    assert side == 1 and lvl == pytest.approx(95.0)
    c2 = c.copy(); c2[-1] = 94.0                                        # closed through: no bounce
    assert m.bounce(h, l, c2, m.CONFIG) in (None,) or m.bounce(h, l, c2, m.CONFIG)[0] != 1


def test_b123_sprt_detects_a_trend_and_not_noise():
    m = load("b123_sprt_trend")
    cfg = m.CONFIG
    A, B = m.thresholds(cfg)
    assert A == pytest.approx(np.log(0.9 / 0.01)) and B == pytest.approx(np.log(0.1 / 0.99))
    hits = m.sprt_path(np.full(60, 0.01), 0.01, cfg)                   # +1 sigma per hour: a strong up trend
    assert hits and hits[0][1] == 1
    rng = np.random.default_rng(2)
    noise = rng.normal(0, 0.01, 20000)
    rate = len(m.sprt_path(noise, 0.01, cfg)) / 20000
    assert rate < 0.01                                                  # rare false alarms on pure noise
