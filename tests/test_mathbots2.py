"""b104-b111: GARCH / implied vol inputs, Hawkes jump rate, Guppy direction."""
import numpy as np
import pandas as pd
import pytest

from core.predmkt import feeds, feeds2, hawkes, mathbots2, pricing
from core.predmkt.book import BinaryBook

S2 = (0.004) ** 2 / 3600
CFG = {"usd": 100, "px_lo": 0.03, "px_hi": 0.97, "max_open": 40, "min_edge": 0.04, "min_tau": 20}


def _m(**kw):
    m = {"venue": "polymarket", "id": "m1", "coin": "BTC", "kind": "updown", "K": 100.0, "start": 0, "end": 2e9,
         "dur": 900, "twap_s": 0, "fee_rate": 0.0, "settle_fee": 0.0, "tick": 0.01, "min_size": 1, "label": "m1"}
    m.update(kw)
    return m


def _snap(ya, na, sz=1000):
    return {"yes": {"bid": ya - 0.02, "bid_sz": sz, "ask": ya, "ask_sz": sz},
            "no": {"bid": na - 0.02, "bid_sz": sz, "ask": na, "ask_sz": sz}}


def _fv(S=100.05, tau=600.0, s2=S2):           # fair ~0.62
    return {"fair": pricing.prob_above(S, 100.0, s2, tau), "tau": tau, "S": S, "K": 100.0, "s2": s2, "elapsed": 0.1}


def test_integrated_intensity_limits():
    # no excitation: Poisson, mu * tau
    assert hawkes.integrated_intensity(0.001, 0.0, 0.01, 0.001, 600) == pytest.approx(0.6)
    # elevated now -> more than the stationary mean over a short horizon, converges over a long one
    hi = hawkes.integrated_intensity(0.001, 0.5, 0.01, 0.01, 60)
    assert hi > 0.002 * 60 * 0.9
    m = 0.001 / 0.5
    long = hawkes.integrated_intensity(0.001, 0.5, 0.01, 0.01, 1e6)
    assert long / 1e6 == pytest.approx(m, rel=0.01)


def test_hawkes_fit_finds_clustering():
    rng = np.random.default_rng(0)
    t, now = [], 0.0
    while now < 200:                                     # bursts: clusters of events
        now += rng.exponential(5.0)
        t += list(now + np.cumsum(rng.exponential(0.05, rng.integers(2, 6))))
    t = np.array(sorted(x for x in t if x < 200))
    fit = hawkes.fit_hawkes(t, 200.0)
    assert fit and fit["alpha"] / fit["beta"] > 0.3     # strongly self-exciting


def test_vol_model_changes_only_the_variance(tmp_path, monkeypatch):
    monkeypatch.setattr(feeds2, "garch_var_per_s", lambda c, h: S2 * 4)   # GARCH says vol is 2x
    bk = BinaryBook("t", data_dir=str(tmp_path))
    fv = _fv()
    m = _m()
    # base model: fair ~0.62 vs ask 0.57 -> would take YES; with 2x vol fair ~0.56 -> no edge
    mathbots2.fair_value_vol(m, _snap(0.57, 0.45), fv, bk, dict(CFG, vol_model="garch"))
    assert not bk.pending
    monkeypatch.setattr(feeds2, "garch_var_per_s", lambda c, h: None)       # failed fit: no trade
    mathbots2.fair_value_vol(m, _snap(0.40, 0.62), fv, bk, dict(CFG, vol_model="garch"))
    assert not bk.pending


def test_implied_vol_only_btc_eth():
    assert feeds2.implied_var_per_s("SOL") is None


def test_guppy_direction_follows_separation(tmp_path, monkeypatch):
    up = pd.DataFrame({"c": np.linspace(100, 130, 120)})
    up["o"], up["h"], up["l"], up["v"] = up["c"], up["c"] + 0.1, up["c"] - 0.1, 1.0
    monkeypatch.setattr(feeds2, "klines", lambda c, iv, n=200: up)
    bk = BinaryBook("t", data_dir=str(tmp_path))
    cfg = dict(CFG, max_elapsed=0.25, max_premium=0.03, px_hi=0.75, min_tau=60)
    mathbots2.guppy_direction(_m(), _snap(0.60, 0.42), _fv(), bk, cfg)
    assert bk.pending and bk.pending[0]["side"] == "yes"
    bk2 = BinaryBook("t2", data_dir=str(tmp_path / "b"))
    mathbots2.guppy_direction(_m(), _snap(0.70, 0.32), _fv(), bk2, cfg)    # 0.70 > fair 0.62 + 3c
    assert not bk2.pending


def test_anti_bot_buys_the_opposite_side_of_new_parent_fills(tmp_path):
    from core.predmkt import anti
    parent = BinaryBook("p", data_dir=str(tmp_path / "p"), allow_both=True)
    kid = BinaryBook("a", data_dir=str(tmp_path / "a"), allow_both=True)
    m = _m(fee_rate=0.05)
    cfg = {"anti_of": "p"}
    old = {"side": "yes", "shares": 50.0, "cost": 25, "fee": 0, "t": 1.0, "venue": "polymarket", "coin": "BTC",
           "kind": "updown", "label": "x", "end": 2e9}
    parent.positions["m1|yes"] = old                                     # opened before the anti-bot: ignored
    anti.anti(m, _snap(0.52, 0.50), _fv(), kid, cfg, parent)
    assert not kid.pending
    parent.positions["m1|yes"] = dict(old, t=9e12)                       # a new parent buy
    anti.anti(m, _snap(0.52, 0.50), _fv(), kid, cfg, parent)
    assert [(o["side"], o["shares"], o["limit"]) for o in kid.pending] == [("no", 50.0, 0.50)]
    kid.on_snapshot(m, _snap(0.52, 0.50))
    assert kid.shares("m1", "no") == pytest.approx(50.0)
    anti.anti(m, _snap(0.52, 0.50), _fv(), kid, cfg, parent)             # already mirrored: nothing new
    assert not kid.pending
