"""b124-b136: FHS / EVT, HMM regime mixture, seasonal vol, order-book imbalance, calibration,
cross-venue arbitrage."""
import numpy as np
import pandas as pd
import pytest

from core.predmkt import empirical, feeds2, mathbots3, models3, pricing
from core.predmkt.book import BinaryBook


def _walk(n=1000, sigma=0.001, seed=1, df_t=None):
    rng = np.random.default_rng(seed)
    r = rng.standard_t(df_t, n) * sigma / np.sqrt(df_t / (df_t - 2)) if df_t else rng.normal(0, sigma, n)
    c = 100 * np.exp(np.cumsum(r))
    idx = pd.date_range("2026-11-01", periods=n, freq="1min")
    return pd.DataFrame({"o": c, "h": c, "l": c, "c": c, "v": 1.0}, index=idx)


def _m(**kw):
    m = {"venue": "polymarket", "id": "m1", "coin": "BTC", "kind": "updown", "K": None, "start": 0, "end": 2e9,
         "dur": 900, "twap_s": 0, "fee_rate": 0.0, "settle_fee": 0.0, "tick": 0.01, "min_size": 1, "label": "m1",
         "ref": "chainlink-twap60"}
    m.update(kw)
    return m


@pytest.fixture(autouse=True)
def _clear():
    empirical._cache.clear()
    models3._hmm.clear()
    models3._season.clear()
    yield


def test_fhs_matches_lognormal_on_gaussian_data(monkeypatch):
    df = _walk()
    monkeypatch.setattr(feeds2, "klines", lambda c, iv, n=200, ttl=None: df)
    smp = empirical.samples("BTC", 600)
    s2 = smp["sigma_now"] ** 2 / 60
    for K in (99.9, 100.0, 100.1):
        fv = {"S": 100.0, "K": K, "tau": 600.0}
        assert empirical.prob(_m(), fv) == pytest.approx(pricing.prob_above(100.0, K, s2, 600), abs=0.06)


def test_evt_tail_fatter_on_fat_tailed_data(monkeypatch):
    df = _walk(df_t=3, seed=4)
    monkeypatch.setattr(feeds2, "klines", lambda c, iv, n=200, ttl=None: df)
    smp = empirical.samples("BTC", 300)
    far = 100.0 * np.exp(4.5 * smp["sigma_now"] * np.sqrt(smp["k"]))
    fv = {"S": 100.0, "K": far, "tau": 300.0}
    p_evt = empirical.prob(_m(), fv, evt=True)
    s2 = smp["sigma_now"] ** 2 / 60
    assert 0 < p_evt < 0.05 and p_evt > pricing.prob_above(100.0, far, s2, 300)


def test_regime_mixture_reduces_to_normal_with_one_regime(monkeypatch):
    var = 1e-8
    monkeypatch.setattr(models3, "_hmm_fit", lambda c: {"var": np.array([var, var]), "A": np.array([[0.9, 0.1], [0.2, 0.8]]),
                                                         "pi": np.array([0.3, 0.7])})
    fv = {"S": 100.0, "K": 100.05, "tau": 900.0}
    assert models3.regime_prob(_m(kind="above"), fv) == pytest.approx(pricing.prob_above(100.0, 100.05, var, 900))


def test_regime_volatile_state_spreads_the_price(monkeypatch):
    calm, wild = 1e-9, 1e-7
    def fit(pi):
        return {"var": np.array([calm, wild]), "A": np.array([[0.99, 0.01], [0.01, 0.99]]), "pi": np.array(pi)}
    fv = {"S": 100.0, "K": 100.2, "tau": 900.0}
    monkeypatch.setattr(models3, "_hmm_fit", lambda c: fit([1.0, 0.0]))
    p_calm = models3.regime_prob(_m(kind="above"), fv)
    monkeypatch.setattr(models3, "_hmm_fit", lambda c: fit([0.0, 1.0]))
    from core.predmkt import bgfit
    bgfit.clear()                                        # new model: drop the cached fit
    p_wild = models3.regime_prob(_m(kind="above"), fv)
    assert p_calm < p_wild < 0.5


def test_seasonal_flat_profile_is_neutral(monkeypatch):
    monkeypatch.setattr(models3, "_profile", lambda c: np.ones((2, 24)))
    assert models3.seasonal_mult("BTC", 1.8e9, 3600) == pytest.approx(1.0)
    prof = np.ones((2, 24))
    prof[0, 14] = prof[0, 15] = 3.0                      # US-open hours are 3x as volatile
    monkeypatch.setattr(models3, "_profile", lambda c: prof)
    t = pd.Timestamp("2026-12-01 14:00", tz="UTC").timestamp()              # a Tuesday
    assert models3.seasonal_mult("BTC", t, 3600) > 1.5


def _snap(ya, na, sz=1000):
    return {"yes": {"bid": ya - 0.01, "bid_sz": sz, "ask": ya, "ask_sz": sz},
            "no": {"bid": na - 0.01, "bid_sz": sz, "ask": na, "ask_sz": sz}}


def test_obi_bets_the_heavy_side(tmp_path, monkeypatch):
    monkeypatch.setattr(models3, "imbalance", lambda c: -0.55)
    bk = BinaryBook("t", data_dir=str(tmp_path))
    cfg = {"usd": 100, "max_open": 40, "max_dur": 3600, "max_elapsed": 0.3, "min_imbalance": 0.4, "max_premium": 0.02,
           "px_hi": 0.75, "min_tau": 60}
    fv = {"fair": 0.5, "tau": 800.0, "S": 100, "K": 100, "s2": 1e-8, "elapsed": 0.1}
    mathbots3.obi_direction(_m(), _snap(0.50, 0.51), fv, bk, cfg)
    assert bk.pending and bk.pending[0]["side"] == "no"


def test_calibration_idle_without_data(monkeypatch, tmp_path):
    monkeypatch.setenv("LAB_COLLECT_ROOT", str(tmp_path))
    models3._cal.clear()
    p, st = models3.calibrated(_m(), {"fair": 0.6}, _snap(0.5, 0.5))
    assert p is None and not st["active"]


def test_cross_arb_pairs_only_across_venues(tmp_path):
    bk = BinaryBook("t", data_dir=str(tmp_path), allow_both=True)
    cfg = {"usd": 100, "max_open": 40, "min_edge": 0.01, "max_age_s": 8, "min_tau": 30, "min_gap_bp": 3.0,
           "ref": "chainlink-twap60"}
    hl = _m(venue="hyperliquid", id="52485", K=59416.48, end=1000.0, settle_fee=0.0014)
    pm = _m(venue="polymarket", id="btc-15m", K=None, end=1000.0, fee_rate=0.05)
    view = {"hyperliquid|52485": (hl, _snap(0.60, 0.42), 0.0, None),
            "polymarket|btc-15m": (pm, _snap(0.66, 0.30), 0.0, {"K": 59485.36})}      # YES(59416) .60 + NO(59485) .30
    mathbots3.cross_arb(view, bk, cfg, now=1.0)
    assert {(o["mid"], o["side"]) for o in bk.pending} == {("52485", "yes"), ("btc-15m", "no")}
    bk2 = BinaryBook("t2", data_dir=str(tmp_path / "b"), allow_both=True)
    same_venue = {"a": view["hyperliquid|52485"], "b": (dict(hl, id="x", K=59485.36), _snap(0.66, 0.30), 0.0, None)}
    mathbots3.cross_arb(same_venue, bk2, cfg, now=1.0)
    assert not bk2.pending
