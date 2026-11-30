"""b144-b151: GP probability, copula shift, Kalman-fused spot, Thompson-sampling meta-bot."""
import numpy as np
import pandas as pd
import pytest

from core.predmkt import feeds, feeds2, mathbots4, models4
from core.predmkt.book import BinaryBook


def _snap(ya, na, sz=1000):
    return {"yes": {"bid": ya - 0.01, "bid_sz": sz, "ask": ya, "ask_sz": sz},
            "no": {"bid": na - 0.01, "bid_sz": sz, "ask": na, "ask_sz": sz}}


def _m(**kw):
    m = {"venue": "polymarket", "id": "m1", "coin": "ETH", "kind": "updown", "K": None, "start": 0, "end": 1000.0,
         "dur": 900, "twap_s": 0, "fee_rate": 0.0, "settle_fee": 0.0, "tick": 0.01, "min_size": 1, "label": "m1"}
    m.update(kw)
    return m


def test_copula_shift_moves_with_the_btc_market():
    same, d0 = models4.copula_shift(0.5, 0.6, 0.6, 0.9)
    assert same == pytest.approx(0.5) and d0 == pytest.approx(0.0)          # BTC market agrees with us: no shift
    up, d = models4.copula_shift(0.5, 0.5, 0.8, 0.9)
    assert d > 0 and up > 0.5                                                # market more bullish on BTC
    assert models4.copula_shift(0.5, 0.5, 0.8, 0.0)[0] == pytest.approx(0.5)   # uncorrelated: no shift


def test_gp_prob_on_a_trend(monkeypatch):
    x = np.arange(121)
    df = pd.DataFrame({"c": 100 * np.exp(0.0005 * x)})
    monkeypatch.setattr(feeds2, "klines", lambda c, iv, n=200, ttl=None: df)
    models4._gp.clear()
    p_up = models4.gp_prob(_m(kind="above"), {"S": 100 * np.exp(0.0005 * 120), "K": 100 * np.exp(0.0005 * 120), "tau": 600.0})
    assert p_up is not None and p_up > 0.5                                   # GP extrapolates the rise


def test_fused_spot_converges_between_sources(monkeypatch):
    models4._fuse.clear()
    monkeypatch.setattr(feeds, "refresh_spot_pm", lambda coins: None)
    monkeypatch.setattr(feeds, "spot_pm", lambda c, max_age=15: 100.0)
    monkeypatch.setattr(feeds, "spot_hl", lambda c: 100.2)
    monkeypatch.setattr(models4, "_coinbase", lambda c: 100.1)
    monkeypatch.setattr(feeds, "var_per_s", lambda c: 1e-8)
    s = models4.fused_spot("BTC", ttl=0)
    assert 100.0 <= s <= 100.2


def test_copula_value_trades_alt_on_btc_information(tmp_path, monkeypatch):
    monkeypatch.setattr(feeds, "corr", lambda coins: np.array([[1.0, 0.9], [0.9, 1.0]]))
    bk = BinaryBook("t", data_dir=str(tmp_path))
    cfg = {"usd": 100, "px_lo": 0.03, "px_hi": 0.97, "max_open": 40, "min_edge": 0.04, "min_tau": 20,
           "max_age_s": 8, "max_btc_spread": 0.05}
    fv = {"fair": 0.5, "tau": 600.0, "S": 1, "K": 1, "s2": 1e-8, "elapsed": 0.3}
    view = {"b": (_m(id="btc", coin="BTC"), _snap(0.80, 0.21), 0.0, dict(fv, fair=0.5)),   # market says BTC up
            "e": (_m(id="eth"), _snap(0.52, 0.49), 0.0, dict(fv))}                       # ETH still priced flat
    mathbots4.copula_value(view, bk, cfg, now=1.0)
    assert [(o["mid"], o["side"]) for o in bk.pending] == [("eth", "yes")]


def test_thompson_copies_the_best_posterior(tmp_path):
    good, bad = BinaryBook("g", data_dir=str(tmp_path / "g")), BinaryBook("b", data_dir=str(tmp_path / "b"))
    hdr = "entry_time,exit_time,venue,market,coin,kind,label,side,how,shares,avg_px,cost,fee,payout,net,R,fair_at_entry,edge_at_entry,tau_at_entry,meta\n"
    (tmp_path / "g" / "trades.csv").write_text(hdr + "".join(f"t,t,pm,m,BTC,updown,l,yes,take,1,0.5,1,0,2,1,1.0,,,,\n" for _ in range(60)))
    (tmp_path / "b" / "trades.csv").write_text(hdr + "".join(f"t,t,pm,m,BTC,updown,l,yes,take,1,0.5,1,0,0,-1,-1.0,,,,\n" for _ in range(60)))
    me = BinaryBook("me", data_dir=str(tmp_path / "me"))
    cfg = {"usd": 100, "redraw_s": 900}
    m = _m(id="m1")
    mathbots4.thompson(m, _snap(0.5, 0.5), None, me, cfg, {"good": good, "bad": bad})
    assert cfg["_ts"]["chosen"] == "good"
    good.positions["m1|no"] = {"side": "no", "shares": 1000.0, "cost": 500, "fee": 0, "t": 9e12, "venue": "polymarket",
                               "coin": "ETH", "kind": "updown", "label": "x", "end": 1000.0}
    mathbots4.thompson(m, _snap(0.5, 0.5), None, me, cfg, {"good": good, "bad": bad})
    assert [(o["side"], o["shares"]) for o in me.pending] == [("no", 200.0)]          # capped at $100
