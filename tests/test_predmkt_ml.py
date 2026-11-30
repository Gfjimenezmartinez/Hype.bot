"""Shadow ML of the prediction-market bots (core/predmkt/ml.py): it only logs, and it must
beat the price, not just predict wins."""
import csv
import json
import os

import numpy as np
import pandas as pd
import pytest

import run_predmkt
from core.predmkt import ml
from core.predmkt.book import BinaryBook

LAB = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _m(**kw):
    m = {"venue": "polymarket", "id": "mkt1", "coin": "BTC", "kind": "updown", "K": 100.0, "start": 0, "end": 2e9,
         "dur": 900, "twap_s": 60, "fee_rate": 0.05, "settle_fee": 0.0, "tick": 0.01, "min_size": 5, "label": "test"}
    m.update(kw)
    return m


def _snap(yb, ya, nb, na, sz=1000):
    return {"yes": {"bid": yb, "bid_sz": sz, "ask": ya, "ask_sz": sz}, "no": {"bid": nb, "bid_sz": sz, "ask": na, "ask_sz": sz}}


def _rows(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def synth(n, edge, seed=0, per_hour=3):
    """Entries whose win chance is the price, plus `edge` * x on the logit scale."""
    rng = np.random.default_rng(seed)
    be, x = rng.uniform(0.05, 0.95, n), rng.normal(size=n)
    p = 1 / (1 + np.exp(-(ml.logit(be) + edge * x)))
    t = pd.Timestamp("2026-01-01") + pd.to_timedelta(np.arange(n) * 60 // per_hour, unit="m")
    return pd.DataFrame({"time": t.strftime("%Y-%m-%dT%H:%M:%S"),
                         "exit": (t + pd.Timedelta(minutes=10)).strftime("%Y-%m-%dT%H:%M:%S"),
                         "hour": np.arange(n) // per_hour, "be": be, "y": (rng.uniform(size=n) < p).astype(int),
                         "proba": np.nan, "price_logit": ml.logit(be), "x": x})


def test_price_alone_is_not_a_signal_but_real_information_is():
    from sklearn.metrics import roc_auc_score
    fair = [synth(400, 0.0, s) for s in range(20)]
    assert np.mean([roc_auc_score(d.y, d.be) for d in fair]) > 0.75      # a win/loss AUC would "find" this
    assert sum(ml.train(d)[1]["status"] == "SIGNAL" for d in fair) <= 5   # ours does not (alpha 0.10)
    assert ml.train(synth(600, 1.2))[1]["status"] == "SIGNAL"


def test_waits_for_rows_and_for_enough_independent_hours():
    assert ml.train(synth(30, 1.0))[1]["status"] == "WAITING"
    model, rep = ml.train(synth(200, 2.0, per_hour=50))        # many rows, but only a few hours
    assert model is not None and rep["status"] == "FLAT" and rep["p"] is None


def test_training_rows_unsettled_at_test_start_are_dropped():
    d = synth(200, 1.0)
    d["exit"] = "2027-01-01T00:00:00"                           # nothing had settled before the test
    assert ml._holdout(d, 0) is None


def test_breakeven_includes_fees():
    assert ml.breakeven(_m(), 0.40, "take") == pytest.approx(0.40 + 0.05 * 0.4 * 0.6)
    assert ml.breakeven(_m(), 0.40, "make") == pytest.approx(0.40)
    assert ml.breakeven(_m(settle_fee=0.02), 0.40, "make") == pytest.approx(0.40 / 0.98)


def test_features_come_from_the_decision_snapshot_and_join_to_the_trade(tmp_path):
    bk, m = BinaryBook("t", data_dir=str(tmp_path)), _m()
    bk.ml = ml.PredML(str(tmp_path))
    bk.on_snapshot(m, _snap(0.30, 0.40, 0.57, 0.70))
    bk.take(m, "yes", 0.40, 100, {"fair": 0.5, "edge": 0.1, "S": 101.0, "K": 100.0, "s2": 1e-8, "imbalance": 0.3})
    assert not os.path.exists(bk.ml.signals_path)               # nothing is logged until it fills
    bk.on_snapshot(m, _snap(0.38, 0.39, 0.60, 0.62))           # fills here: different spread and price
    rows = _rows(bk.ml.signals_path)
    x = json.loads(rows[0]["features"])
    assert len(rows) == 1 and x["spread"] == pytest.approx(0.10) and x["m_imbalance"] == 0.3 and x["model_gap"] > 0
    assert float(rows[0]["breakeven"]) == pytest.approx(0.412)  # the decision's limit price, not the 0.39 fill
    bk.take(m, "yes", 0.39, 50, {"fair": 0.5})
    bk.on_snapshot(m, _snap(0.38, 0.39, 0.60, 0.62))
    assert len(_rows(bk.ml.signals_path)) == 1                  # adding to a position: no new row
    bk.settle("mkt1", 1.0)
    d = ml.labelled(bk.ml.signals_path, bk.ml.trades_path)
    assert len(d) == 1 and d["y"].iloc[0] == 1 and d["hour"].iloc[0] == int(2e9 // 3600)


def test_maker_quote_is_logged_and_survives_a_restart(tmp_path):
    bk, m = BinaryBook("t", data_dir=str(tmp_path)), _m()
    bk.ml = ml.PredML(str(tmp_path))
    bk.on_snapshot(m, _snap(0.30, 0.45, 0.50, 0.70))
    bk.quote(m, "yes", 0.35, 100, {"fair": 0.5}, True)
    bk.save()
    bk2 = BinaryBook("t", data_dir=str(tmp_path))
    bk2.ml = ml.PredML(str(tmp_path))
    bk2.on_snapshot(m, _snap(0.30, 0.34, 0.60, 0.70))
    rows = _rows(bk2.ml.signals_path)
    assert len(rows) == 1 and rows[0]["how"] == "make" and float(rows[0]["breakeven"]) == pytest.approx(0.35)


def test_ml_never_changes_trading_even_when_it_breaks(tmp_path):
    class Broken(ml.PredML):
        def predict(self, be, x, md=None):
            raise RuntimeError("boom")

    def run(name, cls):
        bk, m = BinaryBook(name, data_dir=str(tmp_path / name)), _m()
        bk.ml = cls(bk.dir) if cls else None
        bk.on_snapshot(m, _snap(0.38, 0.40, 0.59, 0.61))
        bk.take(m, "yes", 0.40, 100, {"fair": 0.5})
        bk.on_snapshot(m, _snap(0.38, 0.40, 0.59, 0.61))
        bk.settle("mkt1", 1.0)
        return bk.cash, bk.realized, bk.n_trades, bk.ml.last_error if bk.ml else None
    off, on, broken = run("off", None), run("on", ml.PredML), run("broken", Broken)
    assert off[:3] == on[:3] == broken[:3] and off[2] == 1
    assert on[3] is None and "boom" in broken[3]


def test_retrains_once_a_day_and_reloads_the_same_model(tmp_path, monkeypatch):
    d = synth(300, 1.0)
    monkeypatch.setattr(ml, "labelled", lambda s, t: d)
    a = ml.PredML(str(tmp_path))
    assert a.maybe_retrain("2026-01-02T00:00:01") and not a.maybe_retrain("2026-01-02T09:00:00")
    x = {"x": 1.0, "price_logit": 0.0}
    p = a.predict(0.5, x)
    assert p > 0.5 and ml.PredML(str(tmp_path)).predict(0.5, x) == pytest.approx(p)
    assert a.maybe_retrain("2026-01-03T00:00:01")


def test_failed_retrain_keeps_the_model_and_waits_an_hour(tmp_path, monkeypatch):
    a = ml.PredML(str(tmp_path))
    monkeypatch.setattr(ml, "labelled", lambda s, t: synth(300, 1.0))
    a.maybe_retrain("2026-01-02T00:00:01")
    old = a.state
    monkeypatch.setattr(ml, "labelled", lambda s, t: 1 / 0)
    assert a.maybe_retrain("2026-01-03T00:00:01") and a.state is old and "ZeroDivision" in a.last_error
    assert not a.maybe_retrain("2026-01-03T00:00:31")           # lets the other bots train


def test_half_written_trade_row_is_skipped(tmp_path):
    (tmp_path / "s.csv").write_text("time,market,side,end,breakeven,ml_proba,features\n"
                                    "t1,m1,yes,7200,0.4,,{}\nt2,m2,yes,7200,0.4,,{}\n")
    (tmp_path / "t.csv").write_text("entry_time,exit_time,market,side,shares,payout\n"
                                    "t1,t9,m1,yes,10,10\nt2,t9,m2,yes")
    d = ml.labelled(str(tmp_path / "s.csv"), str(tmp_path / "t.csv"))
    assert list(d["y"]) == [1]


def test_every_predbot_gets_its_own_ml(tmp_path, monkeypatch):
    from core.predmkt import book
    monkeypatch.setattr(book, "bot_data_dir", lambda name: str(tmp_path / name))
    bots = run_predmkt.load_bots(LAB)
    assert bots and all(isinstance(b["book"].ml, ml.PredML) for b in bots)
    assert len({b["book"].ml.signals_path for b in bots}) == len(bots)
