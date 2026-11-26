import json
import os

import numpy as np
import pandas as pd
import pytest

from core import ml, paper, runner


def synth(n, informative, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    y = (x + rng.normal(scale=0.7, size=n) > 0).astype(int) if informative else rng.integers(0, 2, n)
    t = pd.date_range("2026-01-01", periods=n, freq="h").strftime("%Y-%m-%dT%H:%M:%S")
    return pd.DataFrame({"time": t, "y": y, "f1": x, "noise": rng.normal(size=n)})


def test_train_waits_for_data():
    model, rep = ml.train(synth(20, True))
    assert model is None and rep["status"] == "WAITING"


def test_train_finds_real_signal_and_rejects_noise():
    _, rep = ml.train(synth(300, True))
    assert rep["status"] == "SIGNAL" and rep["auc_test"] > 0.7
    flat = [ml.train(synth(300, False, seed=s))[1]["status"] for s in range(5)]
    assert flat.count("SIGNAL") <= 1          # alpha 0.10: noise passes at most rarely


def test_labelled_joins_shadow_main_and_groups(tmp_path):
    sig = pd.DataFrame([
        {"time": "2026-01-01T00:00:00", "main_trade_id": "m1", "shadow_trade_id": "s1", "features": json.dumps({"a": 1.0})},
        {"time": "2026-01-01T01:00:00", "main_trade_id": "m2", "shadow_trade_id": "", "features": json.dumps({"a": 2.0})},
        {"time": "2026-01-01T02:00:00", "main_trade_id": "perp", "shadow_trade_id": "", "features": json.dumps({"a": 3.0})},
        {"time": "2026-01-01T03:00:00", "main_trade_id": "open", "shadow_trade_id": "", "features": json.dumps({"a": 4.0})},
    ])
    sig.to_csv(tmp_path / "signals.csv", index=False)
    main = pd.DataFrame([{"trade_id": "m1", "group": "", "net_pnl": -5.0}, {"trade_id": "m2", "group": "", "net_pnl": 3.0},
                         {"trade_id": "perp", "group": "g", "net_pnl": -1.0}, {"trade_id": "spot", "group": "g", "net_pnl": 4.0}])
    shadow = pd.DataFrame([{"trade_id": "s1", "group": "", "net_pnl": 2.0}])
    main.to_csv(tmp_path / "m.csv", index=False)
    shadow.to_csv(tmp_path / "s.csv", index=False)
    df = ml.labelled(str(tmp_path / "signals.csv"), [str(tmp_path / "m.csv"), str(tmp_path / "s.csv")])
    assert list(df["y"]) == [1, 1, 1]          # shadow copy wins; package = -1 + 4 > 0; open trade skipped


@pytest.fixture
def lab(tmp_path, monkeypatch):
    """A minimal bot folder + fake market data."""
    bot_dir = tmp_path / "bots" / "bx_test"
    bot_dir.mkdir(parents=True)
    (bot_dir / "bot.py").write_text(
        "CONFIG = {'start_equity': 10000, 'cycle': '1h', 'max_open': 1}\n"
        "def on_cycle(ctx):\n"
        "    for coin in ('AAA', 'BBB'):\n"
        "        ctx.emit(coin, 1, 100.0, 95.0, 0.01, target=110.0, main=len(ctx.book.positions) < ctx.cfg['max_open'])\n")
    monkeypatch.setenv("LAB_DATA_ROOT", str(tmp_path / "data"))
    monkeypatch.setattr(paper.hl, "mids", lambda: {"AAA": 100.0, "BBB": 100.0})
    monkeypatch.setattr(runner.features, "generic", lambda *a, **k: {"side": 1.0, "x": 0.5})
    monkeypatch.setattr(runner.control, "evaluate", lambda coin, side, now: {"ctrl_mult": 1.0})
    monkeypatch.setattr(paper.hl, "candles_since", lambda *a: pd.DataFrame(columns=["o", "h", "l", "c"]))
    monkeypatch.setattr(paper.hl, "funding_history", lambda *a: [])
    return runner.discover(str(tmp_path))[0]


def test_emit_respects_main_caps_and_shadow_takes_all(lab):
    assert lab.tick(force_cycle=True) == "ok"
    assert len(lab.book.positions) == 1                    # main: capped at 1
    assert len(lab.shadow.positions) == 2                  # shadow: every signal
    sig = pd.read_csv(lab.ml.signals_path)
    assert len(sig) == 2 and sig.shadow_trade_id.notna().all() and sig.main_trade_id.notna().sum() == 1
    assert sig.ml_status.iloc[0] == "WAITING"
    hb = json.load(open(os.path.join(lab.data_dir, "heartbeat.json")))
    assert hb["shadow_open"] == 2 and hb["status"] == "ok"
    lab.tick(force_cycle=True)                             # shadow never doubles up on a coin
    assert len(lab.shadow.positions) == 2
