import json
import os

import numpy as np
import pandas as pd
import pytest

from core import control, paper, risk, runner
from test_strategies import load, ohlc


def test_controller_pull_follows_trend():
    rng = np.random.default_rng(0)
    up = 100 * np.exp(np.cumsum(0.01 + rng.normal(0, 0.02, 300)))
    down = 100 * np.exp(np.cumsum(-0.01 + rng.normal(0, 0.02, 300)))
    pu, pd_ = control.pulls_from_closes(up), control.pulls_from_closes(down)
    assert pu["median"] > 0 > pd_["median"]
    assert all(np.isfinite(v) for v in pu.values())
    assert control.agree_mult(pu["median"], 1) > 1 > control.agree_mult(pu["median"], -1)


def test_multipliers_bounded():
    for pull in (-5, -0.2, 0, 0.2, 5):
        for side in (1, -1):
            assert risk.CONTROL_MIN <= control.agree_mult(pull, side) <= risk.CONTROL_MAX
    assert control.trim_mult(0.05) == pytest.approx(1.0, abs=1e-4)   # the parent's saturation


def test_momentum_scores_and_direction():
    m = load("b7_momentum")
    rows = {f"C{i}": {"vol_z": i, "accel": i, "squeeze_breakout": 0.0, "z_ext": 0, "rsi": 50, "funding": 0, "cv": 0.01}
            for i in range(30)}
    rows["HOT"] = {"vol_z": 99, "accel": 99, "squeeze_breakout": 1.0, "z_ext": -5, "rsi": 20, "funding": -0.01, "cv": 0.01}
    rows["TOP"] = {"vol_z": -99, "accel": -99, "squeeze_breakout": 0.0, "z_ext": 99, "rsi": 99, "funding": 0.01, "cv": 0.01}
    s = m.score(rows)
    assert m.direction(s.loc["HOT"], m.CONFIG) == 1
    assert m.direction(s.loc["TOP"], m.CONFIG) == -1
    assert m.direction(s.loc["C15"], m.CONFIG) == 0                    # middle of the pack: no trade
    assert m.direction(s.loc["C0"], m.CONFIG) == -1                    # slowest + fading volume reads as exhaustion


def test_meanrevert_quantile_extreme():
    m = load("b8_meanrevert")
    rng = np.random.default_rng(2)
    up = list(100 * np.exp(np.cumsum(0.006 + rng.normal(0, 0.01, 90))))
    sig = m.signal(pd.Series(up + [up[-1] * 0.94]), m.CONFIG)          # -6% day inside an uptrend: buy it
    assert sig is not None and sig[0] == 1 and 0.01 <= sig[4] <= 0.10
    assert m.signal(pd.Series(up + [up[-1] * 1.001]), m.CONFIG) is None
    down = list(100 * np.exp(np.cumsum(-0.006 + rng.normal(0, 0.01, 90))))
    assert m.signal(pd.Series(down + [down[-1] * 0.94]), m.CONFIG) is None   # crash in a downtrend: parent's trend veto


def test_short_squeeze_arm_rules():
    m = load("b9_short_squeeze")
    pct = m.crowding({"A": -0.0005, "B": 0.0001, "C": 0.00012, "D": 0.0002, "E": 0.0003, "F": 0.0004, "G": 0.0001})
    assert pct["A"] == 1.0
    df = ohlc([100, 102, 101, 103, 99, 100] * 5)
    o = m.arm(df, -0.0005, 1.0, 5e6, m.CONFIG)
    assert o and o["trigger"] == df["h"].iloc[-24:].max() and o["stop"] < o["trigger"] < o["target"]
    assert m.arm(df, 0.0001, 1.0, 5e6, m.CONFIG) is None           # funding not negative
    assert m.arm(df, -0.0005, 0.5, 5e6, m.CONFIG) is None          # not crowded enough
    assert m.arm(df, -0.0005, 1.0, 1e6, m.CONFIG) is None          # too illiquid


@pytest.fixture
def lab(tmp_path, monkeypatch):
    bot_dir = tmp_path / "bots" / "bx_risk"
    bot_dir.mkdir(parents=True)
    (bot_dir / "bot.py").write_text(
        "CONFIG = {'start_equity': 10000, 'cycle': '1h'}\n"
        "def on_cycle(ctx):\n"
        "    for coin in ctx.state.get('coins', []):\n"
        "        ctx.emit(coin, 1, 100.0, 99.0, 0.01)\n")
    monkeypatch.setenv("LAB_DATA_ROOT", str(tmp_path / "data"))
    monkeypatch.setattr(paper.hl, "mids", lambda: {c: 100.0 for c in "ABCDEFGH"})
    monkeypatch.setattr(runner.features, "generic", lambda *a, **k: {"side": 1.0})
    monkeypatch.setattr(runner.control, "evaluate", lambda coin, side, now: {"ctrl_mult": 1.5, "ctrl_pull": 0.3})
    monkeypatch.setattr(paper.hl, "candles_since", lambda *a: pd.DataFrame(columns=["o", "h", "l", "c"]))
    monkeypatch.setattr(paper.hl, "funding_history", lambda *a: [])
    return runner.discover(str(tmp_path))[0]


def test_control_scales_main_not_shadow_and_gross_cap(lab):
    lab.book.strategy_state["coins"] = ["A", "B", "C", "D"]
    lab.tick(force_cycle=True)
    main = sorted(lab.book.positions.values(), key=lambda p: p.entry_time)
    sh = list(lab.shadow.positions.values())
    # 1% risk x 1.5 at a 1% stop = 150% notional -> capped at 100% per trade; the 3x gross cap fits 3 trades
    assert len(main) == 3 and len(sh) == 4
    assert main[0].qty * 100 == pytest.approx(risk.MAX_NOTIONAL_PCT * 10_000, rel=0.01)
    assert all(p.meta["size_mult"] == 1.5 for p in main) and all(p.meta["size_mult"] == 1.0 for p in sh)


def test_circuit_breaker_stops_main_only(lab):
    lab.book.peak_equity = 20_000          # equity 10k = 50% below peak
    lab.book.strategy_state["coins"] = ["A"]
    lab.tick(force_cycle=True)
    assert not lab.book.positions and len(lab.shadow.positions) == 1 and lab.book.halted
    hb = json.load(open(os.path.join(lab.data_dir, "heartbeat.json")))
    assert hb["halted"]
