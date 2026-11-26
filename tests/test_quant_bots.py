import numpy as np
import pandas as pd
import pytest

from core import paper, portfolio, runner
from test_strategies import load, ohlc


def series(drift, n=200, vol=0.02, seed=0):
    rng = np.random.default_rng(seed)
    return pd.Series(100 * np.exp(np.cumsum(drift + rng.normal(0, vol, n))))


def test_tsmom_signs_and_gross_cap():
    m = load("b10_vol_target_tsmom")
    w = m.target_weights({"UP": series(0.01), "DOWN": series(-0.01, seed=1)}, m.CONFIG)
    assert w["UP"] > 0 > w["DOWN"]
    cfg = dict(m.CONFIG, target_vol=50.0)                 # absurd target -> caps must bind
    w = m.target_weights({f"C{i}": series(0.01, seed=i) for i in range(10)}, cfg)
    assert sum(abs(v) for v in w.values()) == pytest.approx(cfg["max_gross"])
    assert all(abs(v) <= cfg["max_coin_pct"] + 1e-12 for v in w.values())


def test_low_vol_baskets_equal_side_risk():
    m = load("b11_low_vol_factor")
    vols = {f"C{i}": 0.3 + 0.1 * i for i in range(25)}
    w = m.baskets(vols, m.CONFIG)
    longs, shorts = [c for c in w if w[c] > 0], [c for c in w if w[c] < 0]
    assert set(longs) == {f"C{i}" for i in range(5)} and set(shorts) == {f"C{i}" for i in range(20, 25)}
    risk_l = sum(w[c] * vols[c] for c in longs)
    risk_s = -sum(w[c] * vols[c] for c in shorts)
    assert risk_l == pytest.approx(risk_s)
    assert sum(abs(v) for v in w.values()) == pytest.approx(m.CONFIG["gross"])
    assert sum(w[c] for c in longs) > -sum(w[c] for c in shorts)    # low-vol side carries more notional


def test_carry_select_buffer():
    m = load("b12_funding_carry_xsec")
    f = {f"C{i}": (i - 15) * 1e-5 for i in range(30)}              # C0 most negative ... C29 most positive
    longs, shorts = m.select(f, held_long=["C8"], held_short=["C26"], cfg=m.CONFIG)
    assert "C8" in longs and "C26" in shorts                         # inside the top/bottom-10 buffer: kept
    assert longs[1] == "C0" and "C29" in shorts and len(longs) == len(shorts) == 5


def test_capitulation_event_both_sides():
    m = load("b13_capitulation_reversal")
    rng = np.random.default_rng(3)
    c = list(100 * np.exp(np.cumsum(rng.normal(0, 0.005, 760))))
    v = list(1000 * np.exp(rng.normal(0, 0.2, 760)))
    crash = ohlc(c + [c[-1] * 0.93], v + [20000.0])
    assert m.event(crash, m.CONFIG)[0] == 1
    pump = ohlc(c + [c[-1] * 1.07], v + [20000.0])
    assert m.event(pump, m.CONFIG)[0] == -1
    assert m.event(ohlc(c + [c[-1] * 0.93], v + [1000.0]), m.CONFIG) is None   # no volume: not forced flow


def test_regime_labels_calm_bull_vs_crash():
    m = load("b14_regime_switching")
    bull = series(0.004, 400, 0.02, seed=4).tolist()
    crash = (bull[-1] * series(-0.006, 120, 0.06, seed=5) / 100).tolist()
    lab_crash, post, stats = m.regime(pd.Series(bull + crash), m.CONFIG)
    assert lab_crash == "RISK-OFF" and post > 0.5
    lab_bull, _, _ = m.regime(pd.Series(bull + crash + (crash[-1] * series(0.006, 150, 0.015, seed=6) / 100).tolist()),
                              m.CONFIG)
    assert lab_bull in ("RISK-ON", "NEUTRAL")


@pytest.fixture
def ctx(tmp_path, monkeypatch):
    bot_dir = tmp_path / "bots" / "bx_pf"
    bot_dir.mkdir(parents=True)
    (bot_dir / "bot.py").write_text("CONFIG = {'start_equity': 10000, 'cycle': '1d', 'shadow': False}\n"
                                    "def on_cycle(ctx):\n    pass\n")
    monkeypatch.setenv("LAB_DATA_ROOT", str(tmp_path / "data"))
    prices = {"A": 100.0, "B": 50.0}
    monkeypatch.setattr(paper.hl, "mids", lambda: prices)
    monkeypatch.setattr(runner.features, "generic", lambda *a, **k: {"side": 1.0})
    bot = runner.discover(str(tmp_path))[0]
    return runner.Ctx(bot)


def test_rebalance_open_resize_flip(ctx):
    portfolio.rebalance(ctx, {"A": 2000.0, "B": -1000.0})
    pos = {p.coin: p for p in ctx.book.open_positions()}
    assert pos["A"].side == 1 and pos["A"].qty * 100 == pytest.approx(2000)
    assert pos["B"].side == -1 and pos["B"].stop == pytest.approx(50 * 1.25)
    portfolio.rebalance(ctx, {"A": 2100.0, "B": 1000.0})          # A within band: kept; B flips
    pos2 = {p.coin: p for p in ctx.book.open_positions()}
    assert pos2["A"].id == pos["A"].id and pos2["B"].side == 1
    portfolio.rebalance(ctx, {"A": 4000.0})                       # A resized, B exited
    pos3 = {p.coin: p for p in ctx.book.open_positions()}
    assert set(pos3) == {"A"} and pos3["A"].qty * 100 == pytest.approx(4000)
