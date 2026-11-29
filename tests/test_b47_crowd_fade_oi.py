"""b47 (added 2026-11-28): crowd-fade on open interest, BTC-hedged."""
import numpy as np
import pytest

from test_strategies import load


def test_crowd_score_signs_and_btc_excluded():
    m = load("b47_crowd_fade_oi")
    old = {"A": [100, 10.0], "B": [100, 10.0], "C": [100, 10.0], "BTC": [5, 60000.0]}
    now = {"A": [150, 11.0], "B": [150, 9.0], "C": [80, 11.0], "BTC": [6, 61000.0]}
    s = m.crowd_scores(now, old)
    assert "BTC" not in s
    assert s["A"] == pytest.approx(np.log(1.5))        # OI built WITH a rise: crowded
    assert s["B"] == pytest.approx(-np.log(1.5))       # OI built AGAINST the move
    assert s["C"] == pytest.approx(np.log(0.8))        # OI unwinding on a rise


def test_legs_short_the_crowded_top():
    m = load("b47_crowd_fade_oi")
    scores = {f"c{i}": float(i) for i in range(20)}
    longs, shorts = m.legs(scores, 0.2)
    assert longs == ["c0", "c1", "c2", "c3"] and shorts == ["c16", "c17", "c18", "c19"]


def test_targets_are_beta_neutral():
    m = load("b47_crowd_fade_oi")
    t = m.targets(["L1", "L2"], ["S1", "S2"], {"L1": 1.5, "L2": 1.0, "S1": 0.5, "S2": 2.0}, 10_000, 1.5)
    leg = 10_000 * 1.5 / 4
    assert t["L1"] == leg and t["S1"] == -leg
    net = sum(v * {"L1": 1.5, "L2": 1.0, "S1": 0.5, "S2": 2.0, "BTC": 1.0}[c] for c, v in t.items())
    assert net == pytest.approx(0.0)


def test_beta_estimate():
    m = load("b47_crowd_fade_oi")
    rng = np.random.default_rng(0)
    b = np.cumsum(rng.normal(0, 0.01, 200))
    c = 2.0 * b + np.cumsum(rng.normal(0, 0.001, 200))
    assert m.beta(np.exp(c), np.exp(b)) == pytest.approx(2.0, abs=0.1)
    assert m.beta(np.exp(c[:20]), np.exp(b[:20])) == 1.0           # too little history -> 1


def test_rebalance_uses_a_nearby_snapshot_when_the_exact_hour_is_missing():
    """Fix 2026-11-29: one missed hourly cycle must not skip the day's rebalance."""
    import datetime as dt
    m = load("b47_crowd_fade_oi")
    hour = dt.datetime(2026, 11, 30, 0, 0)
    coins = [f"C{i}" for i in range(20)]
    snaps = {(hour - dt.timedelta(hours=23)).isoformat(): {c: [100.0, 10.0] for c in coins}}  # 24h-ago missing, 23h present
    calls = {}

    class HL:
        def perp_ctx(self):
            return {c: {"oi": 100.0 + i, "mark": 10.0 + 0.1 * i} for i, c in enumerate(coins + ["BTC"])}

        def liquid_perps(self, *a):
            return coins

        def mids(self):
            return {c: 10.0 for c in coins + ["BTC"]}

    class Log:
        def info(self, *a): calls.setdefault("log", []).append(a[0] % a[1:] if len(a) > 1 else a[0])
        warning = info

    class Book:
        def equity(self, *a): return 10_000.0

    class Port:
        def rebalance(self, ctx, tg, **k): calls["targets"] = tg

    class Ctx:
        cfg, state, now, hl, log, book, portfolio = m.CONFIG, {"snaps": snaps}, hour, HL(), Log(), Book(), Port()

        def candles(self, coin, iv, n):
            import pandas as pd
            return pd.DataFrame({"c": np.linspace(10, 11, 50)})

    m.on_cycle(Ctx())
    assert "targets" in calls and any("+1h" in s for s in calls["log"])
