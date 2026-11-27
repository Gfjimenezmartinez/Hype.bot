"""b20-b23 (added 2026-11-27): pure signal functions."""
import numpy as np
import pandas as pd
import pytest

from test_strategies import load


def test_b20_bear_and_support_break():
    m = load("b20_support_break_short")
    cfg = m.CONFIG
    up = np.linspace(100, 200, 300)
    down = np.linspace(200, 90, 200)
    assert m.bear(np.r_[up, down]) and not m.bear(up)
    # a clear swing low at 100 formed ~30 days ago, never closed below, then broken by the last close
    c = np.r_[np.linspace(140, 110, 170), np.linspace(108, 101, 10), [100.5], np.linspace(102, 110, 10),
              np.linspace(110, 104, 19), [98.0]]
    lo = c - 0.5
    lo[180] = 100.0
    assert m.broken_level(lo, c, cfg) == pytest.approx(100.0)
    c2 = c.copy()
    c2[-2] = 99.0                                  # already closed below the day before: not a FIRST close
    assert m.broken_level(lo, c2, cfg) is None


def test_b21_weekly_rsi_cross():
    m = load("b21_weekly_rsi_short")
    idx = pd.date_range("2024-01-01", periods=7 * 40, freq="D")    # Monday start -> complete weeks
    c = pd.Series(np.r_[np.linspace(100, 200, 7 * 30), np.linspace(200, 150, 7 * 10)], index=idx)
    rsi = m.weekly_rsi(c)
    assert rsi.iloc[-12] > 60 and rsi.iloc[-1] < 50
    crosses = [i for i in range(1, len(rsi)) if m.crossed_down(rsi.iloc[:i + 1])]
    assert len(crosses) == 1


def test_b22_unlock_window_and_targets():
    m = load("b22_unlock_prefade")
    cfg = m.CONFIG
    cal = pd.DataFrame({"coin": ["AAA", "BBB", "CCC", "BTC"], "date": ["2026-12-05", "2026-12-20", "2026-12-04", "2026-12-05"],
                        "pct_supply": [3.0, 5.0, 1.0, 9.0]})
    now = pd.Timestamp("2026-11-29 12:00")
    assert m.active_cliffs(cal, now, cfg) == {"AAA": pd.Timestamp("2026-12-05")}   # BBB too early, CCC too small
    assert m.active_cliffs(cal, pd.Timestamp("2026-12-06 00:00"), cfg) == {}          # closed at the unlock-day close
    tg = m.targets({"AAA": pd.Timestamp("2026-12-05"), "DDD": pd.Timestamp("2026-12-07")}, 10_000, cfg)
    assert tg["AAA"] == tg["DDD"] == -1500 and tg["BTC"] == pytest.approx(3000)


def test_b23_pair_signal_and_netting():
    m = load("b23_pair_relative_fade")
    cfg = m.CONFIG
    rng = np.random.default_rng(1)
    common = np.cumsum(rng.normal(0, 0.01, 800))
    b = 100 * np.exp(common + rng.normal(0, 0.001, 800))
    a = 50 * np.exp(common + rng.normal(0, 0.001, 800))
    assert m.signal(a, b, cfg) is None
    a2 = a.copy()
    a2[-1] *= 1.04                                   # A outran B by ~4% in the last day
    gap, corr = m.signal(a2, b, cfg)
    assert gap > 0.025 and corr > 0.75
    pkg = {"a": "SOL", "b": "ETH", "gap": gap, "pa": 100.0, "pb": 10.0}
    assert m.spread_move(pkg, 103.0, 10.0) > 0 and m.spread_move(pkg, 97.0, 10.0) < 0
    # SOL outran ETH -> short SOL / long ETH; ETH outran BTC -> short ETH / long BTC: ETH legs cancel
    tg = m.net_targets({"SOL/ETH": pkg, "ETH/BTC": {"a": "ETH", "b": "BTC", "gap": 0.03}}, 10_000, cfg)
    assert tg["SOL"] == -2000 and tg["BTC"] == 2000 and "ETH" not in tg
