"""b30-b32 (added 2026-11-27): copy-trader bots -- pure signal functions."""
import numpy as np
import pandas as pd
import pytest

from test_strategies import load


def test_b30_cme_gap_times_and_plan():
    m = load("b30_cme_gap_fill")
    now = pd.Timestamp("2026-11-29 19:30", tz=m.NY)                  # Sunday evening
    fri, sun = m.gap_times(now)
    assert str(fri) == "2026-11-27 17:00:00-05:00" and str(sun) == "2026-11-29 18:00:00-05:00"
    assert m.gap_times(pd.Timestamp("2026-11-29 17:00", tz=m.NY))[1] == sun - pd.Timedelta(days=7)
    side, stop, target, gap = m.plan(100.0, 103.0, 102.5, m.CONFIG)   # gapped up 3% -> short to the fill
    assert side == -1 and target == 100.0 and stop == pytest.approx(105.5) and gap == pytest.approx(0.03)
    assert m.plan(100.0, 103.0, 99.5, m.CONFIG) is None                # already filled
    assert m.plan(100.0, 100.5, 100.4, m.CONFIG) is None               # gap under 1%
    assert m.plan(100.0, 97.0, 97.5, m.CONFIG)[0] == 1                 # gap down -> long


def test_b31_td_perfected_buy_9_and_13():
    m = load("b31_td_sequential")
    c = np.r_[np.linspace(100, 110, 10), np.linspace(109, 85, 14)]    # a steady fall
    h, l = c + 0.5, c - 0.5
    ev = m.td_events(c, h, l, c)
    nines = [e for e in ev if e[1] == "9"]
    assert len(nines) == 1 and nines[0][2] == 1
    i = nines[0][0]
    assert all(c[j] < c[j - 4] for j in range(i - 8, i + 1)) and not c[i - 9] < c[i - 13]   # exactly 9 in a row
    assert nines[0][3] == pytest.approx(l[i - 8:i + 1].min())
    # a long grind lower completes a buy countdown 13
    c2 = np.r_[np.linspace(100, 110, 10), np.linspace(109, 60, 40)]
    ev2 = m.td_events(c2, c2 + 0.5, c2 - 0.5, c2)
    assert any(e[1] == "13" and e[2] == 1 for e in ev2)
    # rising market -> only sell-side events
    up = np.r_[np.linspace(110, 100, 10), np.linspace(101, 130, 9)]
    assert all(e[2] == -1 for e in m.td_events(up, up + 0.5, up - 0.5, up))


def test_b32_windows_and_setup():
    m = load("b32_ict_silver_bullet")
    W = m.CONFIG["windows"]
    assert m.active_window(pd.Timestamp("2026-11-30 10:05:20", tz=m.NY), W) == pd.Timestamp("2026-11-30 10:00", tz=m.NY)
    assert m.active_window(pd.Timestamp("2026-11-30 11:00:20", tz=m.NY), W) == pd.Timestamp("2026-11-30 10:00", tz=m.NY)
    assert m.active_window(pd.Timestamp("2026-11-30 11:05:20", tz=m.NY), W) is None
    # pre-window range 99-101; sweep below 99, bullish FVG (bar2 high 99.6 < bar4 low 100.0), return into it
    rows = [(100, 100.2, 98.7, 99.0),      # sweep of 99
            (99.0, 99.6, 98.8, 99.5),       # FVG bar 1 (high 99.6)
            (99.5, 100.6, 99.4, 100.5),     # displacement
            (100.5, 100.9, 100.0, 100.8),   # FVG bar 3 (low 100.0 > 99.6)
            (100.8, 100.85, 99.8, 100.2)]   # back into the gap, closes above its bottom
    idx = pd.date_range("2026-11-30 10:00", periods=len(rows), freq="5min", tz=m.NY)
    win = pd.DataFrame(rows, columns=["o", "h", "l", "c"], index=idx)
    side, stop, target, lo, hi = m.setup(win, 101.0, 99.0)
    assert (side, stop, target, lo, hi) == (1, 98.7, 101.0, 99.6, 100.0)
    assert m.setup(win.iloc[:-1], 101.0, 99.0) is None                    # no return yet
    assert m.qualifies(1, 100.2, 98.7, m.CONFIG) and not m.qualifies(1, 100.2, 100.3, m.CONFIG)
    assert m.final_target(1, 100.2, 98.7, 101.0, m.CONFIG) == pytest.approx(103.2)   # range edge < 2R -> 2R
    assert m.final_target(1, 100.2, 99.9, 101.0, m.CONFIG) == 101.0                  # range edge >= 2R
    assert m.final_target(-1, 100.0, 101.0, 99.5, m.CONFIG) == pytest.approx(98.0)
