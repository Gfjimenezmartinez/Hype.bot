"""b33 (added 2026-11-28): b7 shorts-only with uncapped vol stop, 720-move target, low-exhaustion-first."""
import numpy as np
import pandas as pd
import pytest

from test_strategies import load


def test_config_inherits_b7_except_the_fixes():
    m, b7 = load("b33_momentum_short_v2"), load("b7_momentum")
    diff = {k for k in m.CONFIG if m.CONFIG[k] != b7.CONFIG.get(k)}
    assert diff == {"max_stop", "tp_window"}
    assert m.CONFIG["max_stop"] == 0.25 and m.CONFIG["tp_window"] == 720


def test_stop_follows_vol_and_no_longer_sticks_at_3pct():
    m = load("b33_momentum_short_v2")
    cfg = m.CONFIG
    assert m.stop_pct(0.004, cfg) == pytest.approx(1.75 * 0.004 * np.sqrt(32))      # ~3.96%, b7 would cap at 3%
    assert m.stop_pct(0.0001, cfg) == cfg["min_stop"]
    assert m.stop_pct(1.0, cfg) == 0.25


def test_target_is_the_85th_pct_of_the_last_720_short_moves():
    m = load("b33_momentum_short_v2")
    cfg = m.CONFIG
    rng = np.random.default_rng(0)
    c = pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.004, 1000))))
    want = (-c.pct_change(32)).dropna().iloc[-720:].quantile(0.85)
    assert m.target_pct(c, cfg) == pytest.approx(want)
    assert m.target_pct(c.iloc[:300], cfg) is None                                 # under 360 moves: no target


def test_candidates_shorts_only_persisted_lowest_exhaustion_first():
    m = load("b33_momentum_short_v2")
    cfg = m.CONFIG
    now = pd.DataFrame({"explosion": [10, 10, 80, 10, 10], "exhaustion": [90, 70, 20, 80, 75]},
                       index=["A", "B", "LONG", "C", "NEW"])
    prev = pd.DataFrame({"explosion": [10, 10, 80, 10, 10], "exhaustion": [88, 66, 20, 70, 40]},
                        index=["A", "B", "LONG", "C", "NEW"])
    rows = {k: {"rsi": 60.0} for k in now.index}
    rows["C"]["rsi"] = 5.0                                                          # chase-RSI veto
    assert m.candidates(now, prev, rows, cfg) == ["B", "A"]                         # NEW didn't persist
