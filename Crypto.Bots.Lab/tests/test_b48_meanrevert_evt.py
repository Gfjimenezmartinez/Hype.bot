"""b48 (added 2026-11-28): b8 with peaks-over-threshold stops."""
import importlib.util
import os

import numpy as np
import pandas as pd
import pytest

from test_strategies import load

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def daily(n, seed=0, df_t=3):
    rng = np.random.default_rng(seed)
    r = 0.03 * rng.standard_t(df_t, n)
    c = 100 * np.exp(np.cumsum(r))
    wig = np.abs(0.01 * rng.standard_t(df_t, n))
    return pd.DataFrame({"o": c, "h": c * (1 + wig), "l": c * (1 - wig), "c": c, "v": 1.0},
                        index=pd.date_range("2023-01-01", periods=n, freq="D"))


def test_only_the_stop_settings_differ_from_b8():
    m, b8 = load("b48_meanrevert_evt"), load("b8_meanrevert")
    assert {k for k in m.CONFIG if m.CONFIG[k] != b8.CONFIG.get(k)} == {
        "evt_lookback_d", "evt_h_d", "evt_u", "evt_q", "evt_band", "evt_min_windows"}
    assert m.manage.__code__.co_code == b8.manage.__code__.co_code


def test_evt_stop_matches_the_research_definition():
    m = load("b48_meanrevert_evt")
    spec = importlib.util.spec_from_file_location("evt_stops", os.path.join(ROOT, "research", "evt", "evt_stops.py"))
    E = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(E)
    d = daily(800)
    for side in (1, -1):
        bot = m.evt_stop_pct(d, side, m.CONFIG)
        a = E.adverse(d, side, 3)
        ref = float(np.clip(E.stop_distance(a.values[-730:], "EVT95"), 0.01, 0.35))
        assert bot == pytest.approx(ref, rel=0.02)
        emp90 = np.quantile(m.adverse_sample(d.iloc[-733:], side, 3), 0.90)
        assert bot > emp90                                       # beyond the threshold


def test_too_little_history_falls_back():
    m = load("b48_meanrevert_evt")
    assert m.evt_stop_pct(daily(60), 1, m.CONFIG) is None
