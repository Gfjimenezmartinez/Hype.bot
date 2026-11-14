"""
trade_context.py (2026-11-14): S/R + quantile placement of a planned trade.
Shadow-only; these tests pin the geometry on a synthetic price path.
"""
import importlib
import os

import numpy as np
import pandas as pd
import pytest

import trade_context as tc

live_executor = importlib.import_module("30_live_executor")


def _bars(n=400, seed=1, vol=0.02):
    """Range-bound path between ~90 and ~110 so pivots form on both sides."""
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    close = 100 + 10 * np.sin(t / 15) + rng.normal(0, 1, n)
    hi = close * (1 + np.abs(rng.normal(0, vol, n)))
    lo = close * (1 - np.abs(rng.normal(0, vol, n)))
    idx = pd.date_range("2025-01-01", periods=n, freq="D")
    return pd.DataFrame({"open": close, "high": hi, "low": lo, "close": close}, index=idx)


def test_long_under_resistance_with_tight_stop_is_cautioned():
    df = _bars()
    res = max(l for l, s in tc.levels(df, "X", 100.0) if l > 100.0)    # any level above
    near_res = min(l for l, s in tc.levels(df, "X", 100.0) if l > 100.0)
    entry = near_res * 0.999                       # 0.1% under the nearest resistance
    row = tc.entry_context("X", "LONG", entry, entry * 0.95, res * 1.01, df=df)
    assert row["barrier"] == pytest.approx(near_res)
    assert row["barrier_room_R"] < tc.BARRIER_MIN_ROOM_R and row["tp1_past_barrier"]
    assert not row["stop_inside_1d_noise"]         # 5% stop vs ~2% daily dips
    assert row["would_caution"] and "R away" in row["flags"]
    tight = tc.entry_context("X", "LONG", entry, entry * 0.997, res * 1.01, df=df)
    assert tight["stop_hit_prob_1d"] > tc.STOP_NOISE_PROB and tight["stop_inside_1d_noise"]


def test_short_mirrors_long():
    df = _bars()
    near_sup = max(l for l, s in tc.levels(df, "X", 100.0) if l < 100.0)
    entry = near_sup * 1.005
    row = tc.entry_context("X", "SHORT", entry, entry * 1.10, entry * 0.97, df=df)
    assert row["barrier"] == pytest.approx(near_sup)
    assert row["barrier_room_R"] < 1                # support 0.5% below vs 10% stop
    assert not row["stop_inside_1d_noise"]          # 10% stop is outside daily noise


def test_no_floor_below_the_whole_range():
    df = _bars()
    entry = float(df["low"].min()) * 0.8            # below every level in the window
    row = tc.entry_context("X", "LONG", entry, entry * 0.9, entry * 1.05, df=df)
    assert row["no_floor"] and row["floor"] is None
    assert "no support below" in row["flags"]


def test_bands_are_ordered_and_bracket_entry():
    row = tc.entry_context("X", "LONG", 100.0, 95.0, 103.0, df=_bars())
    for h in ("1d", "1w"):
        q = [row[f"band_{h}_q{x}"] for x in ("05", "10", "50", "90", "95")]
        assert q == sorted(q) and q[0] < 100.0 < q[-1]


def test_missing_data_returns_none():
    assert tc.entry_context("X", "LONG", 100.0, 95.0, 103.0) is None   # conftest: no fetch


def test_executor_shadow_log_writes_a_row_and_never_raises(monkeypatch):
    df = _bars()
    monkeypatch.setattr(tc, "_daily_bars", lambda *a, **k: df)
    plan = {"entry": 100.0, "sl1": 95.0, "tp1": 103.0, "tp2": 106.0, "conviction": 0.4}
    live_executor._log_shadow_trade_context("X", "X", "LONG", "meanrevert", plan)
    row = pd.read_csv(live_executor.TRADE_CONTEXT_SHADOW_LOG_PATH).iloc[-1]
    assert row["strategy"] == "meanrevert" and row["entry"] == 100.0 and "would_caution" in row
    monkeypatch.setattr(tc, "entry_context", lambda *a, **k: 1 / 0)
    live_executor._log_shadow_trade_context("X", "X", "LONG", "meanrevert", plan)   # swallowed
