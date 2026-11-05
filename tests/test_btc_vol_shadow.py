"""
BTC-vol targeting shadow log (2026-11-04): logs the would-be size multiplier
at entry, never touches an order, never raises.
"""
import importlib

import numpy as np
import pandas as pd

live_executor = importlib.import_module("30_live_executor")


def _bars(vol_recent):
    rng = np.random.default_rng(0)
    r = np.concatenate([rng.normal(0, 0.005, 1400), rng.normal(0, vol_recent, 100)])
    return pd.DataFrame({"close": 80_000 * np.exp(np.cumsum(r))})


def _run(monkeypatch, vol_recent):
    live_executor._btc_vol_ratio_cache.clear()
    monkeypatch.setattr(live_executor, "fetch_intraday", lambda *a, **k: _bars(vol_recent))
    live_executor._log_shadow_btc_vol("X", "X", "LONG", "meanrevert", 1.0, 0.6)
    return pd.read_csv(live_executor.BTC_VOL_SHADOW_LOG_PATH).iloc[-1]


def test_high_btc_vol_would_size_down(monkeypatch):
    row = _run(monkeypatch, 0.02)
    assert row["btc_vol_ratio"] > 1.5 and row["would_size_mult"] < 0.7


def test_calm_btc_would_size_up_within_cap(monkeypatch):
    row = _run(monkeypatch, 0.002)
    assert row["btc_vol_ratio"] < 1.0 and 1.0 < row["would_size_mult"] <= 2.0


def test_ratio_cached_within_the_hour(monkeypatch):
    calls = []
    live_executor._btc_vol_ratio_cache.clear()
    monkeypatch.setattr(live_executor, "fetch_intraday", lambda *a, **k: calls.append(1) or _bars(0.005))
    live_executor._btc_vol_ratio()
    live_executor._btc_vol_ratio()
    assert len(calls) == 1


def test_fetch_failure_never_raises(monkeypatch):
    live_executor._btc_vol_ratio_cache.clear()

    def boom(*a, **k):
        raise RuntimeError("api down")
    monkeypatch.setattr(live_executor, "fetch_intraday", boom)
    live_executor._log_shadow_btc_vol("X", "X", "LONG", "momentum", 1.0, 0.6)   # must not raise
