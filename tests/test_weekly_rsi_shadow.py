"""
Weekly-RSI shadow log (2026-11-04): logs weekly RSI at entry and whether a
"weekly RSI < 50" filter would have blocked/favored it. Never touches an
order, never raises.
"""
import importlib

import numpy as np
import pandas as pd

live_executor = importlib.import_module("30_live_executor")


def _daily(drift):
    idx = pd.date_range(end=pd.Timestamp.utcnow().tz_localize(None).normalize(), periods=300, freq="D")
    rng = np.random.default_rng(0)
    r = drift + rng.normal(0, 0.01, len(idx))
    return pd.DataFrame({"close": 100 * np.exp(np.cumsum(r))}, index=idx)


def _run(monkeypatch, drift, direction):
    live_executor._weekly_rsi_cache.clear()
    monkeypatch.setattr(live_executor, "fetch_intraday", lambda *a, **k: _daily(drift))
    live_executor._log_shadow_weekly_rsi("X", "X", direction, "meanrevert", 1.0, 0.6)
    return pd.read_csv(live_executor.WEEKLY_RSI_SHADOW_LOG_PATH).iloc[-1]


def test_downtrend_would_block_long(monkeypatch):
    row = _run(monkeypatch, -0.01, "LONG")
    assert row["weekly_rsi"] < 50 and bool(row["would_block"]) and not bool(row["would_favor"])


def test_downtrend_would_favor_short(monkeypatch):
    row = _run(monkeypatch, -0.01, "SHORT")
    assert bool(row["would_favor"]) and not bool(row["would_block"])


def test_uptrend_flags_nothing(monkeypatch):
    row = _run(monkeypatch, 0.01, "LONG")
    assert row["weekly_rsi"] > 50 and not bool(row["would_block"])


def test_cached_per_day(monkeypatch):
    calls = []
    live_executor._weekly_rsi_cache.clear()
    monkeypatch.setattr(live_executor, "fetch_intraday", lambda *a, **k: calls.append(1) or _daily(0.0))
    live_executor._weekly_rsi("X")
    live_executor._weekly_rsi("X")
    assert len(calls) == 1


def test_fetch_failure_never_raises(monkeypatch):
    live_executor._weekly_rsi_cache.clear()

    def boom(*a, **k):
        raise RuntimeError("api down")
    monkeypatch.setattr(live_executor, "fetch_intraday", boom)
    live_executor._log_shadow_weekly_rsi("X", "X", "LONG", "momentum", 1.0, 0.6)   # must not raise
