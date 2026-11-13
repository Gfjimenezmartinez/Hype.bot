"""
Meanrevert 4h trend filter (2026-11-12): no LONG below the 4h EMA50, no SHORT
above it. Fails open when bars are missing. See MEANREVERT_TREND_FILTER.
"""
import importlib

import numpy as np
import pandas as pd
import pytest

live_executor = importlib.import_module("30_live_executor")


def _bars(direction):
    idx = pd.date_range("2026-10-01", periods=1000, freq="1h")
    close = np.linspace(100, 150, 1000) if direction == "up" else np.linspace(150, 100, 1000)
    return pd.DataFrame({"close": close}, index=idx)


@pytest.fixture
def filter_on(monkeypatch):
    monkeypatch.setattr(live_executor, "MEANREVERT_TREND_FILTER", True)
    calls = []

    def fake(trend):
        def _f(symbol, interval="5m", use_cache=True, limit=None):
            calls.append((symbol, interval))
            return None if trend is None else _bars(trend)
        monkeypatch.setattr(live_executor, "fetch_intraday", _f)
    return fake, calls


@pytest.mark.parametrize("trend,direction,blocked", [
    ("down", "LONG", True), ("down", "SHORT", False),
    ("up", "SHORT", True), ("up", "LONG", False)])
def test_blocks_only_against_trend(filter_on, trend, direction, blocked):
    fake, _ = filter_on
    fake(trend)
    reason = live_executor._trend_skip_reason("ARB/USDC:USDC", direction)
    assert (reason is not None) == blocked
    if blocked:
        assert reason.startswith("trend filter:")


def test_fails_open_without_bars(filter_on):
    fake, _ = filter_on
    fake(None)
    assert live_executor._trend_skip_reason("ARB/USDC:USDC", "LONG") is None


def test_too_little_history_fails_open(filter_on, monkeypatch):
    monkeypatch.setattr(live_executor, "fetch_intraday",
                        lambda *a, **k: _bars("down").iloc[-200:])   # 50 4h bars < 2 x EMA span
    assert live_executor._trend_skip_reason("NEW/USDC:USDC", "LONG") is None


def test_disabled_flag_never_blocks(filter_on, monkeypatch):
    fake, calls = filter_on
    fake("down")
    monkeypatch.setattr(live_executor, "MEANREVERT_TREND_FILTER", False)
    assert live_executor._trend_skip_reason("ARB/USDC:USDC", "LONG") is None
    assert calls == []


def test_trend_is_cached_per_symbol(filter_on):
    fake, calls = filter_on
    fake("down")
    live_executor._trend_skip_reason("ARB/USDC:USDC", "LONG")
    live_executor._trend_skip_reason("ARB/USDC:USDC", "SHORT")
    assert calls == [("ARB/USDC:USDC", "1h")]
