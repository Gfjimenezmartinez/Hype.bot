"""
Tests for ma_cross_screener.py's scan_ma_cross() / _compute_ma_cross() --
2026-09-30, explicit user request to add MA_Cross (already one of
16_backtesting.py's 7 backtested strategies, and already partially live
via 62_strategy_selector.py's per-ticker override into 17_trade_planner)
as a genuine live signal generator. This fires on a FRESH SMA(10)/SMA(30)
crossover on the last CLOSED daily bar, wired into the momentum pipeline
as signal_type "ma_cross" the same way majors_breakout.py's
scan_daily_breakout() already is.

No live network -- fetch_intraday_parallel is monkeypatched throughout.
"""
import importlib

import numpy as np
import pandas as pd
import pytest

mc = importlib.import_module("ma_cross_screener")


def _closes_with_flat_then_ramp(flat_bars=60, ramp_bars=25, ramp_daily_return=0.02):
    """flat_bars of a perfectly constant price (SMA_fast == SMA_slow
    exactly, no ambiguity), then ramp_bars of a steady daily_return --
    deterministic, no randomness: the short (fast) SMA window fills with
    ramp-inflated values well before the long (slow) one does, so fast
    crosses above slow partway through the ramp, exactly once, and stays
    there for the rest of it (a monotonic trend never crosses back)."""
    flat = np.ones(flat_bars)
    ramp = np.full(ramp_bars, 1.0 + ramp_daily_return)
    return 100.0 * np.cumprod(np.concatenate([[1.0], flat, ramp]))


def _first_flip_index(closes):
    """Independently (not via the function under test) finds the first
    index where SMA(fast) > SMA(slow) -- used to build fixtures that are
    exactly at, one bar before, or well past the real crossover point."""
    s = pd.Series(closes)
    fast = s.rolling(mc.MA_CROSS_FAST_PERIOD).mean()
    slow = s.rolling(mc.MA_CROSS_SLOW_PERIOD).mean()
    above = (fast > slow) & slow.notna()
    return int(above[above].index[0])


def _df_from_closes(closes, forming_return=0.0):
    closes = np.append(closes, closes[-1] * (1 + forming_return))
    idx = pd.date_range("2026-01-01", periods=len(closes), freq="1D")
    vol = np.full(len(closes), 1_000_000.0)
    return pd.DataFrame({"close": closes, "volume": vol}, index=idx)


# ============================================================
# _compute_ma_cross -- pure numeric correctness
# ============================================================

def test_fresh_upward_cross_fires_long():
    closes = _closes_with_flat_then_ramp(ramp_daily_return=0.02)
    flip = _first_flip_index(closes)
    df = _df_from_closes(closes[:flip + 1])   # last CLOSED bar == the flip bar
    sig = mc._compute_ma_cross("UP", df)
    assert sig is not None
    assert sig["direction"] == "LONG"
    assert sig["signal_type"] == "ma_cross"
    assert sig["sl1"] < sig["entry"] < sig["tp1"]
    assert sig["ma_fast"] > sig["ma_slow"]


def test_fresh_downward_cross_fires_short():
    closes = _closes_with_flat_then_ramp(ramp_daily_return=-0.02)
    # _first_flip_index() looks for the first "fast > slow" bar, which
    # never happens for a pure downtrend -- find the analogous "first
    # fast < slow" point instead.
    s = pd.Series(closes)
    fast = s.rolling(mc.MA_CROSS_FAST_PERIOD).mean()
    slow = s.rolling(mc.MA_CROSS_SLOW_PERIOD).mean()
    below = (fast < slow) & slow.notna()
    flip = int(below[below].index[0])
    df = _df_from_closes(closes[:flip + 1])
    sig = mc._compute_ma_cross("DOWN", df)
    assert sig is not None
    assert sig["direction"] == "SHORT"
    assert sig["tp1"] < sig["entry"] < sig["sl1"]
    assert sig["ma_fast"] < sig["ma_slow"]


def test_tie_then_cross_is_still_detected_as_fresh():
    """Regression test for a real bug found building this: a naive
    boolean "fast > slow" check can't tell "equal -> below" apart from
    "below -> below" (both read False == False). A flat-then-ramp fixture
    passes through an EXACT tie (fast == slow during the flat region)
    before crossing, so this specifically exercises that transition."""
    closes = _closes_with_flat_then_ramp(ramp_daily_return=-0.02)
    s = pd.Series(closes)
    fast = s.rolling(mc.MA_CROSS_FAST_PERIOD).mean()
    slow = s.rolling(mc.MA_CROSS_SLOW_PERIOD).mean()
    below = (fast < slow) & slow.notna()
    flip = int(below[below].index[0])
    # the bar immediately before the flip must be an exact tie, not
    # "already below" -- otherwise this isn't testing the tie case at all
    assert fast.iloc[flip - 1] == pytest.approx(slow.iloc[flip - 1])
    df = _df_from_closes(closes[:flip + 1])
    sig = mc._compute_ma_cross("TIEBREAK", df)
    assert sig is not None
    assert sig["direction"] == "SHORT"


def test_one_bar_before_cross_does_not_fire():
    closes = _closes_with_flat_then_ramp(ramp_daily_return=0.02)
    flip = _first_flip_index(closes)
    df = _df_from_closes(closes[:flip])   # one closed bar short of the flip
    sig = mc._compute_ma_cross("NOTYET", df)
    assert sig is None


def test_already_crossed_a_while_ago_does_not_refire():
    closes = _closes_with_flat_then_ramp(ramp_bars=25, ramp_daily_return=0.02)
    flip = _first_flip_index(closes)
    df = _df_from_closes(closes[:flip + 10])   # well past the flip, trend still intact
    sig = mc._compute_ma_cross("STALE", df)
    assert sig is None


def test_flat_history_no_cross_returns_none():
    closes = _closes_with_flat_then_ramp(flat_bars=90, ramp_bars=0)
    df = _df_from_closes(closes)
    assert mc._compute_ma_cross("FLAT", df) is None


def test_insufficient_history_returns_none():
    closes = _closes_with_flat_then_ramp(flat_bars=10, ramp_bars=5)
    df = _df_from_closes(closes)
    assert mc._compute_ma_cross("NEW", df) is None


def test_entry_price_is_the_live_last_bar_not_the_closed_bar():
    closes = _closes_with_flat_then_ramp(ramp_daily_return=0.02)
    flip = _first_flip_index(closes)
    df = _df_from_closes(closes[:flip + 1], forming_return=0.10)
    sig = mc._compute_ma_cross("UP", df)
    assert sig["entry"] == pytest.approx(float(df["close"].iloc[-1]))
    assert sig["entry"] != pytest.approx(float(df["close"].iloc[-2]))


def test_still_forming_bar_never_changes_the_cross_decision():
    closes = _closes_with_flat_then_ramp(ramp_daily_return=0.02)
    flip = _first_flip_index(closes)
    trimmed = closes[:flip + 1]
    sig_calm = mc._compute_ma_cross("UP", _df_from_closes(trimmed, forming_return=0.0))
    sig_wild = mc._compute_ma_cross("UP", _df_from_closes(trimmed, forming_return=-0.5))
    assert sig_calm is not None and sig_wild is not None
    assert sig_calm["direction"] == sig_wild["direction"] == "LONG"
    assert sig_calm["ma_fast"] == pytest.approx(sig_wild["ma_fast"])
    assert sig_calm["ma_slow"] == pytest.approx(sig_wild["ma_slow"])


def test_stop_and_take_profit_respect_the_one_to_five_pct_cap():
    closes = _closes_with_flat_then_ramp(ramp_daily_return=0.02)
    flip = _first_flip_index(closes)
    df = _df_from_closes(closes[:flip + 1])
    sig = mc._compute_ma_cross("UP", df)
    stop_pct = abs(sig["entry"] - sig["sl1"]) / sig["entry"]
    assert 0.01 - 1e-9 <= stop_pct <= 0.05 + 1e-9


def test_conviction_within_bounds():
    closes = _closes_with_flat_then_ramp(ramp_daily_return=0.02)
    flip = _first_flip_index(closes)
    df = _df_from_closes(closes[:flip + 1])
    sig = mc._compute_ma_cross("UP", df)
    assert mc.MA_CROSS_CONVICTION_BASE <= sig["conviction"] <= 1.0


# ============================================================
# scan_ma_cross -- orchestration
# ============================================================

def test_scan_ma_cross_uses_1d_interval_and_cache(monkeypatch):
    calls = {}

    def fake_fetch(tickers, interval, limit, use_cache, verbose):
        calls.update(tickers=tickers, interval=interval, limit=limit, use_cache=use_cache)
        return {}

    monkeypatch.setattr(mc, "fetch_intraday_parallel", fake_fetch)
    mc.scan_ma_cross({"BTC": "BTC/USDC:USDC"})
    assert calls["interval"] == "1d"
    assert calls["use_cache"] is True
    assert calls["limit"] == mc.MA_CROSS_HISTORY_BARS
    assert calls["tickers"] == {"BTC": "BTC/USDC:USDC"}


def test_scan_ma_cross_filters_to_only_fresh_crosses(monkeypatch):
    up_closes = _closes_with_flat_then_ramp(ramp_daily_return=0.02)
    up_flip = _first_flip_index(up_closes)
    flat_closes = _closes_with_flat_then_ramp(flat_bars=90, ramp_bars=0)

    fake_data = {
        "UP": _df_from_closes(up_closes[:up_flip + 1]),        # qualifies (fresh cross)
        "FLAT": _df_from_closes(flat_closes),                   # no cross at all
        "NEW": _df_from_closes(_closes_with_flat_then_ramp(flat_bars=5, ramp_bars=3)),  # too little history
    }
    monkeypatch.setattr(mc, "fetch_intraday_parallel",
                        lambda tickers, interval, limit, use_cache, verbose: fake_data)
    plans = mc.scan_ma_cross({k: f"{k}/USDC:USDC" for k in fake_data})
    assert {p["ticker"] for p in plans} == {"UP"}
    assert plans[0]["signal_type"] == "ma_cross"


def test_scan_ma_cross_empty_universe_returns_empty(monkeypatch):
    monkeypatch.setattr(mc, "fetch_intraday_parallel",
                        lambda tickers, interval, limit, use_cache, verbose: {})
    assert mc.scan_ma_cross({}) == []
