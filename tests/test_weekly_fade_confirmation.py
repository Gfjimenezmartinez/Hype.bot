"""
Tests for the weekly big-picture confirmation gate on momentum's
structure-fade entries (2026-09-14, explicit user critique: "shouldn't
it look at weekly or monthly quantiles/density for any live decision,
otherwise we are always entering at median or average and it is just a
mean reversion... going back after a spike or downfall"). A daily-only
"extreme" has no idea whether it's fighting a much bigger weekly move --
this requires the most recent WEEK's own realized return to itself be
extreme relative to the historical weekly return distribution before a
daily fade setup is allowed to fire. Hard gate (explicit user choice
over a conviction-only dampener).

Reuses 17_trade_planner.quantile_extreme_signal() directly (return-vs-
return-quantile comparison) rather than re-deriving the same comparison
in price-space -- an earlier draft of _weekly_fade_confirmed() did the
latter and hit the exact anchor-trap bug quantile_extreme_signal's own
docstring already documents (see 30_live_executor.py's own 2026-09-14
comment on this function for the full story). These tests build daily
price paths whose LAST week is engineered to be an extreme move against
an otherwise tight history -- same construction pattern
tests/test_trade_planner.py already uses for quantile_extreme_signal
itself.

No live network -- data_loader.fetch_ohlcv is monkeypatched throughout.
"""
import importlib

import numpy as np
import pandas as pd
import pytest

live_executor = importlib.import_module("30_live_executor")
import data_loader as dl


def _daily_df_with_final_week_jump(n_weeks=60, final_week_log_return=0.0, seed=11):
    """n_weeks of tight (~1%/day) random-walk daily closes, then the
    LAST 7 days are overwritten with a smooth path landing on exactly
    `final_week_log_return` total log-return for that final week --
    engineering the LAST weekly bar to be extreme (or not) against an
    otherwise calm history, same idea as test_trade_planner.py's own
    quantile_extreme_signal tests."""
    rng = np.random.default_rng(seed)
    n = n_weeks * 7
    daily_returns = rng.normal(0.0, 0.01, n)
    closes = 100.0 * np.exp(np.cumsum(daily_returns))
    # Overwrite the final week: smooth ramp from the pre-final-week close
    # to a price implying exactly final_week_log_return over that week.
    pre_final_close = closes[-8]
    final_week_closes = pre_final_close * np.exp(
        np.linspace(0, final_week_log_return, 7))
    closes[-7:] = final_week_closes
    idx = pd.date_range("2025-01-01", periods=n, freq="D")
    df = pd.DataFrame({"close": closes}, index=idx)
    df["log_return"] = np.log(df["close"]).diff()
    return df


@pytest.fixture(autouse=True)
def _isolate(monkeypatch):
    monkeypatch.setattr(dl, "SYMBOLS", {"BTC": "BTC/USDC:USDC"})
    monkeypatch.setattr(dl, "COMMON_SYMBOLS", {})
    monkeypatch.setattr(dl, "fetch_ohlcv", lambda symbol, period_days=400: _daily_df_with_final_week_jump())


# ============================================================
# _weekly_fade_confirmed -- fail-open paths
# ============================================================

def test_unmapped_ticker_fails_open_true(monkeypatch):
    monkeypatch.setattr(dl, "SYMBOLS", {})
    monkeypatch.setattr(dl, "COMMON_SYMBOLS", {})
    assert live_executor._weekly_fade_confirmed("NOPE", "high") is True


def test_insufficient_daily_history_fails_open_true(monkeypatch):
    monkeypatch.setattr(dl, "fetch_ohlcv",
                        lambda symbol, period_days=400: _daily_df_with_final_week_jump(n_weeks=5))
    assert live_executor._weekly_fade_confirmed("BTC", "high") is True


def test_fetch_exception_fails_open_true(monkeypatch):
    def _raise(symbol, period_days=400):
        raise RuntimeError("network down")
    monkeypatch.setattr(dl, "fetch_ohlcv", _raise)
    assert live_executor._weekly_fade_confirmed("BTC", "high") is True


# ============================================================
# _weekly_fade_confirmed -- real confirmation logic (return-based, not
# price-anchored -- this is the whole point of the fix)
# ============================================================

def test_high_side_confirms_after_an_extreme_up_week(monkeypatch):
    # Final week itself moved +40% log-return -- an extreme UP week
    # against an otherwise ~1%/day-vol history.
    monkeypatch.setattr(dl, "fetch_ohlcv",
                        lambda symbol, period_days=400: _daily_df_with_final_week_jump(final_week_log_return=0.40))
    assert live_executor._weekly_fade_confirmed("BTC", "high") is True


def test_high_side_rejects_a_quiet_week(monkeypatch):
    monkeypatch.setattr(dl, "fetch_ohlcv",
                        lambda symbol, period_days=400: _daily_df_with_final_week_jump(final_week_log_return=0.001))
    assert live_executor._weekly_fade_confirmed("BTC", "high") is False


def test_low_side_confirms_after_an_extreme_down_week(monkeypatch):
    monkeypatch.setattr(dl, "fetch_ohlcv",
                        lambda symbol, period_days=400: _daily_df_with_final_week_jump(final_week_log_return=-0.40))
    assert live_executor._weekly_fade_confirmed("BTC", "low") is True


def test_low_side_rejects_a_quiet_week(monkeypatch):
    monkeypatch.setattr(dl, "fetch_ohlcv",
                        lambda symbol, period_days=400: _daily_df_with_final_week_jump(final_week_log_return=-0.001))
    assert live_executor._weekly_fade_confirmed("BTC", "low") is False


def test_high_side_does_not_confirm_on_an_extreme_move_in_the_wrong_direction(monkeypatch):
    # An extreme move in the WRONG direction must not accidentally confirm
    # the opposite side -- exercises the "SHORT" vs "LONG" direction match,
    # not just "was ANY extreme move detected."
    monkeypatch.setattr(dl, "fetch_ohlcv",
                        lambda symbol, period_days=400: _daily_df_with_final_week_jump(final_week_log_return=-0.40))
    assert live_executor._weekly_fade_confirmed("BTC", "high") is False


def test_low_side_does_not_confirm_on_an_extreme_move_in_the_wrong_direction(monkeypatch):
    monkeypatch.setattr(dl, "fetch_ohlcv",
                        lambda symbol, period_days=400: _daily_df_with_final_week_jump(final_week_log_return=0.40))
    assert live_executor._weekly_fade_confirmed("BTC", "low") is False


def test_return_type_is_a_plain_python_bool(monkeypatch):
    # Regression: an earlier draft returned numpy bool_ (from a raw
    # price >= target comparison), which fails `is True`/`is False`
    # identity checks a caller might reasonably rely on.
    monkeypatch.setattr(dl, "fetch_ohlcv",
                        lambda symbol, period_days=400: _daily_df_with_final_week_jump(final_week_log_return=0.40))
    result = live_executor._weekly_fade_confirmed("BTC", "high")
    assert type(result) is bool


# ============================================================
# Integration: the structure-fade branches actually enforce this
# ============================================================

def _scan_row(price=100.0, cv=0.02, trend="NEUTRAL", explosion_score=0.0,
             exhaustion_score=0.0, rsi=50.0, funding_fuel_pctile=0.0,
             crowded_long_pctile=0.0, breakout_zscore=0.0):
    return {"price": price, "cv": cv, "trend": trend, "explosion_score": explosion_score,
            "exhaustion_score": exhaustion_score, "rsi": rsi,
            "funding_fuel_pctile": funding_fuel_pctile, "crowded_long_pctile": crowded_long_pctile,
            "breakout_zscore": breakout_zscore}


def _scan_df(row):
    return pd.DataFrame([row], index=["FAKE"])


@pytest.fixture
def _fade_long_setup(monkeypatch):
    """A clean structure-fade-LONG scenario, same shape as
    test_compression_event_veto.py's own fixture -- price near real
    support, day RSI oversold, no active macro event (isolates THIS
    gate specifically from the separate compression+event one)."""
    swing_row = _scan_row(price=100.0, trend="NEUTRAL")
    day_row = _scan_row(price=100.0, trend="NEUTRAL", rsi=30.0)
    monkeypatch.setattr(live_executor._r27, "scan_once",
                        lambda profile, plot=False: _scan_df(swing_row) if profile == "swing" else _scan_df(day_row))
    monkeypatch.setattr(live_executor.daily_structure, "get_daily_structure",
                        lambda ticker, price=None: {
                            "resistance": None, "resistance_dist_pct": None, "resistance_touches": 0,
                            "support": 98.0, "support_dist_pct": 0.02, "support_touches": 2,
                            "lookback_days": 90})
    monkeypatch.setattr(live_executor.macro_events, "get_event_risk",
                        lambda ticker: {"active": False, "score_bump": 0.0,
                                        "conviction_mult": 1.0, "reason": ""})
    # 2026-09-22: generate_momentum_signals() now also calls majors_breakout.
    # scan_daily_breakout() (full-universe daily breakout, see that module's
    # own docstring) alongside the pre-existing scan_majors_breakout() --
    # both hit real network otherwise ("FAKE" isn't a real symbol so they'd
    # just fail/return nothing, same as scan_majors_breakout() already did
    # unmocked here, but this keeps the "no live network" contract literal
    # rather than accidental).
    monkeypatch.setattr(live_executor.majors_breakout, "scan_majors_breakout", lambda: [])
    monkeypatch.setattr(live_executor.majors_breakout, "scan_daily_breakout", lambda tickers: [])
    # 2026-09-30: same reasoning, now also for ma_cross_screener.scan_ma_cross().
    monkeypatch.setattr(live_executor.ma_cross_screener, "scan_ma_cross", lambda tickers: [])


def _has_structure_fade_long(plans):
    return any(p["ticker"] == "FAKE" and p["direction"] == "LONG"
              and p.get("signal_type") == "structure_fade" for p in plans)


def test_fade_fires_when_weekly_confirms(_fade_long_setup, monkeypatch):
    monkeypatch.setattr(live_executor, "_weekly_fade_confirmed", lambda ticker, side: True)
    plans, _ = live_executor.generate_momentum_signals()
    assert _has_structure_fade_long(plans)


def test_fade_blocked_when_weekly_does_not_confirm(_fade_long_setup, monkeypatch):
    monkeypatch.setattr(live_executor, "_weekly_fade_confirmed", lambda ticker, side: False)
    plans, _ = live_executor.generate_momentum_signals()
    assert not _has_structure_fade_long(plans)


def test_fade_long_checks_the_low_side(_fade_long_setup, monkeypatch):
    calls = []
    monkeypatch.setattr(live_executor, "_weekly_fade_confirmed",
                        lambda ticker, side: calls.append(side) or True)
    live_executor.generate_momentum_signals()
    assert "low" in calls   # LONG fade (at support) must check the LOW side
