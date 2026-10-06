"""
Tests for the compression + live-macro-event veto on momentum's
structure-fade entries (2026-09-14, explicit user request: "we will be
using these so Aug 18 doesn't happen again" -- see daily_structure.py's
"Density-distribution compression zones" section for the full incident
and validation).

Deliberately narrow: the validated finding was compression AND an
active macro event together (compression alone showed ~zero
correlation with subsequent move size across 24 assets x 5 historical
dates) -- these tests confirm the veto only fires on BOTH conditions,
not either alone, and only for the structure-fade branches it's scoped
to (the literal "open shorts/longs at support/resistance" feature).

No live network -- _r27.scan_once, macro_events.get_event_risk,
daily_structure.get_daily_structure, and daily_structure.get_density_
zones are all monkeypatched.
"""
import importlib

import pandas as pd
import pytest

live_executor = importlib.import_module("30_live_executor")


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
def _base_setup(monkeypatch):
    """Sets up a clean structure-fade-LONG scenario: price near a real
    support level, day RSI oversold, trend not bearish, EXPLOSIVE/
    EXHAUSTION scores both far below their floor (so only the fade branch
    is even in play) -- everything needed for the fade to fire UNLESS the
    new veto blocks it."""
    swing_row = _scan_row(price=100.0, trend="NEUTRAL")
    day_row = _scan_row(price=100.0, trend="NEUTRAL", rsi=30.0)   # <= MOMENTUM_STRUCTURE_FADE_RSI_OVERSOLD (40)
    monkeypatch.setattr(live_executor._r27, "scan_once",
                        lambda profile, plot=False: _scan_df(swing_row) if profile == "swing" else _scan_df(day_row))
    monkeypatch.setattr(live_executor.daily_structure, "get_daily_structure",
                        lambda ticker, price=None: {
                            "resistance": None, "resistance_dist_pct": None, "resistance_touches": 0,
                            "support": 98.0, "support_dist_pct": 0.02, "support_touches": 2,
                            "lookback_days": 90})
    # 2026-09-22: generate_momentum_signals() now also calls majors_breakout.
    # scan_daily_breakout() (full-universe daily breakout, see that module's
    # own docstring) alongside the pre-existing scan_majors_breakout() --
    # both hit real network otherwise ("FAKE" isn't a real symbol so they'd
    # just fail/return nothing, same as scan_majors_breakout() already did
    # unmocked here, but this keeps this file's own "No live network"
    # docstring claim literal rather than accidental).
    monkeypatch.setattr(live_executor.majors_breakout, "scan_majors_breakout", lambda: [])
    monkeypatch.setattr(live_executor.majors_breakout, "scan_daily_breakout", lambda tickers: [])
    # 2026-09-30: same reasoning, now also for ma_cross_screener.scan_ma_cross().
    monkeypatch.setattr(live_executor.ma_cross_screener, "scan_ma_cross", lambda tickers: [])


def _set_event(monkeypatch, active, reason="test event"):
    monkeypatch.setattr(live_executor.macro_events, "get_event_risk",
                        lambda ticker: {"active": active, "score_bump": 0.0,
                                        "conviction_mult": 1.0, "reason": reason})


def _set_compressed(monkeypatch, compressed, fraction=0.9):
    monkeypatch.setattr(live_executor.daily_structure, "get_density_zones",
                        lambda ticker, price=None, timeframe="daily": {
                            "current_price": price, "resistance_zones": [], "support_zones": [],
                            "densest_zone_price": price, "densest_zone_density": 10.0,
                            "price_zone_density": 9.0 if compressed else 0.1,
                            "price_zone_fraction_of_max": fraction if compressed else 0.01,
                            "compressed": compressed, "timeframe": timeframe, "n_bars": 90})


def _has_structure_fade_long(plans):
    return any(p["ticker"] == "FAKE" and p["direction"] == "LONG"
              and p.get("signal_type") == "structure_fade" for p in plans)


def test_fade_fires_normally_with_no_event_and_no_compression(_base_setup, monkeypatch):
    _set_event(monkeypatch, active=False)
    plans, _ = live_executor.generate_momentum_signals()
    assert _has_structure_fade_long(plans)


def test_fade_suppressed_when_both_event_active_and_compressed(_base_setup, monkeypatch):
    _set_event(monkeypatch, active=True, reason="FOMC meeting")
    _set_compressed(monkeypatch, compressed=True)
    plans, _ = live_executor.generate_momentum_signals()
    assert not _has_structure_fade_long(plans)


def test_fade_still_fires_when_compressed_but_no_event(_base_setup, monkeypatch):
    # The core validated finding: compression ALONE is not enough.
    _set_event(monkeypatch, active=False)
    _set_compressed(monkeypatch, compressed=True)
    plans, _ = live_executor.generate_momentum_signals()
    assert _has_structure_fade_long(plans)


def test_fade_still_fires_when_event_active_but_not_compressed(_base_setup, monkeypatch):
    _set_event(monkeypatch, active=True, reason="FOMC meeting")
    _set_compressed(monkeypatch, compressed=False)
    plans, _ = live_executor.generate_momentum_signals()
    assert _has_structure_fade_long(plans)


def test_density_zones_never_called_when_no_event_active(_base_setup, monkeypatch):
    # Cost/latency guard -- the extra density computation should only ever
    # run when there's actually an active event to pair it with.
    calls = []
    monkeypatch.setattr(live_executor.daily_structure, "get_density_zones",
                        lambda ticker, price=None, timeframe="daily": calls.append(ticker) or {
                            "compressed": False, "price_zone_fraction_of_max": 0.0})
    _set_event(monkeypatch, active=False)
    live_executor.generate_momentum_signals()
    assert calls == []
