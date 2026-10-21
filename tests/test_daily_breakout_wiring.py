"""
Tests for the daily-breakout wiring block in generate_momentum_signals()
(30_live_executor.py, 2026-09-22) -- majors_breakout.scan_daily_breakout()
candidates get the SAME collision/trend/chase-RSI/macro-dampener treatment
as the existing BTC/ETH majors-breakout block right above it. See
majors_breakout.py's own docstring for the real incident this closes.

Same harness/pattern as tests/test_compression_event_veto.py: _r27.scan_once
and macro_events.get_event_risk are monkeypatched; majors_breakout.
scan_daily_breakout is monkeypatched directly (this suite's own contract,
not the real network scan) so these tests are about the CALLER's veto
logic, not the scan itself (see tests/test_daily_breakout.py for that).
No live network.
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


def _scan_df(row, ticker="FAKE"):
    return pd.DataFrame([row], index=[ticker])


def _daily_candidate(ticker="FAKE", direction="LONG", entry=100.0):
    sign = 1 if direction == "LONG" else -1
    return {"ticker": ticker, "direction": direction, "entry": entry,
            "sl1": entry * (1 - 0.03 * sign), "tp1": entry * (1 + 0.05 * sign),
            "conviction": 0.65, "swing_score": None, "day_score": None,
            "signal_type": "daily_breakout", "breakout_zscore": 3.0, "breakout_vol_z": 2.0}


@pytest.fixture
def _neutral_setup(monkeypatch):
    """Neutral trend, mid RSI on both timeframes, no macro event, no
    structure-fade/majors-breakout/exhaustion signal in play -- isolates
    the daily-breakout block's own veto logic specifically."""
    row = _scan_row(price=100.0, trend="NEUTRAL", rsi=50.0)
    monkeypatch.setattr(live_executor._r27, "scan_once",
                        lambda profile, plot=False: _scan_df(row))
    monkeypatch.setattr(live_executor.daily_structure, "get_daily_structure",
                        lambda ticker, price=None: {
                            "resistance": None, "resistance_dist_pct": None, "resistance_touches": 0,
                            "support": None, "support_dist_pct": None, "support_touches": 0,
                            "lookback_days": 90})
    monkeypatch.setattr(live_executor.macro_events, "get_event_risk",
                        lambda ticker: {"active": False, "score_bump": 0.0,
                                        "conviction_mult": 1.0, "reason": ""})
    monkeypatch.setattr(live_executor.majors_breakout, "scan_majors_breakout", lambda: [])
    # 2026-09-30: generate_momentum_signals() now also calls ma_cross_screener.
    # scan_ma_cross() (see that module's own docstring) -- same "no live
    # network in this test file" contract as scan_majors_breakout/
    # scan_daily_breakout above.
    monkeypatch.setattr(live_executor.ma_cross_screener, "scan_ma_cross", lambda tickers: [])


def _has_daily_breakout(plans, ticker="FAKE", direction="LONG"):
    return any(p["ticker"] == ticker and p["direction"] == direction
              and p.get("signal_type") == "daily_breakout" for p in plans)


def test_qualifying_long_candidate_fires(_neutral_setup, monkeypatch):
    monkeypatch.setattr(live_executor.majors_breakout, "scan_daily_breakout",
                        lambda tickers: [_daily_candidate(direction="LONG")])
    plans, _ = live_executor.generate_momentum_signals()
    assert _has_daily_breakout(plans, direction="LONG")


def test_qualifying_short_candidate_fires(_neutral_setup, monkeypatch):
    monkeypatch.setattr(live_executor.majors_breakout, "scan_daily_breakout",
                        lambda tickers: [_daily_candidate(direction="SHORT")])
    plans, _ = live_executor.generate_momentum_signals()
    assert _has_daily_breakout(plans, direction="SHORT")


def test_ticker_not_in_scanned_universe_is_dropped(_neutral_setup, monkeypatch):
    """scan_daily_breakout can return a candidate for a ticker this
    cycle's screener didn't itself scan (different liquidity floor, e.g.)
    -- must never be plan-able without fresh trend/RSI context for it."""
    monkeypatch.setattr(live_executor.majors_breakout, "scan_daily_breakout",
                        lambda tickers: [_daily_candidate(ticker="NOTSCANNED")])
    plans, _ = live_executor.generate_momentum_signals()
    assert not any(p["ticker"] == "NOTSCANNED" for p in plans)


def test_never_overrides_an_existing_plan_for_the_same_coin(monkeypatch):
    """FAKE already has a structure-fade plan from the normal path this
    cycle -- the daily-breakout candidate for the SAME coin must be
    dropped, never a second competing plan."""
    swing_row = _scan_row(price=100.0, trend="NEUTRAL")
    day_row = _scan_row(price=100.0, trend="NEUTRAL", rsi=30.0)   # <= oversold floor -> fires structure-fade LONG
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
    monkeypatch.setattr(live_executor.majors_breakout, "scan_majors_breakout", lambda: [])
    monkeypatch.setattr(live_executor.majors_breakout, "scan_daily_breakout",
                        lambda tickers: [_daily_candidate(direction="SHORT")])   # conflicting direction
    monkeypatch.setattr(live_executor.ma_cross_screener, "scan_ma_cross", lambda tickers: [])
    plans, _ = live_executor.generate_momentum_signals()
    fake_plans = [p for p in plans if p["ticker"] == "FAKE"]
    assert len(fake_plans) == 1
    assert fake_plans[0]["signal_type"] == "structure_fade"


def test_bearish_trend_vetoes_long(_neutral_setup, monkeypatch):
    row = _scan_row(price=100.0, trend="BEARISH", rsi=50.0)
    monkeypatch.setattr(live_executor._r27, "scan_once", lambda profile, plot=False: _scan_df(row))
    monkeypatch.setattr(live_executor.majors_breakout, "scan_daily_breakout",
                        lambda tickers: [_daily_candidate(direction="LONG")])
    plans, _ = live_executor.generate_momentum_signals()
    assert not _has_daily_breakout(plans, direction="LONG")


def test_bullish_trend_vetoes_short(_neutral_setup, monkeypatch):
    row = _scan_row(price=100.0, trend="BULLISH", rsi=50.0)
    monkeypatch.setattr(live_executor._r27, "scan_once", lambda profile, plot=False: _scan_df(row))
    monkeypatch.setattr(live_executor.majors_breakout, "scan_daily_breakout",
                        lambda tickers: [_daily_candidate(direction="SHORT")])
    plans, _ = live_executor.generate_momentum_signals()
    assert not _has_daily_breakout(plans, direction="SHORT")


def test_chasing_long_rsi_vetoes_long(_neutral_setup, monkeypatch):
    row = _scan_row(price=100.0, trend="NEUTRAL",
                    rsi=live_executor.MOMENTUM_CHASE_RSI_MAX)   # right at the ceiling
    monkeypatch.setattr(live_executor._r27, "scan_once", lambda profile, plot=False: _scan_df(row))
    monkeypatch.setattr(live_executor.majors_breakout, "scan_daily_breakout",
                        lambda tickers: [_daily_candidate(direction="LONG")])
    plans, _ = live_executor.generate_momentum_signals()
    assert not _has_daily_breakout(plans, direction="LONG")


def test_chasing_short_rsi_vetoes_short(_neutral_setup, monkeypatch):
    row = _scan_row(price=100.0, trend="NEUTRAL",
                    rsi=live_executor.MOMENTUM_CHASE_RSI_MIN)   # right at the floor
    monkeypatch.setattr(live_executor._r27, "scan_once", lambda profile, plot=False: _scan_df(row))
    monkeypatch.setattr(live_executor.majors_breakout, "scan_daily_breakout",
                        lambda tickers: [_daily_candidate(direction="SHORT")])
    plans, _ = live_executor.generate_momentum_signals()
    assert not _has_daily_breakout(plans, direction="SHORT")


def test_macro_event_dampens_conviction_but_does_not_block(_neutral_setup, monkeypatch):
    monkeypatch.setattr(live_executor.macro_events, "get_event_risk",
                        lambda ticker: {"active": True, "score_bump": 0.0,
                                        "conviction_mult": 0.5, "reason": "FOMC"})
    monkeypatch.setattr(live_executor.majors_breakout, "scan_daily_breakout",
                        lambda tickers: [_daily_candidate(direction="LONG")])
    plans, _ = live_executor.generate_momentum_signals()
    matches = [p for p in plans if p["ticker"] == "FAKE" and p.get("signal_type") == "daily_breakout"]
    assert len(matches) == 1
    assert matches[0]["conviction"] == pytest.approx(0.65 * 0.5)


def test_no_candidates_is_a_clean_noop(_neutral_setup, monkeypatch):
    monkeypatch.setattr(live_executor.majors_breakout, "scan_daily_breakout", lambda tickers: [])
    plans, _ = live_executor.generate_momentum_signals()
    assert not any(p.get("signal_type") == "daily_breakout" for p in plans)


def test_universe_passed_to_scan_daily_breakout_matches_scanned_tickers(_neutral_setup, monkeypatch):
    seen = {}
    def fake_scan(tickers):
        seen.update(tickers)
        return []
    monkeypatch.setattr(live_executor.majors_breakout, "scan_daily_breakout", fake_scan)
    live_executor.generate_momentum_signals()
    assert seen == {"FAKE": "FAKE/USDC:USDC"}


def test_short_into_crowded_short_funding_is_vetoed(monkeypatch, _neutral_setup):
    # 2026-10-20: the squeeze guard force-closes a flat/losing short at this
    # same funding percentile -- W/BNB/JUP/WLFI were entered then closed ~1 min
    # later. The entry side now refuses it up front.
    row = _scan_row(price=100.0, trend="NEUTRAL", rsi=50.0,
                    funding_fuel_pctile=live_executor._r27.SQUEEZE_CROWDING_VETO_PCTILE + 0.02)
    monkeypatch.setattr(live_executor._r27, "scan_once", lambda profile, plot=False: _scan_df(row))
    monkeypatch.setattr(live_executor.majors_breakout, "scan_daily_breakout",
                        lambda tickers: [_daily_candidate(direction="SHORT")])
    plans, _ = live_executor.generate_momentum_signals()
    assert not _has_daily_breakout(plans, direction="SHORT")


def test_long_unaffected_by_crowded_short_funding(monkeypatch, _neutral_setup):
    row = _scan_row(price=100.0, trend="NEUTRAL", rsi=50.0,
                    funding_fuel_pctile=live_executor._r27.SQUEEZE_CROWDING_VETO_PCTILE + 0.02)
    monkeypatch.setattr(live_executor._r27, "scan_once", lambda profile, plot=False: _scan_df(row))
    monkeypatch.setattr(live_executor.majors_breakout, "scan_daily_breakout",
                        lambda tickers: [_daily_candidate(direction="LONG")])
    plans, _ = live_executor.generate_momentum_signals()
    assert _has_daily_breakout(plans, direction="LONG")
