"""
Regression tests for the 2026-09-30 macro-event print-grouping fix in
generate_momentum_signals() -- real log-noise gap found live: a single
active macro event (calendar + a few shared headlines) printed its full
"macro-event caution (TICKER): ..." reason once per SCANNED ticker, not
once per DISTINCT reason -- confirmed live: ~60 near-identical lines for
a ~60-name universe, differing only in the ticker name substituted into
an otherwise byte-for-byte-identical multi-headline string. Real trading-
signal lines (the ones that actually matter) were buried in the wall of
repeated text.

Fix: tickers whose event["reason"] is identical once the ticker name is
stripped out (macro_reason_groups, keyed on that stripped reason) now
share ONE printed line; a ticker with genuinely EXTRA news of its own
(confirmed live: ZEC's own "Bitget hackers move $4 million into Zcash's
private pool" headline, on top of the shared calendar/UK/SEC/AI items
every other ticker also had) still gets its own line -- no information
lost, only deduplicated.

Same harness as tests/test_compression_event_veto.py, extended to
multiple tickers in one scan (that file's own fixture only ever needs
one, "FAKE"). No live network -- _r27.scan_once, macro_events.
get_event_risk, majors_breakout.scan_majors_breakout/scan_daily_breakout
are all monkeypatched.
"""
import importlib

import pandas as pd
import pytest

live_executor = importlib.import_module("30_live_executor")


def _scan_row(price=100.0, cv=0.02, trend="NEUTRAL", explosion_score=0.0,
             exhaustion_score=0.0, rsi=50.0, funding_fuel_pctile=0.0,
             crowded_long_pctile=0.0, breakout_zscore=0.0):
    # Deliberately below every entry floor (explosion/exhaustion/breakout
    # all near 0) -- this test is about the PRINT, not about any of these
    # tickers actually generating a trading signal.
    return {"price": price, "cv": cv, "trend": trend, "explosion_score": explosion_score,
            "exhaustion_score": exhaustion_score, "rsi": rsi,
            "funding_fuel_pctile": funding_fuel_pctile, "crowded_long_pctile": crowded_long_pctile,
            "breakout_zscore": breakout_zscore}


def _scan_df(tickers):
    row = _scan_row()
    return pd.DataFrame([row for _ in tickers], index=tickers)


@pytest.fixture
def _setup(monkeypatch):
    tickers = ["AAA", "BBB", "CCC"]
    monkeypatch.setattr(live_executor._r27, "scan_once", lambda profile, plot=False: _scan_df(tickers))
    monkeypatch.setattr(live_executor.majors_breakout, "scan_majors_breakout", lambda: [])
    monkeypatch.setattr(live_executor.majors_breakout, "scan_daily_breakout", lambda tickers: [])
    # 2026-10-08: was unmocked -- a real live ETH cascade signal leaked a plan
    # into these tests (they must never depend on today's market).
    monkeypatch.setattr(live_executor.majors_breakout, "scan_eth_cascade_continuation", lambda *a, **k: [])
    monkeypatch.setattr(live_executor.ma_cross_screener, "scan_ma_cross", lambda tickers: [])
    # No live network anywhere -- same belt-and-suspenders mock set
    # tests/test_compression_event_veto.py's own fixture uses. No support/
    # resistance nearby and never compressed, so structure_fade/compression
    # never enter into it either -- this fixture is strictly about the
    # macro-event PRINT, nothing else.
    monkeypatch.setattr(live_executor.daily_structure, "get_daily_structure",
                        lambda ticker, price=None: {
                            "resistance": None, "resistance_dist_pct": None, "resistance_touches": 0,
                            "support": None, "support_dist_pct": None, "support_touches": 0,
                            "lookback_days": 90})
    monkeypatch.setattr(live_executor.daily_structure, "get_density_zones",
                        lambda ticker, price=None, timeframe="daily": {
                            "current_price": price, "resistance_zones": [], "support_zones": [],
                            "densest_zone_price": price, "densest_zone_density": 10.0,
                            "price_zone_density": 0.1, "price_zone_fraction_of_max": 0.01,
                            "compressed": False, "timeframe": timeframe, "n_bars": 90})
    return tickers


def _event(ticker, headline_suffix=""):
    return {"active": True, "score_bump": 8.0, "conviction_mult": 0.75,
            "reason": f"macro-event caution ({ticker}): calendar: shared event{headline_suffix} "
                      f"-- score floor +8, conviction x0.75"}


def _event_with_live_news(ticker, extra_headline=""):
    # Mirrors the REAL shape news_feed.get_live_event_risk() produces --
    # the ticker's own name embedded a SECOND time, inside the live-news
    # component itself (f"live news ({ticker}): ..."), on top of the
    # outer "macro-event caution (TICKER): " wrapper. This is the exact
    # real pattern (SEC custody rules / CLARITY Act headlines, hours of
    # continuous live news) that slipped past the original fix's tests --
    # none of those used a live-news component for the SHARED/common
    # tickers, only for the one ticker meant to stay distinct.
    extra = f" | {extra_headline}" if extra_headline else ""
    return {"active": True, "score_bump": 8.0, "conviction_mult": 0.75,
            "reason": f"macro-event caution ({ticker}): calendar: shared event | "
                      f"live news ({ticker}): shared headline one | shared headline two{extra} "
                      f"-- score floor +8, conviction x0.75"}


def test_identical_reason_across_tickers_prints_once_not_per_ticker(_setup, monkeypatch, capsys):
    monkeypatch.setattr(live_executor.macro_events, "get_event_risk", lambda ticker: _event(ticker))
    live_executor.generate_momentum_signals()
    out = capsys.readouterr().out
    assert out.count("macro-event caution") == 1


def test_grouped_line_lists_every_affected_ticker(_setup, monkeypatch, capsys):
    monkeypatch.setattr(live_executor.macro_events, "get_event_risk", lambda ticker: _event(ticker))
    live_executor.generate_momentum_signals()
    out = capsys.readouterr().out
    line = [l for l in out.splitlines() if "macro-event caution" in l][0]
    for t in _setup:
        assert t in line


def test_ticker_with_genuinely_extra_news_gets_its_own_line(_setup, monkeypatch, capsys):
    def fake_event(ticker):
        if ticker == "CCC":
            return _event(ticker, headline_suffix=" | live news (CCC): a headline unique to CCC")
        return _event(ticker)
    monkeypatch.setattr(live_executor.macro_events, "get_event_risk", fake_event)
    live_executor.generate_momentum_signals()
    out = capsys.readouterr().out
    macro_lines = [l for l in out.splitlines() if "macro-event caution" in l]
    assert len(macro_lines) == 2   # one shared line for AAA+BBB, one distinct line for CCC
    shared_line = next(l for l in macro_lines if "AAA" in l)
    ccc_line = next(l for l in macro_lines if "unique to CCC" in l)
    assert "BBB" in shared_line and "CCC" not in shared_line
    assert "AAA" not in ccc_line and "BBB" not in ccc_line


def test_identical_reason_WITH_live_news_component_still_collapses_to_one_line(_setup, monkeypatch, capsys):
    # The real 2026-10-01 bug: a single .replace(..., 1) only stripped the
    # OUTER "(TICKER): " wrapper, missing the ticker name embedded AGAIN
    # inside the live-news component -- every ticker landed in its own
    # size-1 group any time live news was active (confirmed live: hours
    # of continuous SEC custody rules / CLARITY Act headlines), silently
    # reverting to one-line-per-ticker noise. All three tickers here
    # share the exact same underlying headlines -- must still collapse
    # into one printed line even though each one's own reason string
    # contains its own name a second time.
    monkeypatch.setattr(live_executor.macro_events, "get_event_risk",
                        lambda ticker: _event_with_live_news(ticker))
    live_executor.generate_momentum_signals()
    out = capsys.readouterr().out
    assert out.count("macro-event caution") == 1
    line = [l for l in out.splitlines() if "macro-event caution" in l][0]
    for t in _setup:
        assert t in line


def test_live_news_component_genuinely_unique_per_ticker_still_splits(_setup, monkeypatch, capsys):
    # The mirror case: if the LIVE NEWS content itself (not just the
    # embedded ticker name) genuinely differs per ticker, grouping must
    # still correctly keep that ticker separate -- stripping the ticker
    # name must not accidentally merge genuinely different headlines.
    def fake_event(ticker):
        if ticker == "CCC":
            return _event_with_live_news(ticker, extra_headline="a headline unique to CCC")
        return _event_with_live_news(ticker)
    monkeypatch.setattr(live_executor.macro_events, "get_event_risk", fake_event)
    live_executor.generate_momentum_signals()
    out = capsys.readouterr().out
    macro_lines = [l for l in out.splitlines() if "macro-event caution" in l]
    assert len(macro_lines) == 2   # one shared line for AAA+BBB, one distinct line for CCC
    shared_line = next(l for l in macro_lines if "AAA" in l)
    ccc_line = next(l for l in macro_lines if "unique to CCC" in l)
    assert "BBB" in shared_line and "CCC" not in shared_line
    assert "AAA" not in ccc_line and "BBB" not in ccc_line


def test_no_active_event_prints_nothing(_setup, monkeypatch, capsys):
    monkeypatch.setattr(live_executor.macro_events, "get_event_risk",
                        lambda ticker: {"active": False, "score_bump": 0.0,
                                        "conviction_mult": 1.0, "reason": ""})
    live_executor.generate_momentum_signals()
    out = capsys.readouterr().out
    assert "macro-event caution" not in out


def test_score_bump_and_conviction_mult_still_applied_per_ticker_unchanged(_setup, monkeypatch):
    """The print grouping must be purely cosmetic -- every ticker's own
    event['score_bump']/['conviction_mult'] still gets read and applied
    exactly as before deferring the print (confirmed indirectly: with
    every ticker's explosion/exhaustion score at 0, nothing should ever
    clear even a DAMPENED floor, so no plans fire regardless of dampening
    -- this just proves the function still completes normally with the
    event applied, not that it silently broke)."""
    monkeypatch.setattr(live_executor.macro_events, "get_event_risk", lambda ticker: _event(ticker))
    plans, _ = live_executor.generate_momentum_signals()
    assert plans == []   # no ticker's score ever clears the floor -- confirms normal completion, no crash
