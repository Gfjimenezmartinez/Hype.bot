"""
Unit tests for macro_events.py -- previously untested despite dampening
every entry's score/conviction on every ticker, every day within a known
event window (FOMC/CPI/PPI/CLARITY Act/etc). Covers the calendar-window
math, the calendar+live-news merge rule ("more conservative of the two"),
the DAMPENER_STRENGTH_OVERRIDE knob, and the 2026-09-11 UTC-vs-local
timezone fix specifically (a real incident: a naive local-time default
stretched a 1h cooldown into ~8h on this machine's UTC-7 clock).
"""
from datetime import datetime, timezone

import pytest

import macro_events as me


@pytest.fixture(autouse=True)
def _reset_dampener_strength():
    """DAMPENER_STRENGTH_OVERRIDE is module-level mutable state -- reset
    it around every test so one test's set_dampener_strength() call can
    never leak into the next (this module itself only ever mutates it via
    set_dampener_strength(), so this is the one place to guard)."""
    me.set_dampener_strength(None)
    yield
    me.set_dampener_strength(None)


def _dt(s):
    return datetime.strptime(s, "%Y-%m-%d")


# ---- calendar window math ----

def test_inactive_well_outside_any_window():
    result = me.get_event_risk("BTC", as_of=_dt("2026-05-01"), include_live=False)
    assert result["active"] is False
    assert result["score_bump"] == 0.0
    assert result["conviction_mult"] == 1.0
    assert result["reason"] == ""
    assert result["events"] == []


def test_active_on_the_fomc_date_itself():
    # 2026-01-27/28 FOMC, window_days_before=1 -- active from 2026-01-26 through 2026-01-28.
    result = me.get_event_risk("BTC", as_of=_dt("2026-01-27"), include_live=False)
    assert result["active"] is True
    assert result["score_bump"] == me.SCORE_BUMP
    assert result["conviction_mult"] == me.CONVICTION_MULT
    assert "FOMC meeting" in result["reason"]
    assert f"score floor +{me.SCORE_BUMP:.0f}" in result["reason"]
    assert f"conviction x{me.CONVICTION_MULT:.2f}" in result["reason"]


def test_active_the_day_before_via_window_days_before():
    result = me.get_event_risk("BTC", as_of=_dt("2026-01-26"), include_live=False)
    assert result["active"] is True
    assert "FOMC meeting" in result["reason"]


def test_inactive_two_days_before_fomc():
    result = me.get_event_risk("BTC", as_of=_dt("2026-01-25"), include_live=False)
    assert result["active"] is False


def test_active_through_end_date_of_a_multiday_event():
    # 2026-01-27 start, 2026-01-28 end_date -- both days must be active.
    result = me.get_event_risk("BTC", as_of=_dt("2026-01-28"), include_live=False)
    assert result["active"] is True
    result_after = me.get_event_risk("BTC", as_of=_dt("2026-01-29"), include_live=False)
    assert result_after["active"] is False


@pytest.mark.parametrize("ticker", ["BTC", "ETH", "SOL"])
@pytest.mark.parametrize("day", ["2026-11-03", "2026-11-04"])
def test_midterm_election_dampener_covers_market_and_overnight_window(ticker, day):
    result = me.get_event_risk(ticker, as_of=_dt(day), include_live=False)
    assert result["active"] is True
    assert result["score_bump"] == me.SCORE_BUMP
    assert result["conviction_mult"] == me.CONVICTION_MULT
    assert "U.S. midterm election (results/uncertainty)" in result["reason"]


def test_midterm_election_dampener_expires_after_overnight_window():
    result = me.get_event_risk("BTC", as_of=_dt("2026-11-05"), include_live=False)
    assert result["active"] is False


def test_scoped_event_only_applies_to_its_own_tickers():
    # HYPE token unlock (2026-09-06, window_days_before=3, scope=["HYPE"]).
    hype = me.get_event_risk("HYPE", as_of=_dt("2026-09-06"), include_live=False)
    btc = me.get_event_risk("BTC", as_of=_dt("2026-09-06"), include_live=False)
    assert hype["active"] is True
    assert "unlock" in hype["reason"]
    assert btc["active"] is False


def test_two_overlapping_calendar_entries_both_show_in_reason():
    # 2026-09-15/16 is a documented DOUBLE catalyst: FOMC + CLARITY Act
    # cloture vote land the same day -- both labels should appear.
    result = me.get_event_risk("BTC", as_of=_dt("2026-09-15"), include_live=False)
    assert result["active"] is True
    assert "FOMC meeting" in result["reason"]
    assert "CLARITY Act Senate cloture vote" in result["reason"]
    assert len(result["events"]) == 2


# ---- calendar + live-news merge ("more conservative of the two") ----

def test_live_news_alone_activates_even_with_no_calendar_event(monkeypatch):
    monkeypatch.setattr(me.news_feed, "get_live_event_risk", lambda ticker: {
        "active": True, "score_bump": 8.0, "conviction_mult": 0.75,
        "reason": "live news (BTC): some headline -- score floor +8, conviction x0.75",
        "headlines": [{"title": "some headline"}],
    })
    result = me.get_event_risk("BTC", as_of=_dt("2026-05-01"))   # no calendar event this date
    assert result["active"] is True
    assert result["score_bump"] == 8.0
    assert result["conviction_mult"] == 0.75
    assert "some headline" in result["reason"]


def test_merge_takes_max_score_bump_and_min_conviction_mult(monkeypatch):
    # Calendar alone (SCORE_BUMP=6.0, CONVICTION_MULT=0.80) active on the FOMC date;
    # live news reports a STRONGER bump (8.0) and WEAKER mult (0.70) simultaneously --
    # the merge must take the more conservative of each independently, not just
    # pick one source wholesale.
    monkeypatch.setattr(me.news_feed, "get_live_event_risk", lambda ticker: {
        "active": True, "score_bump": 8.0, "conviction_mult": 0.70,
        "reason": "live news (BTC): hawkish surprise -- score floor +8, conviction x0.70",
        "headlines": [],
    })
    result = me.get_event_risk("BTC", as_of=_dt("2026-01-27"))
    assert result["score_bump"] == 8.0        # max(6.0, 8.0)
    assert result["conviction_mult"] == 0.70  # min(0.80, 0.70)
    assert "calendar:" in result["reason"]
    assert "hawkish surprise" in result["reason"]


def test_merge_when_live_news_milder_than_calendar(monkeypatch):
    monkeypatch.setattr(me.news_feed, "get_live_event_risk", lambda ticker: {
        "active": True, "score_bump": 2.0, "conviction_mult": 0.95,
        "reason": "live news (BTC): minor headline -- score floor +2, conviction x0.95",
        "headlines": [],
    })
    result = me.get_event_risk("BTC", as_of=_dt("2026-01-27"))
    assert result["score_bump"] == me.SCORE_BUMP        # max(6.0, 2.0) -- calendar wins
    assert result["conviction_mult"] == me.CONVICTION_MULT   # min(0.80, 0.95) -- calendar wins


def test_include_live_false_never_calls_news_feed(monkeypatch):
    called = []
    monkeypatch.setattr(me.news_feed, "get_live_event_risk", lambda ticker: called.append(ticker) or {
        "active": True, "score_bump": 99.0, "conviction_mult": 0.01, "reason": "x", "headlines": []})
    result = me.get_event_risk("BTC", as_of=_dt("2026-01-27"), include_live=False)
    assert called == []   # news_feed never even invoked
    assert result["score_bump"] == me.SCORE_BUMP   # pure calendar number, not the live=99.0 it would've merged in


def test_news_feed_exception_is_caught_and_calendar_only_result_survives(monkeypatch):
    def _raise(ticker):
        raise RuntimeError("RSS feed down")
    monkeypatch.setattr(me.news_feed, "get_live_event_risk", _raise)
    result = me.get_event_risk("BTC", as_of=_dt("2026-01-27"))
    assert result["active"] is True   # calendar alone still activates
    assert result["score_bump"] == me.SCORE_BUMP
    assert result["conviction_mult"] == me.CONVICTION_MULT


# ---- DAMPENER_STRENGTH_OVERRIDE ----

def test_set_dampener_strength_zero_fully_defangs_magnitudes_but_keeps_reason():
    me.set_dampener_strength(0.0)
    result = me.get_event_risk("BTC", as_of=_dt("2026-01-27"), include_live=False)
    assert result["active"] is True   # still visible/reported
    assert result["score_bump"] == 0.0
    assert result["conviction_mult"] == 1.0
    assert "FOMC meeting" in result["reason"]   # caution still named in the log line


def test_set_dampener_strength_half_scales_halfway_between_full_and_off():
    me.set_dampener_strength(0.5)
    result = me.get_event_risk("BTC", as_of=_dt("2026-01-27"), include_live=False)
    assert result["score_bump"] == pytest.approx(me.SCORE_BUMP * 0.5)
    assert result["conviction_mult"] == pytest.approx(1.0 - (1.0 - me.CONVICTION_MULT) * 0.5)


def test_set_dampener_strength_none_restores_full_strength():
    me.set_dampener_strength(0.0)
    me.set_dampener_strength(None)
    result = me.get_event_risk("BTC", as_of=_dt("2026-01-27"), include_live=False)
    assert result["score_bump"] == me.SCORE_BUMP
    assert result["conviction_mult"] == me.CONVICTION_MULT


@pytest.mark.parametrize("raw,expected", [(-5.0, 0.0), (5.0, 1.0), (0.3, 0.3)])
def test_set_dampener_strength_clamps_to_0_1(raw, expected):
    me.set_dampener_strength(raw)
    assert me.DAMPENER_STRENGTH_OVERRIDE == pytest.approx(expected)


# ---- as_of=None UTC default (2026-09-11 timezone bug regression) ----

def test_as_of_none_uses_utc_now_not_local_time(monkeypatch):
    """
    Regression test for the documented 2026-09-11 fix: as_of=None used to
    default to naive LOCAL time compared against UTC calendar dates. Pins
    a fake "now" exactly on a real calendar date (2026-01-27, FOMC) via
    UTC and confirms the calendar activates -- proving the default path
    resolves through datetime.now(timezone.utc), not a naive local clock.
    """
    class _FakeDateTime(datetime):
        @classmethod
        def now(cls, tz=None):
            assert tz is timezone.utc, "get_event_risk's as_of=None default must call datetime.now(timezone.utc)"
            return cls(2026, 1, 27, 23, 0, 0, tzinfo=timezone.utc)

    monkeypatch.setattr(me, "datetime", _FakeDateTime)
    result = me.get_event_risk("BTC", include_live=False)   # as_of omitted entirely
    assert result["active"] is True
    assert "FOMC meeting" in result["reason"]


# ---- _event_time_utc (2026-09-14, DST-aware ET->UTC for the tight window) ----

def test_event_time_utc_converts_edt_correctly():
    # Sept 15 is inside US daylight saving (EDT, UTC-4) -- 14:15 ET -> 18:15 UTC.
    ev = {"date": "2026-09-15", "event_time_et": "14:15"}
    result = me._event_time_utc(ev)
    assert result == datetime(2026, 9, 15, 18, 15)


def test_event_time_utc_converts_est_correctly():
    # A winter date is EST (UTC-5) instead -- confirms this isn't a
    # hardcoded offset, DST actually matters. 14:15 ET -> 19:15 UTC in January.
    ev = {"date": "2026-01-27", "event_time_et": "14:15"}
    result = me._event_time_utc(ev)
    assert result == datetime(2026, 1, 27, 19, 15)


def test_event_time_utc_missing_field_returns_none():
    assert me._event_time_utc({"date": "2026-09-15"}) is None


def test_event_time_utc_malformed_value_returns_none_not_raises():
    assert me._event_time_utc({"date": "2026-09-15", "event_time_et": "not-a-time"}) is None


# ---- tight window around a known event_time_et (real CLARITY Act entry) ----

def test_tight_window_active_at_the_exact_scheduled_time():
    result = me.get_event_risk("BTC", as_of=datetime(2026, 9, 15, 18, 15), include_live=False)
    assert result["score_bump"] == me.TIGHT_WINDOW_SCORE_BUMP
    assert result["conviction_mult"] == me.TIGHT_WINDOW_CONVICTION_MULT
    assert "WITHIN" in result["reason"]


def test_tight_window_active_at_boundary_90_minutes_before():
    result = me.get_event_risk("BTC", as_of=datetime(2026, 9, 15, 16, 45), include_live=False)
    assert result["score_bump"] == me.TIGHT_WINDOW_SCORE_BUMP


def test_tight_window_inactive_just_outside_the_boundary():
    result = me.get_event_risk("BTC", as_of=datetime(2026, 9, 15, 16, 44), include_live=False)
    assert result["score_bump"] == me.SCORE_BUMP   # whole-day dampener only, not the tight one
    assert "WITHIN" not in result["reason"]


def test_tight_window_inactive_same_day_but_far_from_the_scheduled_time():
    # Still within the whole-day CLARITY Act window, just not near 14:15 ET.
    result = me.get_event_risk("BTC", as_of=datetime(2026, 9, 15, 2, 0), include_live=False)
    assert result["active"] is True
    assert result["score_bump"] == me.SCORE_BUMP
    assert result["conviction_mult"] == me.CONVICTION_MULT


def test_tight_window_never_fires_on_a_lead_in_day():
    # Sept 14 is within window_days_before=3 of the Sept 15 vote, but
    # event_time_et only ever applies to the event's OWN date.
    result = me.get_event_risk("BTC", as_of=datetime(2026, 9, 14, 18, 15), include_live=False)
    assert result["active"] is True
    assert result["score_bump"] == me.SCORE_BUMP
    assert "WITHIN" not in result["reason"]


def test_tight_window_respects_dampener_strength_override():
    me.set_dampener_strength(0.0)
    result = me.get_event_risk("BTC", as_of=datetime(2026, 9, 15, 18, 15), include_live=False)
    assert result["score_bump"] == 0.0
    assert result["conviction_mult"] == 1.0
    assert result["active"] is True   # still reports caution, just fully defanged
    assert "WITHIN" in result["reason"]


def test_tight_window_merges_with_live_news_conservatively(monkeypatch):
    # Live news milder than the tight window -- tight window's stronger
    # magnitude must win (max score_bump, min conviction_mult).
    monkeypatch.setattr(me.news_feed, "get_live_event_risk",
                        lambda ticker: {"active": True, "score_bump": 2.0,
                                        "conviction_mult": 0.95, "reason": "minor headline", "headlines": []})
    result = me.get_event_risk("BTC", as_of=datetime(2026, 9, 15, 18, 15))
    assert result["score_bump"] == me.TIGHT_WINDOW_SCORE_BUMP
    assert result["conviction_mult"] == me.TIGHT_WINDOW_CONVICTION_MULT


# ---- FOMC day-2 tight window (2026-09-15, real gap found reviewing today's
# calendar: the original single 09-15/09-16 FOMC entry could only ever
# apply event_time_et to 09-15, but the actual rate decision/SEP is on
# 09-16 at 2:00 PM ET -- split into two single-day entries so the tight
# window lands on the real announcement moment, same fix already applied
# to the CLARITY Act entry on 2026-09-14) ----

def test_fomc_day2_tight_window_active_at_the_exact_decision_time():
    # Sept 16 is still EDT (UTC-4) -- 14:00 ET -> 18:00 UTC.
    result = me.get_event_risk("BTC", as_of=datetime(2026, 9, 16, 18, 0), include_live=False)
    assert result["score_bump"] == me.TIGHT_WINDOW_SCORE_BUMP
    assert result["conviction_mult"] == me.TIGHT_WINDOW_CONVICTION_MULT
    assert "WITHIN" in result["reason"]
    assert "FOMC meeting (day 2" in result["reason"]


def test_fomc_day2_tight_window_inactive_far_from_the_decision_time():
    # Still within the whole-day FOMC window, just not near 2:00 PM ET.
    result = me.get_event_risk("BTC", as_of=datetime(2026, 9, 16, 2, 0), include_live=False)
    assert result["active"] is True
    assert result["score_bump"] == me.SCORE_BUMP
    assert "WITHIN" not in result["reason"]


def test_fomc_day1_has_no_tight_window_only_the_flat_dampener():
    # Day 1 (09-15) itself has no event_time_et -- no decision lands that
    # day, only the whole-day dampener applies (CLARITY Act's OWN tight
    # window can still separately fire on this same date -- this checks
    # FOMC's contribution specifically stays flat).
    result = me.get_event_risk("BTC", as_of=datetime(2026, 9, 15, 2, 0), include_live=False)
    assert result["active"] is True
    assert result["score_bump"] == me.SCORE_BUMP
    assert "WITHIN" not in result["reason"]


def test_fomc_split_still_shows_exactly_two_events_on_day_one():
    # Regression guard for the split itself: day 1 (09-15) must still show
    # exactly the FOMC-day-1 + CLARITY Act entries, not accidentally leak
    # the day-2 FOMC entry too.
    result = me.get_event_risk("BTC", as_of=_dt("2026-09-15"), include_live=False)
    assert len(result["events"]) == 2
    assert "FOMC meeting (day 1" in result["reason"]
    assert "CLARITY Act Senate cloture vote" in result["reason"]


def test_fomc_day2_alone_is_active_on_september_16():
    result = me.get_event_risk("BTC", as_of=_dt("2026-09-16"), include_live=False)
    assert result["active"] is True
    assert "FOMC meeting (day 2" in result["reason"]


# ---- BOJ/BoE tight windows (2026-09-16, same fix, explicit user request
# after asking "what other events are we preparing for" and confirming
# "yes" to giving these two the same time-of-day precision FOMC/CLARITY
# Act already have) ----

def test_boj_day2_tight_window_active_at_the_press_conference_time():
    # Sept 18 is EDT (UTC-4) -- 02:30 ET -> 06:30 UTC.
    result = me.get_event_risk("BTC", as_of=datetime(2026, 9, 18, 6, 30), include_live=False)
    assert result["score_bump"] == me.TIGHT_WINDOW_SCORE_BUMP
    assert result["conviction_mult"] == me.TIGHT_WINDOW_CONVICTION_MULT
    assert "WITHIN" in result["reason"]
    assert "Bank of Japan (BOJ) policy decision" in result["reason"]


def test_boj_day2_tight_window_inactive_far_from_the_press_conference():
    result = me.get_event_risk("BTC", as_of=datetime(2026, 9, 18, 20, 0), include_live=False)
    assert result["active"] is True
    assert result["score_bump"] == me.SCORE_BUMP
    assert "WITHIN" not in result["reason"]


def test_boj_day1_has_no_tight_window_only_the_flat_dampener():
    result = me.get_event_risk("BTC", as_of=datetime(2026, 9, 17, 20, 0), include_live=False)
    assert result["active"] is True
    assert "Bank of Japan (BOJ) policy meeting (day 1" in result["reason"]
    assert "WITHIN" not in result["reason"]


def test_boe_tight_window_active_at_the_announcement_time():
    # Sept 17 is EDT (UTC-4) -- 07:00 ET -> 11:00 UTC.
    result = me.get_event_risk("BTC", as_of=datetime(2026, 9, 17, 11, 0), include_live=False)
    assert result["score_bump"] == me.TIGHT_WINDOW_SCORE_BUMP
    assert result["conviction_mult"] == me.TIGHT_WINDOW_CONVICTION_MULT
    assert "WITHIN" in result["reason"]
    assert "Bank of England (BoE) MPC decision" in result["reason"]


def test_boe_tight_window_inactive_far_from_the_announcement_time():
    result = me.get_event_risk("BTC", as_of=datetime(2026, 9, 17, 20, 0), include_live=False)
    assert result["active"] is True
    assert result["score_bump"] == me.SCORE_BUMP
    assert "WITHIN" not in result["reason"]
