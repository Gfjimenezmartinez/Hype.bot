"""
Tests for the news strategy merged into 30_live_executor.py (2026-09-14,
from the standalone news_entry_bot.py). Covers _news_candidate_plan()'s
SL/TP math, generate_news_signals()'s deterministic + AI-autonomous
scan combination, news_ai_autonomous_hours_remaining()'s trial-window
lifecycle, and two real bugs found while wiring this in:
  1. reconcile_pending_entries()'s TP-attach branch used to check
     strategy == "momentum" only -- a filled "news" row fell into the
     tp1_sz/tp2_sz branch instead (columns news rows don't have),
     defaulting to a $0 TP order.
  2. The stale-unfilled-entry cancel age check was momentum-only, so a
     news bracket that never filled would rest forever instead of
     being cancelled after NEWS_STALE_ENTRY_MINUTES.
"""
import importlib
from datetime import datetime, timedelta, timezone

import pandas as pd
import pytest

live_executor = importlib.import_module("30_live_executor")


# ============================================================
# _news_candidate_plan
# ============================================================

def test_news_candidate_plan_long_sl_below_tp_above():
    plan = live_executor._news_candidate_plan(
        "BTC", "LONG", price=100.0, cv=0.02, conviction=0.6,
        whale_actor="saylor", title="Saylor buys more BTC", source="deterministic")
    assert plan["direction"] == "LONG"
    assert plan["entry"] == 100.0
    assert plan["sl1"] == pytest.approx(100.0 * (1 - live_executor.NEWS_SL_ATR_MULT * 0.02))
    assert plan["tp1"] == pytest.approx(100.0 * (1 + live_executor.NEWS_TP_ATR_MULT * 0.02))
    assert plan["sl1"] < plan["entry"] < plan["tp1"]


def test_news_candidate_plan_short_sl_above_tp_below():
    plan = live_executor._news_candidate_plan(
        "ETH", "SHORT", price=100.0, cv=0.02, conviction=0.6,
        whale_actor="someone", title="dumps ETH", source="deterministic")
    assert plan["sl1"] == pytest.approx(100.0 * (1 + live_executor.NEWS_SL_ATR_MULT * 0.02))
    assert plan["tp1"] == pytest.approx(100.0 * (1 - live_executor.NEWS_TP_ATR_MULT * 0.02))
    assert plan["tp1"] < plan["entry"] < plan["sl1"]


def test_news_candidate_plan_normalizes_bullish_bearish_strings():
    bull = live_executor._news_candidate_plan("BTC", "bullish", 100.0, 0.02, 0.6, "x", "t", "deterministic")
    bear = live_executor._news_candidate_plan("BTC", "bearish", 100.0, 0.02, 0.6, "x", "t", "deterministic")
    assert bull["direction"] == "LONG"
    assert bear["direction"] == "SHORT"


def test_news_candidate_plan_carries_metadata_and_signal_type():
    plan = live_executor._news_candidate_plan("BTC", "LONG", 100.0, 0.02, 0.6,
                                               "saylor", "headline here", "ai_autonomous")
    assert plan["whale_actor"] == "saylor"
    assert plan["headline_title"] == "headline here"
    assert plan["source"] == "ai_autonomous"
    assert plan["signal_type"] == "news_entry"
    assert plan["structure_level"] is None
    assert plan["regime"] is None


# ============================================================
# generate_news_signals -- deterministic path
# ============================================================

def test_generate_news_signals_deterministic_only(monkeypatch):
    monkeypatch.setattr(live_executor.news_feed, "scan_headline_entry_candidates",
                        lambda exclude_tickers=None: [
                            {"ticker": "BTC", "direction": "bullish", "whale_actor": "saylor", "title": "buys BTC"}])
    monkeypatch.setattr(live_executor, "_fetch_price_and_vol", lambda ticker: (100.0, 0.02))
    monkeypatch.setattr(live_executor, "news_ai_autonomous_hours_remaining", lambda requested: (False, None))

    plans = live_executor.generate_news_signals(ai_autonomous_requested=False)
    assert len(plans) == 1
    assert plans[0]["ticker"] == "BTC"
    assert plans[0]["direction"] == "LONG"
    assert plans[0]["conviction"] == live_executor.NEWS_DETERMINISTIC_CONVICTION
    assert plans[0]["source"] == "deterministic"


def test_generate_news_signals_skips_candidate_with_no_price_data(monkeypatch):
    monkeypatch.setattr(live_executor.news_feed, "scan_headline_entry_candidates",
                        lambda exclude_tickers=None: [
                            {"ticker": "NOPRICE", "direction": "bullish", "whale_actor": "x", "title": "t"}])
    monkeypatch.setattr(live_executor, "_fetch_price_and_vol", lambda ticker: (None, None))
    monkeypatch.setattr(live_executor, "news_ai_autonomous_hours_remaining", lambda requested: (False, None))

    plans = live_executor.generate_news_signals(ai_autonomous_requested=False)
    assert plans == []


def test_generate_news_signals_scan_failure_does_not_raise(monkeypatch):
    def _raise(exclude_tickers=None):
        raise RuntimeError("feed down")
    monkeypatch.setattr(live_executor.news_feed, "scan_headline_entry_candidates", _raise)
    monkeypatch.setattr(live_executor, "news_ai_autonomous_hours_remaining", lambda requested: (False, None))
    plans = live_executor.generate_news_signals(ai_autonomous_requested=False)
    assert plans == []


# ============================================================
# generate_news_signals -- AI-autonomous path
# ============================================================

def test_generate_news_signals_ai_autonomous_uses_llm_confidence_as_conviction(monkeypatch):
    monkeypatch.setattr(live_executor.news_feed, "scan_headline_entry_candidates",
                        lambda exclude_tickers=None: [])   # nothing deterministic this cycle
    monkeypatch.setattr(live_executor, "news_ai_autonomous_hours_remaining", lambda requested: (True, 12.0))
    monkeypatch.setattr(live_executor.news_feed, "get_soft_headline_candidates",
                        lambda exclude_tickers=None: [{"ticker": "SOL", "title": "some soft headline"}])
    monkeypatch.setattr(live_executor, "_fetch_price_and_vol", lambda ticker: (50.0, 0.03))
    monkeypatch.setattr(live_executor.llm_advisor, "get_llm_autonomous_headline_read",
                        lambda ticker, title, ctx: {"active": True, "direction": "SHORT",
                                                    "confidence": 0.85, "reasoning": "looks bearish"})

    plans = live_executor.generate_news_signals(ai_autonomous_requested=True)
    assert len(plans) == 1
    assert plans[0]["ticker"] == "SOL"
    assert plans[0]["direction"] == "SHORT"
    assert plans[0]["conviction"] == pytest.approx(0.85)   # graded, not the flat deterministic constant
    assert plans[0]["source"] == "ai_autonomous"


def test_generate_news_signals_ai_autonomous_respects_confidence_floor(monkeypatch):
    monkeypatch.setattr(live_executor.news_feed, "scan_headline_entry_candidates",
                        lambda exclude_tickers=None: [])
    monkeypatch.setattr(live_executor, "news_ai_autonomous_hours_remaining", lambda requested: (True, 12.0))
    monkeypatch.setattr(live_executor.news_feed, "get_soft_headline_candidates",
                        lambda exclude_tickers=None: [{"ticker": "SOL", "title": "weak headline"}])
    monkeypatch.setattr(live_executor, "_fetch_price_and_vol", lambda ticker: (50.0, 0.03))
    monkeypatch.setattr(live_executor.llm_advisor, "get_llm_autonomous_headline_read",
                        lambda ticker, title, ctx: {"active": True, "direction": "LONG",
                                                    "confidence": 0.3, "reasoning": "weak"})
    # confidence 0.3 < NEWS_AUTONOMOUS_MIN_CONFIDENCE (0.6) -- must be rejected
    plans = live_executor.generate_news_signals(ai_autonomous_requested=True)
    assert plans == []


def test_generate_news_signals_ai_autonomous_inactive_when_not_requested(monkeypatch):
    monkeypatch.setattr(live_executor.news_feed, "scan_headline_entry_candidates",
                        lambda exclude_tickers=None: [])
    called = []
    monkeypatch.setattr(live_executor.news_feed, "get_soft_headline_candidates",
                        lambda exclude_tickers=None: called.append(1) or [])
    plans = live_executor.generate_news_signals(ai_autonomous_requested=False)
    assert plans == []
    assert called == []   # AI-autonomous scan never even attempted when not requested


# ============================================================
# news_ai_autonomous_hours_remaining -- trial lifecycle
# ============================================================

@pytest.fixture
def redirected_news_ai_state(tmp_path, monkeypatch):
    monkeypatch.setattr(live_executor, "NEWS_AI_AUTONOMOUS_STATE_PATH", str(tmp_path / "news_ai_state.json"))


def test_ai_autonomous_not_requested_returns_inactive(redirected_news_ai_state):
    active, hours = live_executor.news_ai_autonomous_hours_remaining(False)
    assert active is False and hours is None


def test_ai_autonomous_first_request_starts_full_trial(redirected_news_ai_state):
    active, hours = live_executor.news_ai_autonomous_hours_remaining(True)
    assert active is True
    assert hours == pytest.approx(live_executor.NEWS_AI_AUTONOMOUS_MAX_HOURS)


def test_ai_autonomous_expires_after_max_hours(redirected_news_ai_state):
    import json
    state = {"enabled_at": (datetime.now(timezone.utc)
                            - timedelta(hours=live_executor.NEWS_AI_AUTONOMOUS_MAX_HOURS + 1)).isoformat()}
    with open(live_executor.NEWS_AI_AUTONOMOUS_STATE_PATH, "w") as f:
        json.dump(state, f)
    active, hours = live_executor.news_ai_autonomous_hours_remaining(True)
    assert active is False
    assert hours == 0.0


def test_ai_autonomous_still_active_partway_through_trial(redirected_news_ai_state):
    import json
    state = {"enabled_at": (datetime.now(timezone.utc) - timedelta(hours=5)).isoformat()}
    with open(live_executor.NEWS_AI_AUTONOMOUS_STATE_PATH, "w") as f:
        json.dump(state, f)
    active, hours = live_executor.news_ai_autonomous_hours_remaining(True)
    assert active is True
    assert hours == pytest.approx(live_executor.NEWS_AI_AUTONOMOUS_MAX_HOURS - 5, abs=0.01)


# ============================================================
# Regression: reconcile_pending_entries' TP-attach bug (news rows used
# to fall into the tp1_sz/tp2_sz branch and get a $0 TP order)
# ============================================================

class _FakeBrokerFillTP:
    """coin now has an open position (bracket filled) -- exercises the
    TP-attachment branch specifically."""
    def __init__(self):
        self.tp_calls = []

    def get_open_positions(self):
        return {"BTC": {"szi": 10.0}}

    def get_open_orders(self):
        return []

    def take_profit(self, coin, is_sell, sz, px):
        self.tp_calls.append((coin, is_sell, sz, px))
        return {"response": {"data": {"statuses": [{"resting": {"oid": 999}}]}}}


def test_news_row_gets_full_size_tp_not_zero(monkeypatch, tmp_path):
    monkeypatch.setattr(live_executor, "LOG_PATH", str(tmp_path / "live_orders_log.csv"))
    pd.DataFrame([{
        "mode": "LIVE", "status": "PENDING", "closed": False,
        "ticker": "BTC", "coin": "BTC", "timestamp": live_executor._utc_now_naive().isoformat(),
        "direction": "LONG", "entry_price": 100.0, "size": 10.0, "tp1": 110.0,
        "strategy": "news",
    }]).to_csv(live_executor.LOG_PATH, index=False)

    broker = _FakeBrokerFillTP()
    live_executor.reconcile_pending_entries(broker, open_positions={"BTC": {"szi": 10.0}},
                                            resting_coins=set(), live=True)

    assert len(broker.tp_calls) == 1
    coin, is_sell, sz, px = broker.tp_calls[0]
    assert sz == 10.0   # FULL size -- not 0.0 from a missing tp1_sz column
    assert px == 110.0


# ============================================================
# Regression: stale-unfilled-entry cancel now covers "news", with its
# own (tighter) threshold, not just momentum's
# ============================================================

class _FakeBrokerStaleNews:
    def __init__(self):
        self.cancelled = []

    def get_open_positions(self):
        return {}

    def get_open_orders(self):
        return [{"coin": "SOL", "oid": 222}]

    def cancel_order(self, coin, oid):
        self.cancelled.append((coin, oid))


def test_news_stale_entry_cancelled_at_its_own_threshold(monkeypatch, tmp_path):
    monkeypatch.setattr(live_executor, "LOG_PATH", str(tmp_path / "live_orders_log.csv"))
    # 35 minutes old -- past NEWS_STALE_ENTRY_MINUTES (30) but under
    # MOMENTUM_STALE_ENTRY_MINUTES (45), so this specifically proves news
    # uses its OWN tighter threshold, not momentum's.
    assert live_executor.NEWS_STALE_ENTRY_MINUTES < 35 < live_executor.MOMENTUM_STALE_ENTRY_MINUTES
    stale_ts = live_executor._utc_now_naive() - timedelta(minutes=35)
    pd.DataFrame([{
        "mode": "LIVE", "status": "PENDING", "closed": False,
        "ticker": "SOL", "coin": "SOL", "timestamp": stale_ts.isoformat(),
        "direction": "LONG", "strategy": "news",
    }]).to_csv(live_executor.LOG_PATH, index=False)

    broker = _FakeBrokerStaleNews()
    live_executor.reconcile_pending_entries(broker, open_positions={}, resting_coins={"SOL"}, live=True)

    assert broker.cancelled == [("SOL", 222)]


def test_stale_entry_cancel_leaves_the_users_own_orders_alone(monkeypatch, tmp_path):
    # 2026-11-06 audit: the stale cancel used to wipe EVERY order on the coin.
    monkeypatch.setattr(live_executor, "LOG_PATH", str(tmp_path / "live_orders_log.csv"))
    stale_ts = live_executor._utc_now_naive() - timedelta(minutes=50)
    row_ms = pd.Timestamp(stale_ts).value / 1e6
    pd.DataFrame([{
        "mode": "LIVE", "status": "PENDING", "closed": False, "ticker": "SOL", "coin": "SOL",
        "timestamp": stale_ts.isoformat(), "direction": "LONG", "strategy": "momentum", "sl_oid": 223,
    }]).to_csv(live_executor.LOG_PATH, index=False)

    class B(_FakeBrokerStaleNews):
        def get_open_orders(self):
            return [{"coin": "SOL", "oid": 222, "timestamp": row_ms - 3000},        # bot entry
                    {"coin": "SOL", "oid": 223, "timestamp": row_ms - 3000 + 1},    # its SL (tracked)
                    {"coin": "SOL", "oid": 999, "timestamp": row_ms + 20 * 60_000}]  # user's own, later

    broker = B()
    live_executor.reconcile_pending_entries(broker, open_positions={}, resting_coins={"SOL"}, live=True)
    assert sorted(broker.cancelled) == [("SOL", 222), ("SOL", 223)]
