"""
Unit tests for whale_alert_listener.py -- previously untested despite
feeding into news_feed.get_position_news_signal() at severity="extreme"
(the tier that can trigger an automatic position close/flip on real
money). No live network/WebSocket anywhere -- EVENTS_PATH is always
redirected to a tmp file, and _on_message is tested as a pure function.
"""
import importlib
import json
from datetime import datetime, timedelta, timezone

import pytest

wal = importlib.import_module("whale_alert_listener")


@pytest.fixture(autouse=True)
def _redirect_events_path(tmp_path, monkeypatch):
    monkeypatch.setattr(wal, "EVENTS_PATH", str(tmp_path / "whale_alert_events.json"))


def _event(symbol="BTC", from_type="exchange", to_type="wallet", value_usd=500_000,
          hours_ago=1.0, received_iso=None):
    return {
        "amounts": [{"symbol": symbol, "value_usd": value_usd}],
        "from": {"owner_type": from_type},
        "to": {"owner_type": to_type},
        "_received_iso": received_iso or (datetime.now(timezone.utc) - timedelta(hours=hours_ago)).isoformat(),
    }


# ============================================================
# _load_events / _save_events
# ============================================================

def test_load_events_missing_file_returns_empty_list():
    assert wal._load_events() == []


def test_load_events_corrupt_file_returns_empty_list(tmp_path):
    with open(wal.EVENTS_PATH, "w") as f:
        f.write("not valid json")
    assert wal._load_events() == []


def test_save_then_load_events_roundtrips():
    events = [_event(symbol="BTC"), _event(symbol="ETH")]
    wal._save_events(events)
    loaded = wal._load_events()
    assert len(loaded) == 2


def test_save_events_trims_to_max_kept():
    events = [_event(symbol="BTC") for _ in range(wal.MAX_EVENTS_KEPT + 50)]
    wal._save_events(events)
    loaded = wal._load_events()
    assert len(loaded) == wal.MAX_EVENTS_KEPT


# ============================================================
# get_whale_alert_signal
# ============================================================

def test_unsubscribed_ticker_returns_noop_without_reading_cache(monkeypatch):
    called = []
    monkeypatch.setattr(wal, "_load_events", lambda: called.append(1) or [])
    result = wal.get_whale_alert_signal("DOGECOINKILLER", "LONG")
    assert result["severity"] is None
    assert called == []   # never even touched the cache -- unsubscribed short-circuits first


def test_subscribed_ticker_case_insensitive_upper():
    wal._save_events([_event(symbol="BTC", from_type="exchange", to_type="wallet")])
    result = wal.get_whale_alert_signal("BTC", "SHORT")
    assert result["severity"] == "extreme"


def test_exchange_outflow_is_bullish():
    wal._save_events([_event(from_type="exchange", to_type="wallet")])
    result = wal.get_whale_alert_signal("BTC", "SHORT")
    assert result["direction"] == "bullish"
    assert result["adverse"] is True   # bullish news against a SHORT


def test_exchange_inflow_is_bearish():
    wal._save_events([_event(from_type="wallet", to_type="exchange")])
    result = wal.get_whale_alert_signal("BTC", "LONG")
    assert result["direction"] == "bearish"
    assert result["adverse"] is True


def test_favorable_when_direction_matches_position():
    wal._save_events([_event(from_type="exchange", to_type="wallet")])
    result = wal.get_whale_alert_signal("BTC", "LONG")
    assert result["adverse"] is False
    assert result["favorable"] is True


def test_wallet_to_wallet_transfer_has_no_direction_and_is_skipped():
    wal._save_events([_event(from_type="wallet", to_type="wallet")])
    result = wal.get_whale_alert_signal("BTC", "LONG")
    assert result["severity"] is None


def test_exchange_to_exchange_transfer_has_no_direction_and_is_skipped():
    wal._save_events([_event(from_type="exchange", to_type="exchange")])
    result = wal.get_whale_alert_signal("BTC", "LONG")
    assert result["severity"] is None


def test_event_outside_max_age_window_is_ignored():
    wal._save_events([_event(hours_ago=wal.EVENT_MAX_AGE_HOURS + 1.0)])
    result = wal.get_whale_alert_signal("BTC", "LONG")
    assert result["severity"] is None


def test_event_for_different_symbol_is_ignored():
    wal._save_events([_event(symbol="ETH")])
    result = wal.get_whale_alert_signal("BTC", "LONG")
    assert result["severity"] is None


def test_malformed_received_timestamp_skipped_not_raised():
    bad = _event()
    bad["_received_iso"] = "not-a-timestamp"
    good = _event(from_type="exchange", to_type="wallet")
    wal._save_events([bad, good])
    result = wal.get_whale_alert_signal("BTC", "SHORT")
    assert result["severity"] == "extreme"   # bad row skipped, good row still processed


def test_most_recent_qualifying_event_wins():
    older = _event(hours_ago=4.0, from_type="exchange", to_type="wallet")   # bullish
    newer = _event(hours_ago=0.5, from_type="wallet", to_type="exchange")   # bearish, more recent
    wal._save_events([older, newer])
    result = wal.get_whale_alert_signal("BTC", "LONG")
    assert result["direction"] == "bearish"


def test_severity_always_extreme_when_matched():
    wal._save_events([_event(from_type="exchange", to_type="wallet")])
    result = wal.get_whale_alert_signal("BTC", "LONG")
    assert result["severity"] == "extreme"
    assert result["whale"] is True


def test_reason_includes_dollar_value_when_present():
    wal._save_events([_event(from_type="exchange", to_type="wallet", value_usd=1_500_000)])
    result = wal.get_whale_alert_signal("BTC", "LONG")
    assert "1,500,000" in result["reason"]


def test_reason_falls_back_when_value_missing():
    ev = _event(from_type="exchange", to_type="wallet")
    ev["amounts"][0]["value_usd"] = None
    wal._save_events([ev])
    result = wal.get_whale_alert_signal("BTC", "LONG")
    assert "a large amount" in result["reason"]


def test_no_qualifying_events_returns_full_noop():
    wal._save_events([])
    result = wal.get_whale_alert_signal("BTC", "LONG")
    assert result == {"adverse": False, "favorable": False, "severity": None,
                      "direction": None, "whale": False, "reason": "", "headlines": []}


# ============================================================
# _on_message -- pure parsing/appending logic (no real websocket)
# ============================================================

class _FakeWS:
    pass


def test_on_message_valid_alert_is_appended():
    ws = _FakeWS()
    msg = json.dumps({"type": "alert", "transaction_type": "transfer",
                      "amounts": [{"symbol": "BTC", "value_usd": 500000}],
                      "from": {"owner_type": "exchange"}, "to": {"owner_type": "wallet"},
                      "blockchain": "bitcoin"})
    wal._on_message(ws, msg)
    events = wal._load_events()
    assert len(events) == 1
    assert events[0]["amounts"][0]["symbol"] == "BTC"
    assert "_received_iso" in events[0]


def test_on_message_subscription_confirmation_is_not_stored():
    ws = _FakeWS()
    msg = json.dumps({"type": "subscribed_alerts", "symbols": ["btc"]})
    wal._on_message(ws, msg)
    assert wal._load_events() == []


def test_on_message_malformed_json_does_not_raise():
    ws = _FakeWS()
    wal._on_message(ws, "not valid json{{{")
    assert wal._load_events() == []


def test_on_message_untyped_message_treated_as_alert():
    # data.get("type") not in (None, "alert") is the ONLY rejection --
    # a message with no "type" key at all (None) is accepted as an alert.
    ws = _FakeWS()
    msg = json.dumps({"amounts": [{"symbol": "ETH", "value_usd": 100000}],
                      "from": {"owner_type": "wallet"}, "to": {"owner_type": "exchange"}})
    wal._on_message(ws, msg)
    assert len(wal._load_events()) == 1


def test_on_message_other_control_type_is_not_stored():
    ws = _FakeWS()
    msg = json.dumps({"type": "pong"})
    wal._on_message(ws, msg)
    assert wal._load_events() == []
