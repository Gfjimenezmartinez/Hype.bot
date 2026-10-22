"""token_unlocks.py calendar + 30_live_executor's shadow logger (2026-10-22).
No live network -- requests is faked."""
import importlib
import os

import pandas as pd
import pytest

import token_unlocks

live_executor = importlib.import_module("30_live_executor")
_REAL_REFRESH_IF_STALE = token_unlocks.refresh_in_background_if_stale   # captured before conftest stubs it

DAY = 86400
T0 = pd.Timestamp("2026-11-01").timestamp()   # event day used throughout


class _Resp:
    def __init__(self, data):
        self._data = data

    def raise_for_status(self):
        pass

    def json(self):
        return self._data


def _protocol(gecko_id, events, supply_before=1_000_000.0):
    """Emissions file: cumulative unlocked = supply_before up to the event day."""
    return {"gecko_id": gecko_id,
            "documentedData": {"data": [{"label": "all", "data": [
                {"timestamp": int(T0 - 2 * DAY), "unlocked": supply_before},
                {"timestamp": int(T0 - DAY), "unlocked": supply_before}]}]},
            "metadata": {"events": events}}


def _cliff(tokens, ts=T0, kind="cliff"):
    return {"timestamp": ts, "noOfTokens": [tokens], "unlockType": kind}


@pytest.fixture
def fake_net(monkeypatch):
    protocols = {
        "goodproto": _protocol("good-token", [_cliff(30_000), _cliff(10_000), _cliff(500_000, kind="linear")]),
        "impostor": _protocol("other-s", [_cliff(900_000)]),
        "pepeproto": _protocol("pepe", [_cliff(50_000)]),
        "brokenproto": None,   # download keeps failing
    }
    markets = [
        {"id": "good-token", "symbol": "good", "current_price": 2.0, "market_cap": 1e9},
        {"id": "other-s", "symbol": "s", "current_price": 50.0, "market_cap": 5e9},   # HL "S" is $0.30
        {"id": "pepe", "symbol": "pepe", "current_price": 0.00001, "market_cap": 4e9},
    ]
    hl = [{"universe": [{"name": "GOOD"}, {"name": "S"}, {"name": "kPEPE"}, {"name": "BROKEN"}]},
          [{"markPx": "2.1", "dayNtlVlm": "5000000"}, {"markPx": "0.30", "dayNtlVlm": "1e7"},
           {"markPx": "0.0101", "dayNtlVlm": "3e7"}, {"markPx": "1", "dayNtlVlm": "1"}]]
    markets.append({"id": "broken-token", "symbol": "broken", "current_price": 1.0, "market_cap": 1})

    def get(url, params=None, timeout=None):
        if url.endswith("emissionsProtocolsList"):
            return _Resp(list(protocols))
        if url.startswith(token_unlocks.COINGECKO_MARKETS_URL):
            return _Resp(markets)
        pid = url.rsplit("/", 1)[1]
        if protocols.get(pid) is None:
            raise ConnectionError("tls eof")
        return _Resp(protocols[pid])

    monkeypatch.setattr(token_unlocks.requests, "get", get)
    monkeypatch.setattr(token_unlocks.requests, "post", lambda *a, **k: _Resp(hl))
    monkeypatch.setattr(token_unlocks.time, "sleep", lambda s: None)
    monkeypatch.setattr(token_unlocks, "KEEP_PAST_DAYS", 10_000)
    monkeypatch.setattr(token_unlocks, "KEEP_FUTURE_DAYS", 10_000)
    # brokenproto's gecko id is already known, so the match happens and only the schedule download fails
    import json
    with open(token_unlocks.PROTOCOL_MAP_PATH, "w") as f:
        json.dump({"brokenproto": "broken-token"}, f)


def test_refresh_builds_calendar(fake_net):
    out = token_unlocks.refresh_calendar()
    by_coin = {r.coin: r for r in out.itertuples()}
    # same-day cliffs summed, linear ignored, % of the supply unlocked BEFORE that day
    assert by_coin["GOOD"].tokens == 40_000
    assert by_coin["GOOD"].pct_supply == pytest.approx(4.0)
    assert by_coin["GOOD"].usd_est == pytest.approx(80_000)
    assert "S" not in by_coin          # same symbol, price 166x off HL's mark -> rejected
    assert "kPEPE" in by_coin          # k-coin priced per 1000 tokens still matches
    assert "BROKEN" not in by_coin     # failed download costs only its own coin
    assert os.path.exists(token_unlocks.CALENDAR_PATH)


def _write_calendar(rows):
    pd.DataFrame(rows).to_csv(token_unlocks.CALENDAR_PATH, index=False)


def test_upcoming_unlock_picks_largest_in_window():
    _write_calendar([
        {"coin": "ALT", "date": "2026-10-24", "pct_supply": 0.5, "usd_est": 1e5},
        {"coin": "ALT", "date": "2026-10-26", "pct_supply": 3.3, "usd_est": 2e6},
        {"coin": "ALT", "date": "2026-11-20", "pct_supply": 9.0, "usd_est": 9e6},   # outside 7d
        {"coin": "XPL", "date": "2026-10-25", "pct_supply": 5.0, "usd_est": 1e7},
    ])
    ev = token_unlocks.upcoming_unlock("ALT", as_of="2026-10-22T13:00:00", horizon_days=7)
    assert ev == {"date": "2026-10-26", "days_until": 4, "pct_supply": 3.3, "usd_est": 2e6}
    tz_aware = token_unlocks.upcoming_unlock("ALT", as_of=pd.Timestamp("2026-10-22T23:00", tz="UTC"))
    assert tz_aware["date"] == "2026-10-26"
    assert token_unlocks.upcoming_unlock("ALT", as_of="2026-10-27") is None   # past events never count
    assert token_unlocks.upcoming_unlock("NOPE") is None


def test_upcoming_unlock_without_calendar_is_none():
    assert token_unlocks.upcoming_unlock("ALT") is None


def test_background_refresh_throttled(monkeypatch):
    calls = []
    monkeypatch.setattr(token_unlocks, "refresh_calendar", lambda: calls.append(1))
    monkeypatch.setattr(token_unlocks, "_refresh_state", {"running": False, "last_attempt": 0.0})
    started = []

    class _Thread:
        def __init__(self, target, name, daemon):
            self.target = target

        def start(self):
            started.append(1)
            self.target()

    monkeypatch.setattr(token_unlocks.threading, "Thread", _Thread)
    assert _REAL_REFRESH_IF_STALE() is True            # no calendar -> refresh
    assert _REAL_REFRESH_IF_STALE() is False           # just attempted -> waits RETRY_FAILED_REFRESH_HOURS
    token_unlocks._refresh_state["last_attempt"] = 0.0
    _write_calendar([{"coin": "X", "date": "2026-10-26", "pct_supply": 1, "usd_est": 1}])
    assert _REAL_REFRESH_IF_STALE() is False           # fresh calendar -> nothing to do
    assert len(calls) == 1 and len(started) == 1


def test_shadow_logger_flags_long_into_big_unlock(monkeypatch):
    monkeypatch.setattr(token_unlocks, "upcoming_unlock",
                        lambda coin, horizon_days: {"date": "2026-10-26", "days_until": 4,
                                                    "pct_supply": 3.3, "usd_est": 2e6})
    live_executor._log_shadow_token_unlock("ALT", "ALT", "LONG", "momentum", 0.01, 0.42)
    live_executor._log_shadow_token_unlock("ALT", "ALT", "SHORT", "momentum", 0.01, 0.42)
    df = pd.read_csv(live_executor.TOKEN_UNLOCK_SHADOW_LOG_PATH)
    assert df["would_dampen"].tolist() == [True, False]
    assert df["would_favor"].tolist() == [False, True]
    assert df["pct_supply"].tolist() == [3.3, 3.3]


def test_shadow_logger_small_or_no_unlock_not_flagged(monkeypatch):
    monkeypatch.setattr(token_unlocks, "upcoming_unlock",
                        lambda coin, horizon_days: {"date": "2026-10-26", "days_until": 4,
                                                    "pct_supply": 1.0, "usd_est": 1e5})
    live_executor._log_shadow_token_unlock("A", "A", "LONG", "meanrevert", 1.0, 0.5)
    monkeypatch.setattr(token_unlocks, "upcoming_unlock", lambda coin, horizon_days: None)
    live_executor._log_shadow_token_unlock("B", "B", "LONG", "meanrevert", 1.0, 0.5)
    df = pd.read_csv(live_executor.TOKEN_UNLOCK_SHADOW_LOG_PATH)
    assert not df["would_dampen"].any()


def test_shadow_logger_never_raises(monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("calendar exploded")
    monkeypatch.setattr(token_unlocks, "upcoming_unlock", boom)
    live_executor._log_shadow_token_unlock("A", "A", "LONG", "momentum", 1.0, 0.5)   # must not raise
