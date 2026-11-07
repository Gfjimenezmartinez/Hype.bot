"""
Unit tests for new_listing_sniper.py (Scout) -- previously untested
despite trading on the real, shared main wallet (2026-09-11 user choice
to run it live there rather than a separate funded wallet). Covers the
pure, no-network logic (bucket accounting, coin resolution) plus the
broker-facing detect/reconcile/entry paths (detect_new_listings,
_find_young_already_known, reconcile_open_bets, try_enter), following
the same monkeypatched-broker/data_loader style as
tests/test_news_strategy.py. Found and fixed one real bug along the
way -- see test_try_enter_dedup_check_with_missing_closed_column below.
"""
import importlib
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pandas as pd
import pytest

scout = importlib.import_module("new_listing_sniper")


# ============================================================
# _bucket_used_usd
# ============================================================

def test_bucket_used_empty_log_is_zero():
    assert scout._bucket_used_usd(pd.DataFrame()) == 0.0


def test_bucket_used_sums_open_positions_notional():
    df = pd.DataFrame([
        {"status": "OPEN", "closed": False, "size": 10.0, "entry_price": 2.0},
        {"status": "OPEN", "closed": False, "size": 5.0, "entry_price": 4.0},
    ])
    assert scout._bucket_used_usd(df) == pytest.approx(10.0 * 2.0 + 5.0 * 4.0)


def test_bucket_used_ignores_closed_positions():
    df = pd.DataFrame([
        {"status": "OPEN", "closed": True, "size": 10.0, "entry_price": 2.0},
    ])
    assert scout._bucket_used_usd(df) == 0.0


def test_bucket_used_ignores_non_open_status():
    df = pd.DataFrame([
        {"status": "PENDING", "closed": False, "size": 10.0, "entry_price": 2.0},
        {"status": "EXPIRED", "closed": False, "size": 10.0, "entry_price": 2.0},
    ])
    assert scout._bucket_used_usd(df) == 0.0


def test_bucket_used_missing_closed_column_defaults_to_open():
    # get(..., default Series) fallback path -- a log written before
    # "closed" existed should still count its OPEN rows.
    df = pd.DataFrame([{"status": "OPEN", "size": 10.0, "entry_price": 2.0}])
    assert scout._bucket_used_usd(df) == pytest.approx(20.0)


# ============================================================
# _resolve_coin
# ============================================================

class _FakeBroker:
    def __init__(self, mapping):
        self.mapping = mapping

    def resolve_native_coin(self, naive_coin):
        return self.mapping[naive_coin]


def test_resolve_coin_strips_pair_suffix_and_resolves():
    broker = _FakeBroker({"PONS": "PONS"})
    assert scout._resolve_coin("PONS/USDC:USDC", broker) == "PONS"


def test_resolve_coin_unknown_symbol_returns_none_not_raises():
    broker = _FakeBroker({})
    assert scout._resolve_coin("NOPE/USDC:USDC", broker) is None


# ============================================================
# detect_new_listings
# ============================================================

class _FakeExchange:
    def __init__(self, markets):
        self.markets = markets
        self.reloads = 0

    def load_markets(self, reload=False):
        self.reloads += int(reload)
        return self.markets


def _mkt(active=True, swap=True):
    return {"swap": swap, "active": active}


@pytest.fixture
def redirected_listing_paths(tmp_path, monkeypatch):
    monkeypatch.setattr(scout, "KNOWN_LISTINGS_PATH", str(tmp_path / "known.json"))
    monkeypatch.setattr(scout, "LOG_PATH", str(tmp_path / "log.csv"))
    monkeypatch.setattr(scout, "DELISTING_LOG_PATH", str(tmp_path / "delisted.csv"))
    # Archival hits data_loader/disk for real history -- irrelevant to
    # detection logic itself, no-op it in every detection test.
    monkeypatch.setattr(scout, "archive_listing_history", lambda symbol: None)
    # Isolate detect_new_listings() from the separate _find_young_already_known()
    # sweep by default -- tested on its own further down.
    monkeypatch.setattr(scout, "_find_young_already_known", lambda candidates: [])


def test_detect_cold_start_returns_nothing_but_saves_snapshot(redirected_listing_paths, monkeypatch):
    monkeypatch.setattr(scout.dl, "_get_exchange",
                        lambda: _FakeExchange({"BTC/USDC:USDC": _mkt(), "ETH/USDC:USDC": _mkt()}))
    new = scout.detect_new_listings()
    assert new == []
    assert scout._load_known_listings() == {"BTC/USDC:USDC", "ETH/USDC:USDC"}


def test_detect_finds_genuinely_new_symbol_on_later_call(redirected_listing_paths, monkeypatch):
    monkeypatch.setattr(scout.dl, "_get_exchange",
                        lambda: _FakeExchange({"BTC/USDC:USDC": _mkt()}))
    assert scout.detect_new_listings() == []   # cold start

    monkeypatch.setattr(scout.dl, "_get_exchange",
                        lambda: _FakeExchange({"BTC/USDC:USDC": _mkt(), "NEWCOIN/USDC:USDC": _mkt()}))
    new = scout.detect_new_listings()
    assert new == ["NEWCOIN/USDC:USDC"]
    assert "NEWCOIN/USDC:USDC" in scout._load_known_listings()   # union, not replace


def test_detect_ignores_inactive_and_non_swap_markets(redirected_listing_paths, monkeypatch):
    monkeypatch.setattr(scout.dl, "_get_exchange", lambda: _FakeExchange({"BTC/USDC:USDC": _mkt()}))
    assert scout.detect_new_listings() == []   # cold start

    monkeypatch.setattr(scout.dl, "_get_exchange", lambda: _FakeExchange({
        "BTC/USDC:USDC": _mkt(),
        "INACTIVE/USDC:USDC": _mkt(active=False),
        "SPOT/USDC:USDC": _mkt(swap=False),
    }))
    assert scout.detect_new_listings() == []


def test_detect_flags_delisting_when_symbol_disappears(redirected_listing_paths, monkeypatch):
    monkeypatch.setattr(scout.dl, "_get_exchange",
                        lambda: _FakeExchange({"BTC/USDC:USDC": _mkt(), "GONE/USDC:USDC": _mkt()}))
    scout.detect_new_listings()   # cold start, records both

    monkeypatch.setattr(scout.dl, "_get_exchange", lambda: _FakeExchange({"BTC/USDC:USDC": _mkt()}))
    scout.detect_new_listings()
    delisted = scout._load_delisting_log()
    assert list(delisted["symbol"]) == ["GONE/USDC:USDC"]


def test_detect_relisting_after_delisting_not_reflagged_as_new(redirected_listing_paths, monkeypatch):
    monkeypatch.setattr(scout.dl, "_get_exchange",
                        lambda: _FakeExchange({"BTC/USDC:USDC": _mkt(), "FLAP/USDC:USDC": _mkt()}))
    scout.detect_new_listings()   # cold start

    monkeypatch.setattr(scout.dl, "_get_exchange", lambda: _FakeExchange({"BTC/USDC:USDC": _mkt()}))
    scout.detect_new_listings()   # FLAP delisted

    monkeypatch.setattr(scout.dl, "_get_exchange",
                        lambda: _FakeExchange({"BTC/USDC:USDC": _mkt(), "FLAP/USDC:USDC": _mkt()}))
    new = scout.detect_new_listings()   # FLAP relisted
    assert new == []   # known-set only ever grows -- not re-flagged "new"


class _ListingMidRunExchange(_FakeExchange):
    """One long-lived client (like dl._get_exchange()'s cached one) whose
    .markets only picks up a new listing when load_markets(reload=True) runs."""
    def __init__(self, markets, upstream):
        super().__init__(markets)
        self.upstream = upstream

    def load_markets(self, reload=False):
        if reload:
            self.reloads += 1
            self.markets = dict(self.upstream)
        return self.markets


def test_detect_sees_listing_that_appears_after_process_start(redirected_listing_paths, monkeypatch):
    # XTEN 2026-10-27: listed at 06:00 UTC into a --loop run started 04:51.
    upstream = {"BTC/USDC:USDC": _mkt()}
    ex = _ListingMidRunExchange(dict(upstream), upstream)
    monkeypatch.setattr(scout.dl, "_get_exchange", lambda: ex)
    assert scout.detect_new_listings() == []   # cold start

    upstream["XTEN/USDC:USDC"] = _mkt()        # listed on the exchange mid-run
    assert scout.detect_new_listings() == ["XTEN/USDC:USDC"]
    assert ex.reloads == 2


def test_detect_stale_snapshot_rebaselines_instead_of_flagging_backlog(redirected_listing_paths, monkeypatch):
    # Scout off 9/18 -> 10/27: a month of listings must not all count as "new".
    import os, time
    monkeypatch.setattr(scout.dl, "_get_exchange", lambda: _FakeExchange({"BTC/USDC:USDC": _mkt()}))
    scout.detect_new_listings()   # cold start
    old = time.time() - (scout.STALE_SNAPSHOT_HOURS + 1) * 3600
    os.utime(scout.KNOWN_LISTINGS_PATH, (old, old))

    monkeypatch.setattr(scout.dl, "_get_exchange",
                        lambda: _FakeExchange({"BTC/USDC:USDC": _mkt(), "OLDNEW/USDC:USDC": _mkt()}))
    assert scout.detect_new_listings() == []
    assert "OLDNEW/USDC:USDC" in scout._load_known_listings()


def test_detect_stale_snapshot_still_returns_young_listings(redirected_listing_paths, monkeypatch):
    import os, time
    monkeypatch.setattr(scout.dl, "_get_exchange", lambda: _FakeExchange({"BTC/USDC:USDC": _mkt()}))
    scout.detect_new_listings()
    old = time.time() - (scout.STALE_SNAPSHOT_HOURS + 1) * 3600
    os.utime(scout.KNOWN_LISTINGS_PATH, (old, old))

    monkeypatch.setattr(scout, "_find_young_already_known",
                        lambda candidates: ["XTEN/USDC:USDC"] if "XTEN/USDC:USDC" in candidates else [])
    monkeypatch.setattr(scout.dl, "_get_exchange",
                        lambda: _FakeExchange({"BTC/USDC:USDC": _mkt(), "XTEN/USDC:USDC": _mkt()}))
    assert scout.detect_new_listings() == ["XTEN/USDC:USDC"]


def test_detect_falls_back_to_cached_markets_when_refresh_fails(redirected_listing_paths, monkeypatch):
    class _BoomReload(_FakeExchange):
        def load_markets(self, reload=False):
            raise RuntimeError("network down")

    monkeypatch.setattr(scout.dl, "_get_exchange", lambda: _BoomReload({"BTC/USDC:USDC": _mkt()}))
    assert scout.detect_new_listings() == []   # cold start still works off the cached list
    assert scout._load_known_listings() == {"BTC/USDC:USDC"}


def test_detect_archives_history_for_each_new_symbol(redirected_listing_paths, monkeypatch):
    archived = []
    monkeypatch.setattr(scout, "archive_listing_history", lambda symbol: archived.append(symbol))
    monkeypatch.setattr(scout.dl, "_get_exchange", lambda: _FakeExchange({"BTC/USDC:USDC": _mkt()}))
    scout.detect_new_listings()

    monkeypatch.setattr(scout.dl, "_get_exchange",
                        lambda: _FakeExchange({"BTC/USDC:USDC": _mkt(), "NEWCOIN/USDC:USDC": _mkt()}))
    scout.detect_new_listings()
    assert archived == ["NEWCOIN/USDC:USDC"]


# ============================================================
# _find_young_already_known
# ============================================================

@pytest.fixture
def redirected_log_only(tmp_path, monkeypatch):
    # Deliberately does NOT stub _find_young_already_known itself (unlike
    # redirected_listing_paths above) -- these tests exercise the real thing.
    monkeypatch.setattr(scout, "LOG_PATH", str(tmp_path / "log.csv"))


def test_find_young_skips_symbol_with_no_ticker_volume(redirected_log_only, monkeypatch):
    monkeypatch.setattr(scout.dl, "get_all_tickers", lambda: {"OLD/USDC:USDC": {"quoteVolume": 0}})
    assert scout._find_young_already_known({"OLD/USDC:USDC"}) == []


def test_find_young_flags_symbol_with_thin_daily_history(redirected_log_only, monkeypatch):
    monkeypatch.setattr(scout.dl, "get_all_tickers", lambda: {"THIN/USDC:USDC": {"quoteVolume": 1000}})
    monkeypatch.setattr(scout.dl, "fetch_ohlcv",
                        lambda symbol, period_days=10: pd.DataFrame({"close": [1.0, 2.0]}))
    young = scout._find_young_already_known({"THIN/USDC:USDC"})
    assert young == ["THIN/USDC:USDC"]


def test_find_young_ignores_symbol_with_established_history(redirected_log_only, monkeypatch):
    monkeypatch.setattr(scout.dl, "get_all_tickers", lambda: {"OLD/USDC:USDC": {"quoteVolume": 1000}})
    monkeypatch.setattr(scout.dl, "fetch_ohlcv",
                        lambda symbol, period_days=10: pd.DataFrame({"close": list(range(30))}))
    assert scout._find_young_already_known({"OLD/USDC:USDC"}) == []


def test_find_young_skips_symbol_already_tracked_in_log(redirected_log_only, monkeypatch):
    monkeypatch.setattr(scout.dl, "get_all_tickers", lambda: {"THIN/USDC:USDC": {"quoteVolume": 1000}})
    pd.DataFrame([{"symbol": "THIN/USDC:USDC", "status": "WATCHING"}]).to_csv(scout.LOG_PATH, index=False)
    young = scout._find_young_already_known({"THIN/USDC:USDC"})
    assert young == []


# ============================================================
# reconcile_open_bets
# ============================================================

@pytest.fixture
def redirected_log(tmp_path, monkeypatch):
    monkeypatch.setattr(scout, "LOG_PATH", str(tmp_path / "log.csv"))


def _live_args(live=True):
    return SimpleNamespace(live=live)


class _FakeBrokerStillOpen:
    def __init__(self, entry_px=2.0):
        self.entry_px = entry_px
        self.stop_calls = []
        self.cancel_calls = []

    def get_open_positions(self):
        return {"PONS": {"entry_px": self.entry_px}}

    def stop_loss(self, coin, is_sell, sz, px):
        self.stop_calls.append((coin, is_sell, sz, px))
        return {"response": {"data": {"statuses": [{"resting": {"oid": 55}}]}}}

    def cancel_order(self, coin, oid):
        self.cancel_calls.append((coin, oid))


def test_reconcile_empty_log_returns_empty_df(redirected_log):
    broker = _FakeBrokerStillOpen()
    result = scout.reconcile_open_bets(broker, _live_args())
    assert result.empty


def test_reconcile_still_open_corrects_entry_price_from_real_fill(redirected_log, monkeypatch):
    entered_at = (datetime.now(timezone.utc) - timedelta(hours=1)).isoformat()
    pd.DataFrame([{
        "symbol": "PONS/USDC:USDC", "coin": "PONS", "status": "OPEN", "closed": False,
        "entry_at": entered_at, "entry_price": 1.9, "size": 10.0, "peak_price": 1.9,
        "current_stop_px": 1.9 * (1 - scout.INITIAL_STOP_PCT),
    }]).to_csv(scout.LOG_PATH, index=False)

    broker = _FakeBrokerStillOpen(entry_px=2.0)   # real fill differs from logged estimate
    monkeypatch.setattr(scout.dl, "get_all_tickers", lambda: {"PONS/USDC:USDC": {"last": 2.0}})

    result = scout.reconcile_open_bets(broker, _live_args())
    row = result.iloc[0]
    assert row["entry_price"] == pytest.approx(2.0)
    assert row["peak_price"] == pytest.approx(2.0)   # re-based off the corrected entry


def test_reconcile_trailing_stop_ratchets_up_after_grace_period(redirected_log, monkeypatch):
    entered_at = (datetime.now(timezone.utc) - timedelta(hours=scout.TRAILING_GRACE_HOURS + 1)).isoformat()
    pd.DataFrame([{
        "symbol": "PONS/USDC:USDC", "coin": "PONS", "status": "OPEN", "closed": False,
        "entry_at": entered_at, "entry_price": 2.0, "size": 10.0, "peak_price": 2.0,
        "current_stop_px": 2.0 * (1 - scout.INITIAL_STOP_PCT),
    }]).to_csv(scout.LOG_PATH, index=False)

    broker = _FakeBrokerStillOpen(entry_px=2.0)
    monkeypatch.setattr(scout.dl, "get_all_tickers", lambda: {"PONS/USDC:USDC": {"last": 4.0}})   # doubled

    result = scout.reconcile_open_bets(broker, _live_args())
    expected_stop = 4.0 * (1 - scout.TRAILING_STOP_PCT)
    assert result.iloc[0]["current_stop_px"] == pytest.approx(expected_stop)
    assert len(broker.stop_calls) == 1
    assert broker.stop_calls[0][3] == pytest.approx(expected_stop)


def test_reconcile_within_grace_period_does_not_tighten_stop(redirected_log, monkeypatch):
    entered_at = (datetime.now(timezone.utc) - timedelta(hours=1)).isoformat()   # well inside grace
    initial_stop = 2.0 * (1 - scout.INITIAL_STOP_PCT)
    pd.DataFrame([{
        "symbol": "PONS/USDC:USDC", "coin": "PONS", "status": "OPEN", "closed": False,
        "entry_at": entered_at, "entry_price": 2.0, "size": 10.0, "peak_price": 2.0,
        "current_stop_px": initial_stop,
    }]).to_csv(scout.LOG_PATH, index=False)

    broker = _FakeBrokerStillOpen(entry_px=2.0)
    monkeypatch.setattr(scout.dl, "get_all_tickers", lambda: {"PONS/USDC:USDC": {"last": 4.0}})

    result = scout.reconcile_open_bets(broker, _live_args())
    assert result.iloc[0]["current_stop_px"] == pytest.approx(initial_stop)   # unchanged
    assert result.iloc[0]["peak_price"] == pytest.approx(4.0)   # but peak still tracked
    assert broker.stop_calls == []   # no order placed -- stop never actually moved


class _FakeBrokerClosedWithFills:
    def __init__(self, fills):
        self.fills = fills

    def get_open_positions(self):
        return {}

    def get_fills_since(self, coin, entry_ts_ms):
        return self.fills


def test_reconcile_closed_position_computes_realized_pnl(redirected_log):
    entered_at = (datetime.now(timezone.utc) - timedelta(hours=2)).isoformat()
    pd.DataFrame([{
        "symbol": "PONS/USDC:USDC", "coin": "PONS", "status": "OPEN", "closed": False,
        "entry_at": entered_at, "entry_price": 2.0, "size": 10.0, "peak_price": 2.5,
        "current_stop_px": 1.8,
    }]).to_csv(scout.LOG_PATH, index=False)

    fills = [
        {"dir": "Close Long", "closedPnl": "5.0", "sz": "6.0", "px": "2.3", "time": 1700000000000},
        {"dir": "Close Long", "closedPnl": "2.0", "sz": "4.0", "px": "2.2", "time": 1700000001000},
    ]
    broker = _FakeBrokerClosedWithFills(fills)
    result = scout.reconcile_open_bets(broker, _live_args())
    row = result.iloc[0]
    assert row["closed"] == True
    assert row["realized_pnl"] == pytest.approx(7.0)
    assert row["exit_price"] == pytest.approx((2.3 * 6.0 + 2.2 * 4.0) / 10.0)


class _FakeBrokerNeverFilled:
    def __init__(self):
        self.cancelled = []

    def get_open_positions(self):
        return {}

    def get_fills_since(self, coin, entry_ts_ms):
        return []

    def get_open_orders(self):
        return [{"coin": "PONS", "oid": 77}]

    def cancel_order(self, coin, oid):
        self.cancelled.append((coin, oid))


def test_reconcile_stale_never_filled_entry_expired_and_cancelled(redirected_log):
    stale_at = (datetime.now(timezone.utc) - timedelta(minutes=scout.STALE_ENTRY_MINUTES + 5)).isoformat()
    pd.DataFrame([{
        "symbol": "PONS/USDC:USDC", "coin": "PONS", "status": "OPEN", "closed": False,
        "entry_at": stale_at, "entry_price": 2.0, "size": 10.0, "peak_price": 2.0,
        "current_stop_px": 1.4,
    }]).to_csv(scout.LOG_PATH, index=False)

    broker = _FakeBrokerNeverFilled()
    result = scout.reconcile_open_bets(broker, _live_args(live=True))
    row = result.iloc[0]
    assert row["status"] == "EXPIRED"
    assert row["closed"] == True
    assert broker.cancelled == [("PONS", 77)]


def test_reconcile_not_yet_stale_never_filled_entry_stays_open(redirected_log):
    fresh_at = (datetime.now(timezone.utc) - timedelta(minutes=1)).isoformat()
    pd.DataFrame([{
        "symbol": "PONS/USDC:USDC", "coin": "PONS", "status": "OPEN", "closed": False,
        "entry_at": fresh_at, "entry_price": 2.0, "size": 10.0, "peak_price": 2.0,
        "current_stop_px": 1.4,
    }]).to_csv(scout.LOG_PATH, index=False)

    broker = _FakeBrokerNeverFilled()
    result = scout.reconcile_open_bets(broker, _live_args(live=True))
    row = result.iloc[0]
    assert row["status"] == "OPEN"
    assert bool(row["closed"]) is False


# ============================================================
# try_enter
# ============================================================

class _FakeBrokerEntry:
    def __init__(self, mapping=None, bid_ask=(1.9, 1.95), size_ok=True, entry_resp=None, held=None):
        self.mapping = mapping or {"NEW": "NEW"}
        self.bid_ask = bid_ask
        self.size_ok = size_ok
        self.entry_resp = entry_resp
        self.held = held or {}
        self.bracket_calls = []

    def resolve_native_coin(self, naive_coin):
        return self.mapping[naive_coin]

    def get_open_positions(self):
        if self.held == "boom":
            raise RuntimeError("api down")
        return self.held

    def round_size(self, coin, qty):
        return qty if self.size_ok else 0.0

    def get_best_bid_ask(self, coin):
        return self.bid_ask

    def bracket_entry(self, coin, is_buy, sz, chase_px, initial_stop):
        self.bracket_calls.append((coin, is_buy, sz, chase_px, initial_stop))
        return self.entry_resp


def test_try_enter_no_coin_mapping_is_skipped():
    broker = _FakeBrokerEntry(mapping={})
    result = scout.try_enter(broker, "NOPE/USDC:USDC", 2.0, _live_args(live=False), pd.DataFrame())
    assert result["status"] == "SKIPPED"
    assert result["coin"] is None


def test_try_enter_dedup_skips_when_already_open():
    broker = _FakeBrokerEntry()
    log_df = pd.DataFrame([{"symbol": "NEW/USDC:USDC", "status": "OPEN", "closed": False}])
    result = scout.try_enter(broker, "NEW/USDC:USDC", 2.0, _live_args(live=False), log_df)
    assert result["status"] == "SKIPPED_ALREADY_BET"


def test_try_enter_skips_coin_account_already_holds():
    # XTEN 2026-10-27: the user's manual position must not get a Scout lot stacked on it.
    broker = _FakeBrokerEntry(held={"NEW": {"szi": 71.0}})
    result = scout.try_enter(broker, "NEW/USDC:USDC", 2.0, _live_args(live=True), pd.DataFrame())
    assert result["status"] == "SKIPPED_ALREADY_HELD"
    assert broker.bracket_calls == []


def test_try_enter_position_lookup_failure_waits_instead_of_entering():
    broker = _FakeBrokerEntry(held="boom")
    result = scout.try_enter(broker, "NEW/USDC:USDC", 2.0, _live_args(live=True), pd.DataFrame())
    assert result["status"] == "WATCHING"
    assert broker.bracket_calls == []


def test_try_enter_dedup_check_with_missing_closed_column(redirected_log):
    # Regression: log_df.get("closed", False) used to return a bare scalar
    # (not a Series) when the column was missing, and bool has no .fillna()
    # -- this raised AttributeError outright rather than misbehaving
    # silently. Confirms the fix: a DRY_RUN row with no "closed" column at
    # all is still treated as an existing bet, no crash.
    broker = _FakeBrokerEntry()
    log_df = pd.DataFrame([{"symbol": "NEW/USDC:USDC", "status": "DRY_RUN"}])   # no "closed" col
    result = scout.try_enter(broker, "NEW/USDC:USDC", 2.0, _live_args(live=False), log_df)
    assert result["status"] == "SKIPPED_ALREADY_BET"


def test_try_enter_bucket_full_is_skipped():
    broker = _FakeBrokerEntry()
    log_df = pd.DataFrame([{"symbol": "OTHER/USDC:USDC", "status": "OPEN", "closed": False,
                            "size": scout.BUCKET_CAP_USD, "entry_price": 1.0}])
    result = scout.try_enter(broker, "NEW/USDC:USDC", 2.0, _live_args(live=False), log_df)
    assert result["status"] == "SKIPPED_BUCKET_FULL"


def test_try_enter_wide_spread_is_watching_not_skipped():
    broker = _FakeBrokerEntry(bid_ask=(1.0, 1.5))   # 50% spread, way over MAX_SPREAD_PCT
    result = scout.try_enter(broker, "NEW/USDC:USDC", 1.2, _live_args(live=False), pd.DataFrame())
    assert result["status"] == "WATCHING"


def test_try_enter_size_rounds_to_zero_is_skipped():
    broker = _FakeBrokerEntry(size_ok=False)
    result = scout.try_enter(broker, "NEW/USDC:USDC", 2.0, _live_args(live=False), pd.DataFrame())
    assert result["status"] == "SKIPPED"
    assert "size rounds to 0" in result["detail"]


def test_try_enter_dry_run_does_not_call_broker_bracket_entry():
    broker = _FakeBrokerEntry()
    result = scout.try_enter(broker, "NEW/USDC:USDC", 2.0, _live_args(live=False), pd.DataFrame())
    assert result["status"] == "DRY_RUN"
    assert broker.bracket_calls == []


def test_try_enter_live_success_parses_stop_loss_oid():
    entry_resp = {"response": {"data": {"statuses": [
        {"filled": {"oid": 111}},
        {"resting": {"oid": 222}},
    ]}}}
    broker = _FakeBrokerEntry(entry_resp=entry_resp)
    result = scout.try_enter(broker, "NEW/USDC:USDC", 2.0, _live_args(live=True), pd.DataFrame())
    assert result["status"] == "OPEN"
    assert result["sl_oid"] == 222
    assert len(broker.bracket_calls) == 1


def test_try_enter_live_top_level_err_response_is_error_not_open():
    broker = _FakeBrokerEntry(entry_resp={"status": "err", "response": "unauthorized agent wallet"})
    result = scout.try_enter(broker, "NEW/USDC:USDC", 2.0, _live_args(live=True), pd.DataFrame())
    assert result["status"] == "ERROR"
    assert "unauthorized agent wallet" in result["detail"]


def test_try_enter_live_status_level_error_is_error_not_open():
    entry_resp = {"response": {"data": {"statuses": [{"error": "insufficient margin"}]}}}
    broker = _FakeBrokerEntry(entry_resp=entry_resp)
    result = scout.try_enter(broker, "NEW/USDC:USDC", 2.0, _live_args(live=True), pd.DataFrame())
    assert result["status"] == "ERROR"
    assert "insufficient margin" in result["detail"]


# ============================================================
# Entry age gate (2026-10-27: don't buy XTEN ~20h / +72% after launch)
# ============================================================

class _CandleExchange:
    def __init__(self, first_bar_hours_ago=None, boom=False):
        self.first_bar_hours_ago = first_bar_hours_ago
        self.boom = boom

    def fetch_ohlcv(self, symbol, timeframe="1h", limit=200):
        if self.boom:
            raise RuntimeError("api down")
        if self.first_bar_hours_ago is None:
            return []
        import time
        t0 = int((time.time() - self.first_bar_hours_ago * 3600) * 1000)
        return [[t0, 1, 1, 1, 1, 1]]


def test_age_gate_allows_fresh_listing(monkeypatch):
    monkeypatch.setattr(scout.dl, "_get_exchange", lambda: _CandleExchange(first_bar_hours_ago=0.5))
    assert scout._entry_age_gate("NEW/USDC:USDC") is None


def test_age_gate_allows_listing_with_no_candles_yet(monkeypatch):
    monkeypatch.setattr(scout.dl, "_get_exchange", lambda: _CandleExchange(first_bar_hours_ago=None))
    assert scout._entry_age_gate("NEW/USDC:USDC") is None


def test_age_gate_skips_listing_past_entry_window(monkeypatch):
    monkeypatch.setattr(scout.dl, "_get_exchange", lambda: _CandleExchange(first_bar_hours_ago=20))
    gate = scout._entry_age_gate("XTEN/USDC:USDC")
    assert gate["status"] == "SKIPPED_TOO_OLD"


def test_age_gate_failure_waits_instead_of_entering(monkeypatch):
    monkeypatch.setattr(scout.dl, "_get_exchange", lambda: _CandleExchange(boom=True))
    assert scout._entry_age_gate("NEW/USDC:USDC")["status"] == "WATCHING"


def _open_row_past_grace(sl_oid=11):
    entered_at = (datetime.now(timezone.utc) - timedelta(hours=scout.TRAILING_GRACE_HOURS + 1)).isoformat()
    pd.DataFrame([{
        "symbol": "PONS/USDC:USDC", "coin": "PONS", "status": "OPEN", "closed": False,
        "entry_at": entered_at, "entry_price": 2.0, "size": 10.0, "peak_price": 2.0,
        "current_stop_px": 2.0 * (1 - scout.INITIAL_STOP_PCT), "sl_oid": sl_oid,
    }]).to_csv(scout.LOG_PATH, index=False)


def test_trailed_stop_oid_is_tracked_so_the_next_trail_cancels_it(redirected_log, monkeypatch):
    # 2026-11-06 audit: sl_oid was never updated after a trail, so the 2nd
    # trail cancelled an already-gone oid and left the 1st trailed stop resting.
    _open_row_past_grace(sl_oid=11)
    broker = _FakeBrokerStillOpen(entry_px=2.0)
    monkeypatch.setattr(scout.dl, "get_all_tickers", lambda: {"PONS/USDC:USDC": {"last": 4.0}})
    result = scout.reconcile_open_bets(broker, _live_args())
    assert broker.cancel_calls == [("PONS", 11)]
    assert int(result.iloc[0]["sl_oid"]) == 55


def test_rejected_trailed_stop_keeps_old_stop(redirected_log, monkeypatch):
    _open_row_past_grace(sl_oid=11)
    broker = _FakeBrokerStillOpen(entry_px=2.0)
    broker.stop_loss = lambda coin, is_sell, sz, px: {
        "status": "ok", "response": {"data": {"statuses": [{"error": "rejected"}]}}}
    monkeypatch.setattr(scout.dl, "get_all_tickers", lambda: {"PONS/USDC:USDC": {"last": 4.0}})
    result = scout.reconcile_open_bets(broker, _live_args())
    assert broker.cancel_calls == []
    assert result.iloc[0]["current_stop_px"] == pytest.approx(2.0 * (1 - scout.INITIAL_STOP_PCT))
    assert int(result.iloc[0]["sl_oid"]) == 11
