"""
Unit tests for data_loader.py -- previously the largest untested module in
the suite (923 lines) despite feeding OHLCV/funding/universe data into
every other script. Network calls (_get_exchange, ccxt fetches) are always
monkeypatched -- no live network needed to run these. Cache-touching
functions get CACHE_DIR/specific paths redirected to tmp_path so tests
never read or write the suite's real .cache/ directory.
"""
import importlib
import os
import time

import numpy as np
import pandas as pd
import pytest
import ccxt

dl = importlib.import_module("data_loader")


# ============================================================
# price_decimals / format_price
# ============================================================

def test_price_decimals_majors_get_two():
    assert dl.price_decimals(65000.0) == 2
    assert dl.price_decimals(1.0) == 2


def test_price_decimals_sub_dollar_scales_with_magnitude():
    # ~4 significant figures, not a flat round(x, 2) that would collapse
    # a sub-cent token's entry and stop-loss to the same price.
    assert dl.price_decimals(0.0316) == 5
    assert dl.price_decimals(0.02166) == 5


def test_price_decimals_capped_at_eight():
    assert dl.price_decimals(0.0000000001) == 8


def test_price_decimals_zero_is_two():
    assert dl.price_decimals(0.0) == 2


def test_format_price_uses_computed_decimals():
    assert dl.format_price(65000.0) == "$65,000.00"
    assert dl.format_price(0.0316) == "$0.03160"


# ============================================================
# load_json_cache / save_json_cache / get_or_refresh_cache
# ============================================================

def test_load_json_cache_missing_file_returns_empty_dict(tmp_path):
    assert dl.load_json_cache(str(tmp_path / "nope.json")) == {}


def test_load_json_cache_corrupt_file_returns_empty_dict(tmp_path):
    p = tmp_path / "bad.json"
    p.write_text("{not valid json")
    assert dl.load_json_cache(str(p)) == {}


def test_save_then_load_json_cache_roundtrips(tmp_path):
    p = str(tmp_path / "c.json")
    dl.save_json_cache(p, {"a": 1})
    assert dl.load_json_cache(p) == {"a": 1}


def test_save_json_cache_failure_is_non_fatal(tmp_path, monkeypatch):
    # Directory that doesn't exist -- open() raises, must not propagate.
    dl.save_json_cache(str(tmp_path / "no_such_dir" / "c.json"), {"a": 1})


def test_get_or_refresh_cache_whole_file_mode_calls_compute_once(tmp_path):
    p = str(tmp_path / "c.json")
    calls = []
    def compute():
        calls.append(1)
        return "computed-value"
    assert dl.get_or_refresh_cache(p, ttl_hours=1.0, compute_fn=compute) == "computed-value"
    assert dl.get_or_refresh_cache(p, ttl_hours=1.0, compute_fn=compute) == "computed-value"
    assert len(calls) == 1   # second call served from cache, not recomputed


def test_get_or_refresh_cache_per_key_mode_isolates_keys(tmp_path):
    p = str(tmp_path / "c.json")
    dl.get_or_refresh_cache(p, ttl_hours=1.0, compute_fn=lambda: "A", key="btc")
    dl.get_or_refresh_cache(p, ttl_hours=1.0, compute_fn=lambda: "B", key="eth")
    assert dl.get_or_refresh_cache(p, ttl_hours=1.0, compute_fn=lambda: "stale", key="btc") == "A"
    assert dl.get_or_refresh_cache(p, ttl_hours=1.0, compute_fn=lambda: "stale", key="eth") == "B"


def test_get_or_refresh_cache_expired_ttl_recomputes(tmp_path):
    p = str(tmp_path / "c.json")
    # Pre-seed an entry timestamped far in the past.
    stale_ts = time.time() - 10 * 3600
    dl.save_json_cache(p, {"ts": stale_ts, "value": "old"})
    result = dl.get_or_refresh_cache(p, ttl_hours=1.0, compute_fn=lambda: "new")
    assert result == "new"


# ============================================================
# cache path / validity / clear_cache
# ============================================================

def test_cache_path_is_deterministic_and_symbol_safe():
    p1 = dl._cache_path("BTC/USDC:USDC", 365)
    p2 = dl._cache_path("BTC/USDC:USDC", 365)
    assert p1 == p2
    assert "/" not in os.path.basename(p1) and ":" not in os.path.basename(p1)


def test_cache_path_differs_by_period_days():
    assert dl._cache_path("BTC/USDC:USDC", 365) != dl._cache_path("BTC/USDC:USDC", 30)


def test_cache_valid_missing_file_is_false(tmp_path):
    assert dl._cache_valid(str(tmp_path / "nope.parquet")) is False


def test_cache_valid_fresh_file_is_true(tmp_path):
    p = tmp_path / "f.parquet"
    p.write_text("x")
    assert dl._cache_valid(str(p), max_age_hours=12.0) is True


def test_cache_valid_old_file_is_false(tmp_path):
    p = tmp_path / "f.parquet"
    p.write_text("x")
    old = time.time() - 13 * 3600
    os.utime(str(p), (old, old))
    assert dl._cache_valid(str(p), max_age_hours=12.0) is False


def test_clear_cache_removes_only_parquet_files(tmp_path, monkeypatch):
    monkeypatch.setattr(dl, "CACHE_DIR", str(tmp_path))
    (tmp_path / "a.parquet").write_text("x")
    (tmp_path / "keep.json").write_text("{}")
    dl.clear_cache()
    remaining = os.listdir(tmp_path)
    assert remaining == ["keep.json"]


# ============================================================
# _try_cache_write -- warn-once behavior
# ============================================================

@pytest.fixture(autouse=True)
def _reset_cache_write_warned(monkeypatch):
    # Module-level flag persists across the whole process otherwise --
    # every test needs a clean slate to actually exercise "warn once".
    monkeypatch.setattr(dl, "_cache_write_warned", False)


def test_try_cache_write_success_no_warning(tmp_path, capsys):
    df = pd.DataFrame({"a": [1, 2]})
    dl._try_cache_write(df, str(tmp_path / "ok.parquet"))
    assert "WARNING" not in capsys.readouterr().out


def test_try_cache_write_failure_warns_once_not_twice(tmp_path, capsys, monkeypatch):
    class _BoomDF:
        def to_parquet(self, path):
            raise OSError("no pyarrow")
    dl._try_cache_write(_BoomDF(), str(tmp_path / "x.parquet"))
    dl._try_cache_write(_BoomDF(), str(tmp_path / "x.parquet"))
    out = capsys.readouterr().out
    assert out.count("WARNING") == 1


# ============================================================
# _fetch_with_retry
# ============================================================

def test_fetch_with_retry_succeeds_first_try():
    assert dl._fetch_with_retry(lambda: "ok") == "ok"


def test_fetch_with_retry_recovers_after_transient_network_errors(monkeypatch):
    monkeypatch.setattr(dl.time, "sleep", lambda s: None)
    calls = {"n": 0}
    def flaky():
        calls["n"] += 1
        if calls["n"] < 3:
            raise ccxt.RateLimitExceeded("429")
        return "recovered"
    assert dl._fetch_with_retry(flaky, max_retries=4) == "recovered"
    assert calls["n"] == 3


def test_fetch_with_retry_raises_last_exception_after_exhausting_retries(monkeypatch):
    monkeypatch.setattr(dl.time, "sleep", lambda s: None)
    def always_fails():
        raise ccxt.NetworkError("still down")
    with pytest.raises(ccxt.NetworkError):
        dl._fetch_with_retry(always_fails, max_retries=3)


def test_fetch_with_retry_does_not_catch_non_network_errors(monkeypatch):
    def boom():
        raise ValueError("not a network issue")
    with pytest.raises(ValueError):
        dl._fetch_with_retry(boom)


# ============================================================
# get_all_tickers -- TTL in-memory cache
# ============================================================

class _FakeExchangeTickers:
    def __init__(self, markets, tickers):
        self.markets = markets
        self._tickers = tickers
        self.fetch_calls = 0

    def fetch_tickers(self, symbols):
        self.fetch_calls += 1
        return {s: self._tickers[s] for s in symbols}


@pytest.fixture
def fresh_ticker_cache(monkeypatch):
    monkeypatch.setattr(dl, "_ticker_cache", {"data": None, "ts": 0.0})


def test_get_all_tickers_filters_to_native_crypto_swaps_only(fresh_ticker_cache, monkeypatch):
    ex = _FakeExchangeTickers(
        markets={
            "BTC/USDC:USDC": {"swap": True},
            "XYZ-TSLA/USDC:USDC": {"swap": True},   # tokenized equity, hyphenated base -- excluded
            "BTC/USDC": {"swap": False},            # spot, not swap -- excluded
        },
        tickers={"BTC/USDC:USDC": {"last": 65000}},
    )
    monkeypatch.setattr(dl, "_get_exchange", lambda: ex)
    tickers = dl.get_all_tickers()
    assert list(tickers.keys()) == ["BTC/USDC:USDC"]


def test_get_all_tickers_reuses_cache_within_ttl(fresh_ticker_cache, monkeypatch):
    ex = _FakeExchangeTickers(markets={"BTC/USDC:USDC": {"swap": True}},
                              tickers={"BTC/USDC:USDC": {"last": 1}})
    monkeypatch.setattr(dl, "_get_exchange", lambda: ex)
    dl.get_all_tickers(ttl=90.0)
    dl.get_all_tickers(ttl=90.0)
    assert ex.fetch_calls == 1


def test_get_all_tickers_refetches_after_ttl_expires(fresh_ticker_cache, monkeypatch):
    ex = _FakeExchangeTickers(markets={"BTC/USDC:USDC": {"swap": True}},
                              tickers={"BTC/USDC:USDC": {"last": 1}})
    monkeypatch.setattr(dl, "_get_exchange", lambda: ex)
    real_time = time.time
    clock = {"t": real_time()}
    monkeypatch.setattr(dl.time, "time", lambda: clock["t"])
    dl.get_all_tickers(ttl=90.0)
    clock["t"] += 91.0
    dl.get_all_tickers(ttl=90.0)
    assert ex.fetch_calls == 2


# ============================================================
# get_top_universe
# ============================================================

def _ticker_row(prev, last, qvol):
    return {"previousClose": prev, "last": last, "quoteVolume": qvol}


def test_get_top_universe_all_liquid_filters_by_min_quote_vol(monkeypatch):
    monkeypatch.setattr(dl, "get_all_tickers", lambda: {
        "BTC/USDC:USDC": _ticker_row(100, 110, 5_000_000),
        "THIN/USDC:USDC": _ticker_row(1, 1.1, 100),   # below min_quote_vol
    })
    universe = dl.get_top_universe(min_quote_vol=1_000_000, all_liquid=True)
    assert universe == {"BTC": "BTC/USDC:USDC"}


def test_get_top_universe_skips_rows_missing_price_fields(monkeypatch):
    monkeypatch.setattr(dl, "get_all_tickers", lambda: {
        "BTC/USDC:USDC": _ticker_row(100, 110, 5_000_000),
        "NOPREV/USDC:USDC": {"previousClose": None, "last": 5, "quoteVolume": 5_000_000},
    })
    universe = dl.get_top_universe(min_quote_vol=1_000_000, all_liquid=True)
    assert universe == {"BTC": "BTC/USDC:USDC"}


def test_get_top_universe_raises_when_nothing_qualifies(monkeypatch):
    monkeypatch.setattr(dl, "get_all_tickers", lambda: {
        "THIN/USDC:USDC": _ticker_row(1, 1.1, 100),
    })
    with pytest.raises(RuntimeError):
        dl.get_top_universe(min_quote_vol=1_000_000, all_liquid=True)


def test_get_top_universe_narrow_mode_ranks_gainers_and_backfills_volume(monkeypatch):
    monkeypatch.setattr(dl, "get_all_tickers", lambda: {
        "A/USDC:USDC": _ticker_row(100, 150, 1_000_000),   # +50% gainer, low volume
        "B/USDC:USDC": _ticker_row(100, 101, 9_000_000),   # top volume, flat price
        "C/USDC:USDC": _ticker_row(100, 99, 8_000_000),    # 2nd volume, down
    })
    universe = dl.get_top_universe(n_gainers=1, n_volume=1, min_quote_vol=1_000_000, all_liquid=False)
    # Top gainer (A) always included; backfilled by volume rank until n_gainers+n_volume=2 total.
    assert universe == {"A": "A/USDC:USDC", "B": "B/USDC:USDC"}


# ============================================================
# _save_last_universe / _load_last_universe
# ============================================================

def test_last_universe_roundtrip(tmp_path, monkeypatch):
    monkeypatch.setattr(dl, "LAST_UNIVERSE_CACHE_PATH", str(tmp_path / "last.json"))
    dl._save_last_universe({"BTC": "BTC/USDC:USDC"})
    symbols, age_hours = dl._load_last_universe()
    assert symbols == {"BTC": "BTC/USDC:USDC"}
    assert age_hours < 0.01


def test_load_last_universe_missing_file_returns_none_none(tmp_path, monkeypatch):
    monkeypatch.setattr(dl, "LAST_UNIVERSE_CACHE_PATH", str(tmp_path / "nope.json"))
    symbols, age_hours = dl._load_last_universe()
    assert symbols is None and age_hours is None


# ============================================================
# log_universe_snapshot -- append-only, dedup on unchanged set
# ============================================================

def test_log_universe_snapshot_writes_first_row(tmp_path, monkeypatch):
    path = str(tmp_path / "universe.csv")
    monkeypatch.setattr(dl, "UNIVERSE_SNAPSHOT_LOG_PATH", path)
    dl.log_universe_snapshot(["BTC/USDC:USDC", "ETH/USDC:USDC"])
    df = pd.read_csv(path)
    assert len(df) == 1
    assert df.iloc[0]["n_tickers"] == 2


def test_log_universe_snapshot_skips_write_when_set_unchanged(tmp_path, monkeypatch):
    path = str(tmp_path / "universe.csv")
    monkeypatch.setattr(dl, "UNIVERSE_SNAPSHOT_LOG_PATH", path)
    dl.log_universe_snapshot(["BTC/USDC:USDC", "ETH/USDC:USDC"])
    dl.log_universe_snapshot(["ETH/USDC:USDC", "BTC/USDC:USDC"])   # same set, different order
    df = pd.read_csv(path)
    assert len(df) == 1


def test_log_universe_snapshot_appends_when_set_changes(tmp_path, monkeypatch):
    path = str(tmp_path / "universe.csv")
    monkeypatch.setattr(dl, "UNIVERSE_SNAPSHOT_LOG_PATH", path)
    dl.log_universe_snapshot(["BTC/USDC:USDC"])
    dl.log_universe_snapshot(["BTC/USDC:USDC", "ETH/USDC:USDC"])
    df = pd.read_csv(path)
    assert len(df) == 2


# ============================================================
# fetch_ohlcv
# ============================================================

def _raw_ohlcv(n=40, start_ms=1_700_000_000_000, step_ms=86_400_000, start_price=100.0):
    rows = []
    price = start_price
    for i in range(n):
        price *= 1.01
        rows.append([start_ms + i * step_ms, price, price * 1.01, price * 0.99, price, 1000.0])
    return rows


class _FakeExchangeOHLCV:
    def __init__(self, raw):
        self.raw = raw
        self.calls = []

    def fetch_ohlcv(self, symbol, timeframe=None, limit=None):
        self.calls.append((symbol, timeframe, limit))
        return self.raw


@pytest.fixture
def redirected_cache_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(dl, "CACHE_DIR", str(tmp_path))


def test_fetch_ohlcv_fresh_fetch_computes_derived_columns(redirected_cache_dir, monkeypatch):
    ex = _FakeExchangeOHLCV(_raw_ohlcv(40))
    monkeypatch.setattr(dl, "_get_exchange", lambda: ex)
    df = dl.fetch_ohlcv("BTC/USDC:USDC", period_days=40, use_cache=False)
    assert df is not None
    for col in ("open", "high", "low", "close", "volume", "log_return", "simple_return", "volatility_20d"):
        assert col in df.columns
    assert isinstance(df.index, pd.DatetimeIndex)


def test_fetch_ohlcv_insufficient_bars_returns_none(redirected_cache_dir, monkeypatch):
    ex = _FakeExchangeOHLCV(_raw_ohlcv(10))   # < 30 minimum
    monkeypatch.setattr(dl, "_get_exchange", lambda: ex)
    assert dl.fetch_ohlcv("BTC/USDC:USDC", use_cache=False) is None


def test_fetch_ohlcv_exchange_exception_returns_none_not_raises(redirected_cache_dir, monkeypatch):
    def _raise():
        raise RuntimeError("exchange down")
    monkeypatch.setattr(dl, "_get_exchange", _raise)
    assert dl.fetch_ohlcv("BTC/USDC:USDC", use_cache=False) is None


def test_fetch_ohlcv_reads_from_valid_cache_without_hitting_exchange(redirected_cache_dir, monkeypatch):
    def _boom():
        raise AssertionError("should not fetch -- cache should have served this")
    monkeypatch.setattr(dl, "_get_exchange", _boom)

    cpath = dl._cache_path("BTC/USDC:USDC", 365)
    seeded = pd.DataFrame({"close": [1.0, 2.0, 3.0]},
                          index=pd.date_range("2026-01-01", periods=3))
    seeded.to_parquet(cpath)

    df = dl.fetch_ohlcv("BTC/USDC:USDC", period_days=365, use_cache=True)
    assert list(df["close"]) == [1.0, 2.0, 3.0]


def test_fetch_ohlcv_writes_cache_after_fresh_fetch(redirected_cache_dir, monkeypatch):
    ex = _FakeExchangeOHLCV(_raw_ohlcv(40))
    monkeypatch.setattr(dl, "_get_exchange", lambda: ex)
    dl.fetch_ohlcv("BTC/USDC:USDC", period_days=40, use_cache=True)
    assert os.path.exists(dl._cache_path("BTC/USDC:USDC", 40))


def test_fetch_ohlcv_drops_non_positive_close_rows(redirected_cache_dir, monkeypatch):
    raw = _raw_ohlcv(40)
    raw[5][4] = 0.0   # zero close on one bar
    ex = _FakeExchangeOHLCV(raw)
    monkeypatch.setattr(dl, "_get_exchange", lambda: ex)
    df = dl.fetch_ohlcv("BTC/USDC:USDC", period_days=40, use_cache=False)
    assert (df["close"] > 0).all()


# ============================================================
# load_all_assets -- min_rows filtering
# ============================================================

def test_load_all_assets_skips_symbols_under_min_rows(monkeypatch):
    good = pd.DataFrame({"close": list(range(100))})
    short = pd.DataFrame({"close": list(range(5))})
    def fake_fetch(symbol, period_days, use_cache=True):
        return good if symbol == "BTC/USDC:USDC" else short
    monkeypatch.setattr(dl, "fetch_ohlcv", fake_fetch)
    assets = dl.load_all_assets(symbols={"BTC": "BTC/USDC:USDC", "SHORT": "SHORT/USDC:USDC"},
                                period_days=100, min_rows=60, verbose=False)
    assert list(assets.keys()) == ["BTC"]


def test_load_all_assets_skips_symbols_that_fail_entirely(monkeypatch):
    monkeypatch.setattr(dl, "fetch_ohlcv", lambda symbol, period_days, use_cache=True: None)
    assets = dl.load_all_assets(symbols={"BTC": "BTC/USDC:USDC"}, min_rows=60, verbose=False)
    assert assets == {}


# ============================================================
# fetch_intraday
# ============================================================

def test_fetch_intraday_insufficient_bars_returns_none(redirected_cache_dir, monkeypatch):
    ex = _FakeExchangeOHLCV(_raw_ohlcv(5, step_ms=60_000))   # < 20 minimum
    monkeypatch.setattr(dl, "_get_exchange", lambda: ex)
    assert dl.fetch_intraday("BTC/USDC:USDC", interval="5m", use_cache=False) is None


def test_fetch_intraday_computes_vwap_column(redirected_cache_dir, monkeypatch):
    ex = _FakeExchangeOHLCV(_raw_ohlcv(30, step_ms=300_000))
    monkeypatch.setattr(dl, "_get_exchange", lambda: ex)
    df = dl.fetch_intraday("BTC/USDC:USDC", interval="5m", use_cache=False)
    assert "vwap" in df.columns
    assert df["vwap"].notna().all()


def test_fetch_intraday_explicit_limit_overrides_computed_one(redirected_cache_dir, monkeypatch):
    ex = _FakeExchangeOHLCV(_raw_ohlcv(30, step_ms=300_000))
    monkeypatch.setattr(dl, "_get_exchange", lambda: ex)
    dl.fetch_intraday("BTC/USDC:USDC", interval="5m", use_cache=False, limit=42)
    assert ex.calls[0][2] == 42


# ============================================================
# fetch_intraday_full_history -- pagination
# ============================================================

class _FakePaginatedExchange:
    """Returns `pages` in sequence regardless of `since` -- caller-supplied
    pages already encode the stopping condition being tested (a short
    final page, or last_ts <= since)."""
    def __init__(self, pages):
        self.pages = list(pages)
        self.calls = 0

    def fetch_ohlcv(self, symbol, timeframe=None, since=None, limit=None):
        self.calls += 1
        if self.calls > len(self.pages):
            return []
        return self.pages[self.calls - 1]


def test_fetch_intraday_full_history_stops_on_short_final_page(redirected_cache_dir, monkeypatch):
    # start_ms deliberately RECENT (well after the "since" cursor the real
    # code computes as time.time() - since_days_ago*86400) -- otherwise
    # last_ts <= since triggers the OTHER stopping condition on page 1
    # before the short-page one being tested ever gets exercised.
    recent_start = int(time.time() * 1000) - 30 * 86_400_000
    full_page = _raw_ohlcv(1000, start_ms=recent_start, step_ms=3_600_000)
    short_page = _raw_ohlcv(200, start_ms=full_page[-1][0] + 3_600_000, step_ms=3_600_000)
    ex = _FakePaginatedExchange([full_page, short_page])
    monkeypatch.setattr(dl, "_get_exchange", lambda: ex)
    df = dl.fetch_intraday_full_history("BTC/USDC:USDC", interval="1h", use_cache=False)
    assert df is not None
    assert ex.calls == 2   # stopped after the short page, no 3rd call


def test_fetch_intraday_full_history_respects_max_calls_safety_cap(redirected_cache_dir, monkeypatch):
    # Every page full-length (1000 bars, so len(batch) < 1000 never fires)
    # AND each page picks up chronologically where the last one left off
    # (so last_ts keeps advancing past `since`, which the real code
    # reassigns to last_ts + 1 after every call) -- the fake must actually
    # behave like real since-cursor pagination here, or the same-page-
    # repeated shape makes last_ts <= since fire and stop it early for a
    # reason unrelated to what this test is checking.
    recent_start = int(time.time() * 1000) - 30 * 86_400_000
    pages = []
    cursor = recent_start
    for _ in range(10):
        pages.append(_raw_ohlcv(1000, start_ms=cursor, step_ms=3_600_000))
        cursor = pages[-1][-1][0] + 3_600_000
    ex = _FakePaginatedExchange(pages)
    monkeypatch.setattr(dl, "_get_exchange", lambda: ex)
    dl.fetch_intraday_full_history("BTC/USDC:USDC", interval="1h", use_cache=False, max_calls=3)
    assert ex.calls == 3


def test_fetch_intraday_full_history_no_records_returns_none(redirected_cache_dir, monkeypatch):
    ex = _FakePaginatedExchange([[]])
    monkeypatch.setattr(dl, "_get_exchange", lambda: ex)
    assert dl.fetch_intraday_full_history("BTC/USDC:USDC", use_cache=False) is None


def test_fetch_intraday_full_history_dedups_overlapping_timestamps(redirected_cache_dir, monkeypatch):
    # Full-length first page (1000 bars -- must be >=1000 or the "short
    # page" stop condition fires after just this one, never reaching the
    # overlap page below) starting recently enough to stay past `since`.
    recent_start = int(time.time() * 1000) - 30 * 86_400_000
    page = _raw_ohlcv(1000, start_ms=recent_start, step_ms=3_600_000)
    # Second "page" repeats the last 10 bars of the first (a real overlap
    # pattern when since-cursor pagination re-requests near the boundary)
    # -- naturally short (<1000), so this is also what stops the loop.
    overlap_page = page[-10:]
    ex = _FakePaginatedExchange([page, overlap_page])
    monkeypatch.setattr(dl, "_get_exchange", lambda: ex)
    df = dl.fetch_intraday_full_history("BTC/USDC:USDC", use_cache=False)
    assert df.index.is_unique
    assert ex.calls == 2   # confirms the overlap page really was fetched


# ============================================================
# fetch_funding_history
# ============================================================

class _FakeFundingExchange:
    def __init__(self, pages, fail_first_n_429=0):
        self.pages = list(pages)
        self.calls = 0
        self.fail_first_n_429 = fail_first_n_429
        self._429_fired = 0

    def fetch_funding_rate_history(self, symbol, since=None, limit=None):
        if self._429_fired < self.fail_first_n_429:
            self._429_fired += 1
            raise RuntimeError("429 Too Many Requests")
        self.calls += 1
        if self.calls > len(self.pages):
            return []
        return self.pages[self.calls - 1]


def _funding_records(n, start_ms=1_700_000_000_000, step_ms=3_600_000, rate=0.0001):
    return [{"timestamp": start_ms + i * step_ms, "fundingRate": rate} for i in range(n)]


def test_fetch_funding_history_resamples_to_daily_mean(redirected_cache_dir, monkeypatch):
    ex = _FakeFundingExchange([_funding_records(48, rate=0.0002)])   # 2 days of hourly @ fixed rate
    monkeypatch.setattr(dl, "_get_exchange", lambda: ex)
    series = dl.fetch_funding_history("BTC/USDC:USDC", days=2, use_cache=False)
    assert series is not None
    assert series.name == "funding_rate"
    assert series.iloc[0] == pytest.approx(0.0002)


def test_fetch_funding_history_retries_through_429_then_succeeds(redirected_cache_dir, monkeypatch):
    monkeypatch.setattr(dl.time, "sleep", lambda s: None)
    ex = _FakeFundingExchange([_funding_records(24)], fail_first_n_429=2)
    monkeypatch.setattr(dl, "_get_exchange", lambda: ex)
    series = dl.fetch_funding_history("BTC/USDC:USDC", days=1, use_cache=False)
    assert series is not None and len(series) > 0


def test_fetch_funding_history_non_429_exception_returns_none(redirected_cache_dir, monkeypatch):
    class _BoomExchange:
        def fetch_funding_rate_history(self, symbol, since=None, limit=None):
            raise RuntimeError("totally unrelated failure")
    monkeypatch.setattr(dl, "_get_exchange", lambda: _BoomExchange())
    assert dl.fetch_funding_history("BTC/USDC:USDC", days=1, use_cache=False) is None


def test_fetch_funding_history_no_records_returns_none(redirected_cache_dir, monkeypatch):
    ex = _FakeFundingExchange([[]])
    monkeypatch.setattr(dl, "_get_exchange", lambda: ex)
    assert dl.fetch_funding_history("BTC/USDC:USDC", days=1, use_cache=False) is None


# ============================================================
# attach_funding
# ============================================================

def test_attach_funding_forward_fills_and_preserves_index():
    idx = pd.date_range("2026-01-01", periods=5, freq="D")
    df = pd.DataFrame({"close": [1, 2, 3, 4, 5]}, index=idx)
    funding = pd.Series([0.001, 0.002], index=idx[[0, 2]], name="funding_rate")
    out = dl.attach_funding(df, funding)
    assert list(out.index) == list(idx)
    assert out["funding_rate"].iloc[1] == pytest.approx(0.001)   # ffilled from day 0
    assert out["funding_rate"].iloc[4] == pytest.approx(0.002)   # ffilled from day 2


def test_attach_funding_missing_leading_data_is_nan_not_dropped():
    idx = pd.date_range("2026-01-01", periods=3, freq="D")
    df = pd.DataFrame({"close": [1, 2, 3]}, index=idx)
    funding = pd.Series([0.001], index=idx[[2]], name="funding_rate")
    out = dl.attach_funding(df, funding)
    assert len(out) == 3   # no rows dropped
    assert pd.isna(out["funding_rate"].iloc[0])


# ============================================================
# calculate_asset_metrics
# ============================================================

def test_calculate_asset_metrics_basic_stats():
    idx = pd.date_range("2026-01-01", periods=50, freq="D")
    prices = 100 * np.cumprod(1 + np.full(50, 0.001))
    df = pd.DataFrame({"close": prices}, index=idx)
    df["log_return"] = np.log(df["close"]).diff()
    metrics = dl.calculate_asset_metrics({"BTC": df})
    m = metrics["BTC"]
    assert m["current_price"] == pytest.approx(prices[-1])
    assert m["n_obs"] == 49   # one NaN dropped
    assert m["sharpe_ratio"] > 0   # steady uptrend, positive drift


def test_calculate_asset_metrics_zero_vol_sharpe_is_zero_not_nan():
    idx = pd.date_range("2026-01-01", periods=10, freq="D")
    df = pd.DataFrame({"close": [100.0] * 10}, index=idx)
    df["log_return"] = np.log(df["close"]).diff()
    metrics = dl.calculate_asset_metrics({"FLAT": df})
    assert metrics["FLAT"]["sharpe_ratio"] == 0.0
