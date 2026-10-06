"""
Unit tests for daily_structure.py -- previously untested despite gating
real momentum entries (structure-fade / structure-breach) in
30_live_executor.py. Pure-ish module (only network dependency is
fetch_ohlcv), so every test here monkeypatches that one call and drives
the rest with synthetic OHLCV DataFrames -- no live network, no broker.
"""
import numpy as np
import pandas as pd
import pytest

import daily_structure as ds


def _synthetic_df(closes, highs=None, lows=None):
    """Builds a daily-bar-shaped DataFrame from a list of closes. No wick
    by default (high=low=close) -- keeps pivot-value assertions exact;
    pass explicit highs/lows for a test that specifically needs a wick."""
    n = len(closes)
    closes = np.asarray(closes, dtype=float)
    highs = np.asarray(highs, dtype=float) if highs is not None else closes.copy()
    lows = np.asarray(lows, dtype=float) if lows is not None else closes.copy()
    return pd.DataFrame({
        "open": closes, "high": highs, "low": lows, "close": closes,
        "volume": np.ones(n),
    }, index=pd.date_range("2026-01-01", periods=n, freq="D"))


# ---- _find_pivots ----

def test_find_pivots_detects_a_clean_swing_high_and_low():
    # A single sharp spike up at index 20 and a sharp dip at index 40,
    # flat elsewhere -- window_days=5 (an 11-bar window) should isolate
    # exactly those two bars as the pivot high/low.
    closes = [100.0] * 60
    closes[20] = 150.0
    closes[40] = 60.0
    df = _synthetic_df(closes)
    highs, lows = ds._find_pivots(df, lookback_days=60, window_days=5)
    assert 150.0 in highs.values
    assert 60.0 in lows.values


def test_find_pivots_returns_empty_when_shorter_than_window():
    df = _synthetic_df([100.0] * 5)   # window needs 11 bars (window_days=5)
    highs, lows = ds._find_pivots(df, lookback_days=90, window_days=5)
    assert highs.empty and lows.empty


def test_find_pivots_only_looks_back_lookback_days():
    # A spike far outside the lookback window must not show up.
    closes = [100.0] * 100
    closes[5] = 200.0   # will be excluded once we only .tail(30)
    df = _synthetic_df(closes)
    highs, _ = ds._find_pivots(df, lookback_days=30, window_days=5)
    assert 200.0 not in highs.values


# ---- _cluster_levels ----

def test_cluster_levels_merges_nearby_pivots_into_one_level():
    pivots = pd.Series([100.0, 100.5, 101.0])   # all within 2% of each other
    clusters = ds._cluster_levels(pivots, cluster_pct=0.02)
    assert len(clusters) == 1
    level, touches = clusters[0]
    assert touches == 3
    assert level == pytest.approx(np.mean([100.0, 100.5, 101.0]))


def test_cluster_levels_keeps_distant_pivots_separate():
    pivots = pd.Series([100.0, 200.0])   # 100% apart, nowhere near cluster_pct
    clusters = ds._cluster_levels(pivots, cluster_pct=0.02)
    assert len(clusters) == 2
    assert clusters[0] == (100.0, 1)
    assert clusters[1] == (200.0, 1)


def test_cluster_levels_empty_input():
    assert ds._cluster_levels(pd.Series(dtype=float), cluster_pct=0.02) == []


# ---- get_daily_structure ----

def test_get_daily_structure_picks_nearest_resistance_above_and_support_below(monkeypatch):
    # Two swing highs above current price (110, 130) and one swing low
    # below (90) -- nearest resistance should be 110 (not 130), support 90.
    closes = [100.0] * 80
    closes[10] = 130.0
    closes[30] = 110.0
    closes[50] = 90.0
    df = _synthetic_df(closes)
    monkeypatch.setattr(ds, "fetch_ohlcv", lambda symbol: df)

    result = ds.get_daily_structure("BTC", price=100.0, symbol="BTC/USDC:USDC", lookback_days=80)
    assert result["resistance"] == pytest.approx(110.0)
    assert result["support"] == pytest.approx(90.0)
    assert result["resistance_dist_pct"] == pytest.approx((110.0 - 100.0) / 100.0)
    assert result["support_dist_pct"] == pytest.approx((100.0 - 90.0) / 100.0)
    assert result["resistance_dist_pct"] >= 0
    assert result["support_dist_pct"] >= 0


def test_get_daily_structure_none_when_no_level_on_one_side(monkeypatch):
    # Every pivot is BELOW current price -- no resistance should be found,
    # only support.
    closes = [100.0] * 80
    closes[30] = 90.0
    closes[50] = 95.0
    df = _synthetic_df(closes)
    monkeypatch.setattr(ds, "fetch_ohlcv", lambda symbol: df)

    result = ds.get_daily_structure("BTC", price=150.0, symbol="BTC/USDC:USDC", lookback_days=80)
    assert result["resistance"] is None
    assert result["resistance_dist_pct"] is None
    assert result["resistance_touches"] == 0


def test_get_daily_structure_empty_on_fetch_failure(monkeypatch):
    def _raise(symbol):
        raise RuntimeError("network down")
    monkeypatch.setattr(ds, "fetch_ohlcv", _raise)
    result = ds.get_daily_structure("BTC", price=100.0)
    assert result["resistance"] is None and result["support"] is None
    assert result["resistance_touches"] == 0 and result["support_touches"] == 0


def test_get_daily_structure_empty_when_df_none(monkeypatch):
    monkeypatch.setattr(ds, "fetch_ohlcv", lambda symbol: None)
    result = ds.get_daily_structure("BTC", price=100.0)
    assert result["resistance"] is None and result["support"] is None


def test_get_daily_structure_empty_when_too_little_history(monkeypatch):
    monkeypatch.setattr(ds, "fetch_ohlcv", lambda symbol: _synthetic_df([100.0] * 5))
    result = ds.get_daily_structure("BTC", price=100.0)
    assert result["resistance"] is None and result["support"] is None
    assert result["lookback_days"] == ds.DEFAULT_LOOKBACK_DAYS


def test_get_daily_structure_uses_last_close_when_price_not_given(monkeypatch):
    closes = [100.0] * 79 + [105.0]   # last close = 105.0
    df = _synthetic_df(closes)
    monkeypatch.setattr(ds, "fetch_ohlcv", lambda symbol: df)
    result = ds.get_daily_structure("BTC", symbol="BTC/USDC:USDC", lookback_days=80)
    # no assertion on levels here (flat series -> no real pivots), just
    # confirming this doesn't raise and produces the expected shape
    assert set(result.keys()) == {"resistance", "resistance_dist_pct", "resistance_touches",
                                  "support", "support_dist_pct", "support_touches", "lookback_days"}


# ---- check_breakout_confirmation ----

def test_check_breakout_confirmation_uses_last_COMPLETED_daily_close_not_todays(monkeypatch):
    """
    Core behavior this function exists for: fetch_ohlcv's last row is
    TODAY's still-forming candle -- the confirmation check must use the
    row BEFORE it (df.iloc[-2]), never the in-progress last row.
    """
    df = _synthetic_df([90.0, 95.0, 105.0, 999.0])   # last row (999) is "today", still forming
    monkeypatch.setattr(ds, "fetch_ohlcv", lambda symbol: df)
    result = ds.check_breakout_confirmation("BTC", level=100.0, side="above", symbol="BTC/USDC:USDC")
    assert result["last_daily_close"] == pytest.approx(105.0)   # NOT 999.0
    assert result["confirmed"] is True   # 105 > 100


def test_check_breakout_confirmation_not_confirmed_when_last_close_short_of_level(monkeypatch):
    df = _synthetic_df([90.0, 95.0, 98.0, 999.0])   # completed close (98) hasn't cleared 100
    monkeypatch.setattr(ds, "fetch_ohlcv", lambda symbol: df)
    result = ds.check_breakout_confirmation("BTC", level=100.0, side="above", symbol="BTC/USDC:USDC")
    assert result["confirmed"] is False


@pytest.mark.parametrize("side,closes,level,expected", [
    ("above", [90.0, 95.0, 105.0, 999.0], 100.0, True),
    ("above", [90.0, 95.0, 95.0, 999.0], 100.0, False),
    ("below", [110.0, 105.0, 95.0, 1.0], 100.0, True),
    ("below", [110.0, 105.0, 105.0, 1.0], 100.0, False),
])
def test_check_breakout_confirmation_both_sides(monkeypatch, side, closes, level, expected):
    df = _synthetic_df(closes)
    monkeypatch.setattr(ds, "fetch_ohlcv", lambda symbol: df)
    result = ds.check_breakout_confirmation("BTC", level=level, side=side, symbol="BTC/USDC:USDC")
    assert result["confirmed"] is expected


def test_check_breakout_confirmation_fetch_failure(monkeypatch):
    def _raise(symbol):
        raise RuntimeError("down")
    monkeypatch.setattr(ds, "fetch_ohlcv", _raise)
    result = ds.check_breakout_confirmation("BTC", level=100.0, side="above")
    assert result["confirmed"] is False
    assert result["last_daily_close"] is None
    assert "failed" in result["reason"]


def test_check_breakout_confirmation_insufficient_history(monkeypatch):
    monkeypatch.setattr(ds, "fetch_ohlcv", lambda symbol: _synthetic_df([100.0]))
    result = ds.check_breakout_confirmation("BTC", level=100.0, side="above")
    assert result["confirmed"] is False
    assert result["last_daily_close"] is None


# ============================================================
# Density-distribution compression zones (2026-09-14)
# ============================================================

def _wick_df(lows, highs, closes=None):
    n = len(lows)
    lows = np.asarray(lows, dtype=float)
    highs = np.asarray(highs, dtype=float)
    closes = np.asarray(closes, dtype=float) if closes is not None else (lows + highs) / 2
    return pd.DataFrame({"open": closes, "high": highs, "low": lows, "close": closes,
                         "volume": np.ones(n)}, index=pd.date_range("2026-01-01", periods=n, freq="D"))


# ---- _time_weighted_density ----

def test_time_weighted_density_conserves_total_time():
    df = _wick_df(lows=[99.0] * 20, highs=[101.0] * 20)
    centers, density, edges = ds._time_weighted_density(df, n_bins=10)
    assert density.sum() == pytest.approx(20.0)   # 20 bars, 1 unit of time each, conserved
    # Every bar's own range equals the whole dataset's min/max here (all
    # 20 bars identical), so each bar spans EVERY bin -- density spreads
    # evenly across all of them, not concentrated in one. Confirms the
    # spread mechanic itself; the concentration case has its own test below.
    assert density == pytest.approx(np.full(10, 2.0))


def test_time_weighted_density_concentrates_where_bars_actually_cluster():
    # 18 bars tightly clustered in a narrow band around 100, plus 2 lone
    # "anchor" bars far away (near 0 and near 200) that only exist to set
    # a WIDE overall bin range -- each anchor bar's own tiny range then
    # fits inside a single bin too, so the 18 clustered bars concentrate
    # into one or two bins while the anchors each get their own separate,
    # much smaller bin.
    # 99.3-99.6 sits comfortably inside a single bin (edges land on exact
    # multiples of 20 for this 0-200 range) rather than straddling the
    # 80/100 boundary the way a cluster centered exactly on 100 would.
    lows = [0.0] + [99.3] * 18 + [199.9]
    highs = [0.1] + [99.6] * 18 + [200.0]
    df = _wick_df(lows=lows, highs=highs)
    centers, density, edges = ds._time_weighted_density(df, n_bins=10)
    assert density.max() == pytest.approx(18.0)                 # the clustered bin
    assert density.sum() - density.max() == pytest.approx(2.0)  # just the 2 anchors elsewhere


def test_time_weighted_density_spread_evenly_across_wide_range():
    # 10 bars, each a distinct narrow slice tiling a wide range -- density
    # should end up roughly uniform, not concentrated anywhere.
    lows = list(range(0, 100, 10))
    highs = [x + 10 for x in lows]
    df = _wick_df(lows=lows, highs=highs)
    centers, density, edges = ds._time_weighted_density(df, n_bins=10)
    assert density.sum() == pytest.approx(10.0)
    assert density.std() < 0.5   # roughly uniform, not concentrated in one bin


def test_time_weighted_density_zero_range_does_not_raise():
    df = _wick_df(lows=[100.0] * 5, highs=[100.0] * 5)   # every bar has zero H-L range
    centers, density, edges = ds._time_weighted_density(df, n_bins=10)
    assert density.sum() == pytest.approx(0.0)   # degenerate bars contribute nothing, no crash


# ---- _find_density_peaks ----

def test_find_density_peaks_splits_resistance_and_support():
    centers = np.array([90.0, 95.0, 100.0, 105.0, 110.0])
    density = np.array([1.0, 5.0, 1.0, 8.0, 1.0])   # peaks at 95 and 105
    resistance, support = ds._find_density_peaks(centers, density, current_price=100.0)
    assert resistance == [(105.0, 8.0)]
    assert support == [(95.0, 5.0)]


def test_find_density_peaks_filters_below_prominence_threshold():
    centers = np.array([90.0, 95.0, 100.0, 105.0, 110.0])
    density = np.array([1.0, 2.0, 1.0, 10.0, 1.0])   # 95's peak (2.0) is only 20% of max (10.0)
    resistance, support = ds._find_density_peaks(centers, density, current_price=100.0,
                                                  min_prominence_pct=0.30)
    assert support == []   # 2.0 < 0.30 * 10.0 -- filtered out
    assert resistance == [(105.0, 10.0)]


def test_find_density_peaks_empty_density_returns_empty():
    resistance, support = ds._find_density_peaks(np.array([100.0]), np.array([0.0]), current_price=100.0)
    assert resistance == [] and support == []


# ---- get_density_zones ----

def test_density_zones_fetch_failure_returns_empty(monkeypatch):
    def _raise(symbol, period_days=None):
        raise RuntimeError("down")
    monkeypatch.setattr(ds, "fetch_ohlcv", _raise)
    result = ds.get_density_zones("BTC")
    assert result["compressed"] is False
    assert result["resistance_zones"] == [] and result["support_zones"] == []


def test_density_zones_insufficient_history_returns_empty(monkeypatch):
    monkeypatch.setattr(ds, "fetch_ohlcv", lambda symbol, period_days=None: _wick_df([100.0], [101.0]))
    result = ds.get_density_zones("BTC")
    assert result["compressed"] is False


def test_density_zones_flags_compressed_when_price_sits_in_densest_bin(monkeypatch):
    # 40 days tightly congested around 100, price currently right there --
    # exactly the Aug 18 real-world shape this was built to catch.
    lows = [99.0] * 40
    highs = [101.0] * 40
    monkeypatch.setattr(ds, "fetch_ohlcv", lambda symbol, period_days=None: _wick_df(lows, highs))
    result = ds.get_density_zones("ETH", price=100.0, lookback_days=40)
    assert result["compressed"] is True
    assert result["densest_zone_price"] == pytest.approx(100.0, abs=1.0)


def test_density_zones_not_compressed_when_price_in_sparse_zone(monkeypatch):
    # Heavy congestion around 100 for most of the window, but price is
    # currently way off at 200 -- a bin almost never visited.
    lows = [99.0] * 38 + [199.0, 199.0]
    highs = [101.0] * 38 + [201.0, 201.0]
    monkeypatch.setattr(ds, "fetch_ohlcv", lambda symbol, period_days=None: _wick_df(lows, highs))
    result = ds.get_density_zones("ETH", price=200.0, lookback_days=40)
    assert result["compressed"] is False


def test_density_zones_daily_timeframe_uses_lookback_window(monkeypatch):
    calls = []
    def _fake_fetch(symbol, period_days=None):
        calls.append(period_days)
        return _wick_df([99.0] * 90, [101.0] * 90)
    monkeypatch.setattr(ds, "fetch_ohlcv", _fake_fetch)
    ds.get_density_zones("BTC", timeframe="daily", lookback_days=30)
    assert calls == [30]


def test_density_zones_weekly_timeframe_fetches_longer_history_and_resamples(monkeypatch):
    calls = []
    def _fake_fetch(symbol, period_days=None):
        calls.append(period_days)
        return _wick_df([99.0] * 400, [101.0] * 400)
    monkeypatch.setattr(ds, "fetch_ohlcv", _fake_fetch)
    result = ds.get_density_zones("BTC", timeframe="weekly")
    assert calls[0] >= 365   # asked for enough history to resample into real weekly bars
    assert result["timeframe"] == "weekly"
    assert result["n_bars"] < 400   # weekly-resampled bar count, not raw daily count


def test_density_zones_monthly_timeframe_fetches_even_longer_history_and_resamples(monkeypatch):
    calls = []
    def _fake_fetch(symbol, period_days=None):
        calls.append(period_days)
        return _wick_df([99.0] * 700, [101.0] * 700)
    monkeypatch.setattr(ds, "fetch_ohlcv", _fake_fetch)
    result = ds.get_density_zones("BTC", timeframe="monthly")
    assert calls[0] >= 730
    assert result["timeframe"] == "monthly"
    assert result["n_bars"] < 50   # monthly-resampled bar count, not raw daily count


def test_density_zones_monthly_short_history_returns_empty(monkeypatch):
    # Only ~2 real months of data -- below monthly's own min_bars=3.
    monkeypatch.setattr(ds, "fetch_ohlcv", lambda symbol, period_days=None: _wick_df([99.0] * 50, [101.0] * 50))
    result = ds.get_density_zones("BTC", timeframe="monthly")
    assert result["compressed"] is False
    assert result["n_bars"] == 0


def test_density_zones_resistance_and_support_split_around_current_price(monkeypatch):
    lows = [95.0] * 20 + [105.0] * 20
    highs = [96.0] * 20 + [106.0] * 20
    monkeypatch.setattr(ds, "fetch_ohlcv", lambda symbol, period_days=None: _wick_df(lows, highs))
    result = ds.get_density_zones("ETH", price=100.0, lookback_days=40)
    assert any(z[0] < 100.0 for z in result["support_zones"])
    assert any(z[0] > 100.0 for z in result["resistance_zones"])
