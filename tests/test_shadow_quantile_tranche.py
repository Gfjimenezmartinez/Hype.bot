"""
Tests for the quantile-based tranche-2 shadow logger (2026-09-14,
explicit user request: "do a shadow mode for today if the data is good
we will live wire it tomorrow"). Shadow-ONLY -- _log_shadow_quantile_
tranche() never places, cancels, or influences any real order; it just
logs what a quantile-ladder-based tranche-2 target would have been,
alongside the current live formula's own target, for later comparison.
No live network -- data_loader.fetch_ohlcv is monkeypatched throughout.
"""
import importlib

import numpy as np
import pandas as pd
import pytest

live_executor = importlib.import_module("30_live_executor")
tp = importlib.import_module("17_trade_planner")
import data_loader as dl


def _synthetic_returns(n=90, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2026-06-01", periods=n, freq="D")
    log_returns = rng.normal(0.0, 0.02, n)
    closes = 100.0 * np.exp(np.cumsum(log_returns))
    df = pd.DataFrame({"close": closes}, index=idx)
    df["log_return"] = np.log(df["close"]).diff()
    return df


@pytest.fixture(autouse=True)
def _isolate(tmp_path, monkeypatch):
    monkeypatch.setattr(live_executor, "QUANTILE_TRANCHE_SHADOW_LOG_PATH", str(tmp_path / "shadow.csv"))
    monkeypatch.setattr(dl, "SYMBOLS", {"ETH": "ETH/USDC:USDC"})
    monkeypatch.setattr(dl, "COMMON_SYMBOLS", {})
    monkeypatch.setattr(dl, "fetch_ohlcv", lambda symbol, period_days=90: _synthetic_returns())


# ============================================================
# quantile_levels()'s new `quantiles` param -- purely additive
# ============================================================

def test_quantile_levels_default_unchanged_without_quantiles_arg():
    df = _synthetic_returns()
    default = tp.quantile_levels(df["log_return"].dropna(), 100.0, lookback=60)
    assert set(default.keys()) == set(tp.DEFAULT_QUANTILE_LEVELS)


def test_quantile_levels_custom_quantiles_returns_exactly_those():
    df = _synthetic_returns()
    custom = [0.60, 0.70, 0.80]
    levels = tp.quantile_levels(df["log_return"].dropna(), 100.0, lookback=60, quantiles=custom)
    assert set(levels.keys()) == set(custom)


def test_quantile_levels_monotonically_increasing_with_quantile():
    df = _synthetic_returns()
    levels = tp.quantile_levels(df["log_return"].dropna(), 100.0, lookback=60,
                                quantiles=live_executor.QUANTILE_TRANCHE_SHADOW_STEPS)
    values = [levels[q] for q in sorted(levels)]
    assert values == sorted(values)   # higher quantile -> higher price, strictly


# ============================================================
# _log_shadow_quantile_tranche
# ============================================================

def test_shadow_log_creates_file_with_expected_columns():
    live_executor._log_shadow_quantile_tranche("ETH", "ETH", "SHORT", "momentum", 100.0, 105.0, 90.0)
    df = pd.read_csv(live_executor.QUANTILE_TRANCHE_SHADOW_LOG_PATH)
    assert len(df) == 1
    for step in live_executor.QUANTILE_TRANCHE_SHADOW_STEPS:
        assert f"q{int(step*100)}" in df.columns
    assert set(["timestamp", "ticker", "coin", "direction", "strategy",
               "entry", "sl1", "tp1", "old_target"]).issubset(df.columns)


def test_shadow_log_old_target_matches_live_formula():
    live_executor._log_shadow_quantile_tranche("ETH", "ETH", "SHORT", "momentum", 100.0, 110.0, 80.0)
    df = pd.read_csv(live_executor.QUANTILE_TRANCHE_SHADOW_LOG_PATH)
    expected = 100.0 + live_executor.TRANCHE_ADD_FRACTION * (110.0 - 100.0)
    assert df.iloc[0]["old_target"] == pytest.approx(expected)


def test_shadow_log_short_quantile_targets_are_above_entry():
    live_executor._log_shadow_quantile_tranche("ETH", "ETH", "SHORT", "momentum", 100.0, 110.0, 80.0)
    df = pd.read_csv(live_executor.QUANTILE_TRANCHE_SHADOW_LOG_PATH)
    row = df.iloc[0]
    for step in live_executor.QUANTILE_TRANCHE_SHADOW_STEPS:
        assert row[f"q{int(step*100)}"] > 100.0   # adverse for a SHORT = higher price


def test_shadow_log_long_quantile_targets_are_below_entry():
    live_executor._log_shadow_quantile_tranche("ETH", "ETH", "LONG", "momentum", 100.0, 90.0, 120.0)
    df = pd.read_csv(live_executor.QUANTILE_TRANCHE_SHADOW_LOG_PATH)
    row = df.iloc[0]
    for step in live_executor.QUANTILE_TRANCHE_SHADOW_STEPS:
        assert row[f"q{int(step*100)}"] < 100.0   # adverse for a LONG = lower price


def test_shadow_log_higher_step_is_further_from_entry_for_short():
    # The whole point of the finer grid -- steps must be ordered so a
    # smaller step really is a smaller, more-likely-to-fill move.
    live_executor._log_shadow_quantile_tranche("ETH", "ETH", "SHORT", "momentum", 100.0, 110.0, 80.0)
    df = pd.read_csv(live_executor.QUANTILE_TRANCHE_SHADOW_LOG_PATH)
    row = df.iloc[0]
    steps = sorted(live_executor.QUANTILE_TRANCHE_SHADOW_STEPS)
    values = [row[f"q{int(s*100)}"] for s in steps]
    assert values == sorted(values)


def test_shadow_log_appends_not_overwrites():
    live_executor._log_shadow_quantile_tranche("ETH", "ETH", "SHORT", "momentum", 100.0, 110.0, 80.0)
    live_executor._log_shadow_quantile_tranche("ETH", "ETH", "LONG", "momentum", 105.0, 95.0, 125.0)
    df = pd.read_csv(live_executor.QUANTILE_TRANCHE_SHADOW_LOG_PATH)
    assert len(df) == 2


def test_shadow_log_never_raises_on_unmapped_ticker():
    # dl.SYMBOLS/COMMON_SYMBOLS don't have this ticker -- must return quietly,
    # never raise (this runs AFTER a real order already succeeded).
    live_executor._log_shadow_quantile_tranche("NOPE", "NOPE", "SHORT", "momentum", 100.0, 110.0, 80.0)
    import os
    assert not os.path.exists(live_executor.QUANTILE_TRANCHE_SHADOW_LOG_PATH)


def test_shadow_log_fetch_failure_is_non_fatal(monkeypatch, capsys):
    def _raise(symbol, period_days=90):
        raise RuntimeError("network down")
    monkeypatch.setattr(dl, "fetch_ohlcv", _raise)
    live_executor._log_shadow_quantile_tranche("ETH", "ETH", "SHORT", "momentum", 100.0, 110.0, 80.0)
    out = capsys.readouterr().out
    assert "logging failed" in out


def test_shadow_log_insufficient_history_returns_quietly(monkeypatch):
    thin = pd.DataFrame({"close": [100.0, 101.0], "log_return": [np.nan, 0.01]},
                        index=pd.date_range("2026-09-01", periods=2))
    monkeypatch.setattr(dl, "fetch_ohlcv", lambda symbol, period_days=90: thin)
    live_executor._log_shadow_quantile_tranche("ETH", "ETH", "SHORT", "momentum", 100.0, 110.0, 80.0)
    import os
    assert not os.path.exists(live_executor.QUANTILE_TRANCHE_SHADOW_LOG_PATH)
