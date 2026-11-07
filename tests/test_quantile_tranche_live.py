"""
Tests for _quantile_tranche2_target() -- the live (2026-09-14, promoted
from shadow after the 20-asset backtest: "we saw enough data to support
this hypothesis") quantile-based tranche-2 pricing formula, plus
confirmation that meanrevert's own entry path (_place_ticker_entry, the
OTHER caller alongside momentum's _process_momentum_ticker, already
covered in test_momentum_tranche_averaging.py) actually uses it too.

No live network -- data_loader.fetch_ohlcv is monkeypatched throughout.
"""
import importlib
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

live_executor = importlib.import_module("30_live_executor")
import data_loader as dl


def _synthetic_df(n=90, seed=0, daily_vol=0.02):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2026-06-01", periods=n, freq="D")
    log_returns = rng.normal(0.0, daily_vol, n)
    closes = 100.0 * np.exp(np.cumsum(log_returns))
    df = pd.DataFrame({"close": closes}, index=idx)
    df["log_return"] = np.log(df["close"]).diff()
    return df


@pytest.fixture(autouse=True)
def _isolate(monkeypatch):
    monkeypatch.setattr(dl, "SYMBOLS", {"BTC": "BTC/USDC:USDC"})
    monkeypatch.setattr(dl, "COMMON_SYMBOLS", {})
    monkeypatch.setattr(dl, "fetch_ohlcv", lambda symbol, period_days=90: _synthetic_df())


# ============================================================
# _quantile_tranche2_target
# ============================================================

def test_short_target_lands_strictly_between_entry_and_stop():
    target = live_executor._quantile_tranche2_target("BTC", "SHORT", entry=100.0, sl1=110.0)
    assert 100.0 < target < 110.0


def test_long_target_lands_strictly_between_entry_and_stop():
    target = live_executor._quantile_tranche2_target("BTC", "LONG", entry=100.0, sl1=90.0)
    assert 90.0 < target < 100.0


def test_target_differs_from_the_old_fixed_fraction_on_real_data():
    # Sanity check this isn't silently just reproducing the old formula --
    # with real (if synthetic) volatility, q70 should differ from the
    # halfway point most of the time.
    target = live_executor._quantile_tranche2_target("BTC", "SHORT", entry=100.0, sl1=110.0)
    old_formula = 100.0 + live_executor.TRANCHE_ADD_FRACTION * (110.0 - 100.0)
    assert target != pytest.approx(old_formula)


def test_unmapped_ticker_falls_back_to_fixed_fraction(monkeypatch):
    monkeypatch.setattr(dl, "SYMBOLS", {})
    monkeypatch.setattr(dl, "COMMON_SYMBOLS", {})
    target = live_executor._quantile_tranche2_target("NOPE", "SHORT", entry=100.0, sl1=110.0)
    assert target == pytest.approx(100.0 + live_executor.TRANCHE_ADD_FRACTION * (110.0 - 100.0))


def test_insufficient_history_falls_back(monkeypatch):
    monkeypatch.setattr(dl, "fetch_ohlcv", lambda symbol, period_days=90: _synthetic_df(n=10))
    target = live_executor._quantile_tranche2_target("BTC", "SHORT", entry=100.0, sl1=110.0)
    assert target == pytest.approx(100.0 + live_executor.TRANCHE_ADD_FRACTION * (110.0 - 100.0))


def test_fetch_exception_falls_back_not_raises(monkeypatch):
    def _raise(symbol, period_days=90):
        raise RuntimeError("network down")
    monkeypatch.setattr(dl, "fetch_ohlcv", _raise)
    target = live_executor._quantile_tranche2_target("BTC", "SHORT", entry=100.0, sl1=110.0)
    assert target == pytest.approx(100.0 + live_executor.TRANCHE_ADD_FRACTION * (110.0 - 100.0))


def test_extreme_volatility_result_still_clamped_short_of_the_stop(monkeypatch):
    # Deliberately huge daily vol so the raw q70 return, applied to price,
    # would land AT or PAST sl1 without the clamp.
    monkeypatch.setattr(dl, "fetch_ohlcv", lambda symbol, period_days=90: _synthetic_df(daily_vol=0.5))
    target = live_executor._quantile_tranche2_target("BTC", "SHORT", entry=100.0, sl1=101.0)
    assert 100.0 < target < 101.0   # never at/past the stop despite extreme vol


def test_extreme_volatility_result_still_clamped_short_of_the_stop_long(monkeypatch):
    monkeypatch.setattr(dl, "fetch_ohlcv", lambda symbol, period_days=90: _synthetic_df(daily_vol=0.5))
    target = live_executor._quantile_tranche2_target("BTC", "LONG", entry=100.0, sl1=99.0)
    assert 99.0 < target < 100.0


def test_zero_stop_distance_falls_back_not_zero_division(monkeypatch):
    # entry == sl1 -- buffer computation would be 0, must fall back cleanly
    # rather than dividing by zero or returning a degenerate target.
    target = live_executor._quantile_tranche2_target("BTC", "SHORT", entry=100.0, sl1=100.0)
    assert target == pytest.approx(100.0)   # fixed-fraction fallback with zero distance is just entry


def test_custom_step_parameter_is_respected():
    target_60 = live_executor._quantile_tranche2_target("BTC", "SHORT", entry=100.0, sl1=110.0, step=0.60)
    target_90 = live_executor._quantile_tranche2_target("BTC", "SHORT", entry=100.0, sl1=110.0, step=0.90)
    assert target_60 < target_90   # a further-out quantile step is a further-out price


def test_add_clamped_onto_the_stop_is_flagged_too_close():
    # GRAM 2026-11-05: entry 1.1579, SL 1.1376, add clamped to 1.1378.
    assert live_executor._tranche2_too_close_to_stop(1.1579, 1.1376, 1.1378)
    assert live_executor._tranche2_too_close_to_stop(100.0, 110.0, 109.0)   # short side


def test_add_well_inside_the_stop_is_kept():
    assert not live_executor._tranche2_too_close_to_stop(100.0, 90.0, 95.0)
    assert not live_executor._tranche2_too_close_to_stop(100.0, 110.0, 105.0)


def test_zero_stop_distance_is_not_flagged():
    assert not live_executor._tranche2_too_close_to_stop(100.0, 100.0, 100.0)


# ============================================================
# Confirmation: meanrevert's own entry path (_place_ticker_entry) also
# uses this, not just momentum's _process_momentum_ticker (already
# covered in test_momentum_tranche_averaging.py)
# ============================================================

class _FakeBrokerMR:
    def __init__(self):
        self.bracket_calls = []
        self.limit_calls = []
        self._next_oid = 100

    def _oid(self):
        self._next_oid += 1
        return self._next_oid

    def set_leverage(self, coin, leverage):
        pass

    def round_size(self, coin, qty):
        return round(qty, 6)

    def bracket_entry(self, coin, is_buy, sz, entry_px, sl_px):
        self.bracket_calls.append((coin, is_buy, sz, entry_px, sl_px))
        return {"response": {"data": {"statuses": [{"resting": {"oid": self._oid()}}]}}}

    def get_open_orders(self):
        return [{"coin": "ETH", "oid": self._next_oid + 1000}]

    def limit_entry(self, coin, is_buy, sz, px):
        self.limit_calls.append((coin, is_buy, sz, px))
        return {"response": {"data": {"statuses": [{"resting": {"oid": self._oid()}}]}}}


def test_meanrevert_place_ticker_entry_uses_quantile_target(monkeypatch, tmp_path):
    monkeypatch.setattr(live_executor, "_quantile_tranche2_target",
                        lambda ticker, direction, entry, sl1: 103.3)
    broker = _FakeBrokerMR()
    plan = {"direction": "SHORT", "entry": 100.0, "sl1": 110.0, "tp1": 80.0, "tp2": 70.0, "leverage": 3.0}
    base_row = {"ticker": "ETH", "coin": "ETH"}
    args = SimpleNamespace(live=True, profile="main")
    row = live_executor._place_ticker_entry(base_row, "ETH", "ETH", plan, broker, args,
                                            is_buy=False, sz=10.0, tolerant_entry_px=100.0)
    assert len(broker.limit_calls) == 1
    _, _, _, trigger_px = broker.limit_calls[0]
    assert trigger_px == pytest.approx(103.3)
    assert row["tranche2_trigger_px"] == pytest.approx(103.3)


def test_meanrevert_place_ticker_entry_also_feeds_the_shadow_monitoring_log(monkeypatch):
    # Regression: _log_shadow_quantile_tranche was originally wired into
    # momentum's entry path only -- since _quantile_tranche2_target (the
    # live formula) applies to meanrevert too, the ongoing monitoring log
    # must track meanrevert's real fills as well, not just momentum's.
    calls = []
    monkeypatch.setattr(live_executor, "_log_shadow_quantile_tranche",
                        lambda ticker, coin, direction, strategy, entry, sl1, tp1: calls.append(
                            (ticker, coin, direction, strategy, entry, sl1, tp1)))
    broker = _FakeBrokerMR()
    plan = {"direction": "SHORT", "entry": 100.0, "sl1": 110.0, "tp1": 80.0, "tp2": 70.0, "leverage": 3.0}
    base_row = {"ticker": "ETH", "coin": "ETH"}
    args = SimpleNamespace(live=True, profile="main")
    live_executor._place_ticker_entry(base_row, "ETH", "ETH", plan, broker, args,
                                      is_buy=False, sz=10.0, tolerant_entry_px=100.0)
    assert calls == [("ETH", "ETH", "SHORT", "meanrevert", 100.0, 110.0, 80.0)]
