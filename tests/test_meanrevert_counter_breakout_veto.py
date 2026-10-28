"""
Meanrevert counter-breakout veto (2026-10-27): kPEPE was shorted by
meanrevert at conviction 0.19 while the momentum screener ranked it a top
EXPLOSIVE breakout (4h 87.0, 15m 70.3 on a +3.5σ volume surge).
"""
import importlib

live_executor = importlib.import_module("30_live_executor")
veto = live_executor._apply_meanrevert_counter_breakout_veto

KPEPE = {"sw_explosion": 87.0, "dy_explosion": 70.3, "sw_exhaustion": 59.2,
         "dy_exhaustion": 59.7, "dy_vol_z": 3.54}


def _resolve(ticker):
    return {"KPEPE": "kPEPE", "BTC": "BTC", "ETH": "ETH"}[ticker]


def _plan(ticker, direction):
    return {"ticker": ticker, "direction": direction, "entry": 1.0, "sl1": 1.05}


def test_kpepe_meanrevert_short_into_explosive_breakout_is_vetoed():
    assert veto([_plan("KPEPE", "SHORT")], {"kPEPE": KPEPE}, _resolve) == []


def test_same_coin_long_is_not_vetoed_by_an_explosive_read():
    plans = [_plan("KPEPE", "LONG")]
    assert veto(plans, {"kPEPE": KPEPE}, _resolve) == plans


def test_strong_4h_score_alone_vetoes_without_volume_surge():
    strength = {**KPEPE, "dy_explosion": 40.0, "dy_vol_z": 0.0}
    assert veto([_plan("KPEPE", "SHORT")], {"kPEPE": strength}, _resolve) == []


def test_15m_score_without_volume_surge_does_not_veto():
    strength = {"sw_explosion": 70.0, "dy_explosion": 75.0, "dy_vol_z": 1.0}
    plans = [_plan("KPEPE", "SHORT")]
    assert veto(plans, {"kPEPE": strength}, _resolve) == plans


def test_15m_score_with_volume_surge_vetoes():
    strength = {"sw_explosion": 70.0, "dy_explosion": 66.0, "dy_vol_z": 3.2}
    assert veto([_plan("KPEPE", "SHORT")], {"kPEPE": strength}, _resolve) == []


def test_meanrevert_long_into_strong_exhaustion_top_is_vetoed():
    strength = {"sw_exhaustion": 82.0, "dy_exhaustion": 50.0, "dy_vol_z": 0.0}
    assert veto([_plan("ETH", "LONG")], {"ETH": strength}, _resolve) == []


def test_weak_momentum_read_does_not_veto():
    strength = {"sw_explosion": 55.0, "dy_explosion": 50.0, "dy_vol_z": 0.5}
    plans = [_plan("BTC", "SHORT")]
    assert veto(plans, {"BTC": strength}, _resolve) == plans


def test_fails_open_without_momentum_data():
    plans = [_plan("BTC", "SHORT"), _plan("KPEPE", "SHORT")]
    assert veto(plans, {}, _resolve) == plans


def test_fails_open_on_unresolvable_ticker_and_nan_scores():
    nan = float("nan")
    plans = [_plan("NOPE", "SHORT"), _plan("BTC", "SHORT")]
    strength = {"sw_explosion": nan, "dy_explosion": nan, "dy_vol_z": nan}
    assert veto(plans, {"BTC": strength}, _resolve) == plans


def test_only_the_conflicting_plan_is_dropped():
    plans = [_plan("KPEPE", "SHORT"), _plan("BTC", "SHORT")]
    kept = veto(plans, {"kPEPE": KPEPE, "BTC": {"sw_explosion": 50.0}}, _resolve)
    assert [p["ticker"] for p in kept] == ["BTC"]
