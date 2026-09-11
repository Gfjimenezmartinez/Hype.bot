"""
Unit tests for 17_trade_planner.py's pure sizing/risk math. calc_leverage
and calc_position_size take plain numbers and don't touch data_loader/
network state when df=None (their default). apply_portfolio_risk_adjustments
similarly skips its only network-touching path when assets_data=None.

Importing 17_trade_planner triggers data_loader's import-time universe
fetch (documented, same cost the app itself already pays on every run) --
it has its own offline fallback, so this is slow/first-import-only, not
flaky.
"""
import importlib

import pytest

trade_planner = importlib.import_module("17_trade_planner")


def test_calc_leverage_trending_regime_full_conviction_hits_ceiling():
    lev, method = trade_planner.calc_leverage(
        regime_id=0, ann_vol=0.30, conviction=1.0, max_leverage=15.0)
    assert lev == 15.0
    assert method == "heuristic"


def test_calc_leverage_crisis_regime_capped_at_one_regardless_of_inputs():
    lev, _ = trade_planner.calc_leverage(
        regime_id=2, ann_vol=0.30, conviction=1.0, max_leverage=15.0)
    assert lev == 1.0
    lev_low_conviction, _ = trade_planner.calc_leverage(
        regime_id=2, ann_vol=5.0, conviction=0.0, max_leverage=15.0)
    assert lev_low_conviction == 1.0


def test_calc_leverage_extreme_vol_hits_the_015_floor_not_zero():
    lev, _ = trade_planner.calc_leverage(
        regime_id=0, ann_vol=5.0, conviction=1.0, max_leverage=15.0)
    assert lev == 2.2   # regime_cap=15 * vol_floor=0.15 * conv_scale=1.0, rounded


def test_calc_leverage_never_below_one():
    lev, _ = trade_planner.calc_leverage(
        regime_id=2, ann_vol=100.0, conviction=0.0, max_leverage=15.0)
    assert lev >= 1.0


def test_calc_position_size_capped_by_max_position_pct():
    shares, pct = trade_planner.calc_position_size(
        capital=100_000, price=100, stop_pct=0.02, leverage=15.0,
        max_risk_pct=0.08, max_position_pct=50.0)
    assert pct == 50.0
    assert shares == 500.0


def test_calc_position_size_capped_by_leverage_not_max_position_pct():
    shares, pct = trade_planner.calc_position_size(
        capital=100_000, price=100, stop_pct=0.02, leverage=0.1,
        max_risk_pct=0.08, max_position_pct=50.0)
    assert pct == 10.0   # leverage*100 is the binding cap here, not max_position_pct
    assert shares == 100.0


def test_calc_position_size_zero_capital_returns_zero_not_error():
    assert trade_planner.calc_position_size(0, 100, 0.02, 15.0) == (0.0, 0.0)


def test_calc_position_size_zero_stop_returns_zero_not_divide_by_zero():
    assert trade_planner.calc_position_size(100_000, 100, 0.0, 15.0) == (0.0, 0.0)


def _trade(ticker, position_pct, shares, conviction=0.5):
    return {"ticker": ticker, "direction": "LONG", "position_pct": position_pct,
            "shares": shares, "conviction": conviction}


def test_apply_portfolio_risk_adjustments_noop_under_gross_cap():
    trades = [_trade("BTC", 20.0, 10.0), _trade("ETH", 30.0, 20.0)]
    out = trade_planner.apply_portfolio_risk_adjustments(trades, assets_data=None)
    assert out[0]["position_pct"] == 20.0
    assert out[1]["position_pct"] == 30.0


def test_apply_portfolio_risk_adjustments_scales_down_over_gross_cap():
    # 60 + 60 = 120% > MAX_GROSS_EXPOSURE_PCT (100%) -- must be redistributed down
    trades = [_trade("BTC", 60.0, 10.0, conviction=0.5),
              _trade("ETH", 60.0, 10.0, conviction=0.5)]
    out = trade_planner.apply_portfolio_risk_adjustments(trades, assets_data=None)
    total = sum(p["position_pct"] for p in out)
    assert total <= trade_planner.MAX_GROSS_EXPOSURE_PCT + 1e-6
    # equal conviction/position_pct -> equal weights -> both cut proportionally
    assert out[0]["position_pct"] == pytest.approx(out[1]["position_pct"])


def test_apply_portfolio_risk_adjustments_higher_conviction_keeps_more():
    trades = [_trade("BTC", 60.0, 10.0, conviction=1.0),
              _trade("ETH", 60.0, 10.0, conviction=0.1)]
    out = trade_planner.apply_portfolio_risk_adjustments(trades, assets_data=None)
    assert out[0]["position_pct"] > out[1]["position_pct"]


def test_apply_portfolio_risk_adjustments_empty_list_is_noop():
    assert trade_planner.apply_portfolio_risk_adjustments([], assets_data=None) == []


import numpy as np
import pandas as pd
from scipy import stats

_RNG = np.random.default_rng(7)
_SYNTHETIC_RETURNS = pd.Series(_RNG.standard_normal(120) * 0.02)


def test_quantile_levels_falls_back_to_narrow_fit_when_density_unavailable(monkeypatch):
    monkeypatch.setattr(trade_planner, "DENSITY_FIT_AVAILABLE", False)
    price = 100.0
    levels = trade_planner.quantile_levels(_SYNTHETIC_RETURNS, price, lookback=60)
    r = _SYNTHETIC_RETURNS.iloc[-60:].values
    best_dist, best_params = trade_planner._narrow_dist_fit(r)
    expected = price * np.exp(best_dist.ppf(0.10, *best_params))
    assert levels[0.10] == pytest.approx(expected)


def test_quantile_levels_uses_richer_fit_when_aic_bic_agree(monkeypatch):
    r = _SYNTHETIC_RETURNS.iloc[-60:].values
    params = stats.norm.fit(r)
    fake_results = {"Normal": {"params": params}}

    monkeypatch.setattr(trade_planner, "DENSITY_FIT_AVAILABLE", True)
    monkeypatch.setattr(trade_planner, "fit_distributions",
                         lambda returns: (fake_results, "Normal", "Normal"))

    price = 100.0
    levels = trade_planner.quantile_levels(_SYNTHETIC_RETURNS, price, lookback=60)
    expected = price * np.exp(stats.norm.ppf(0.10, *params))
    assert levels[0.10] == pytest.approx(expected)


def test_quantile_levels_falls_back_when_aic_bic_disagree(monkeypatch):
    r = _SYNTHETIC_RETURNS.iloc[-60:].values
    fake_results = {
        "Normal":  {"params": stats.norm.fit(r)},
        "Cauchy":  {"params": stats.cauchy.fit(r)},
    }
    monkeypatch.setattr(trade_planner, "DENSITY_FIT_AVAILABLE", True)
    monkeypatch.setattr(trade_planner, "fit_distributions",
                         lambda returns: (fake_results, "Cauchy", "Normal"))   # disagreement

    price = 100.0
    levels = trade_planner.quantile_levels(_SYNTHETIC_RETURNS, price, lookback=60)
    best_dist, best_params = trade_planner._narrow_dist_fit(r)
    expected = price * np.exp(best_dist.ppf(0.10, *best_params))
    assert levels[0.10] == pytest.approx(expected)


# quantile_extreme_signal() -- regression coverage for the 2026-07-27 fix:
# the old comparison (price vs. a price level built FROM that same price)
# was structurally almost unsatisfiable. These compare a REALIZED return
# against a return-distribution quantile directly, in the same unit.
_TIGHT_RETURNS = pd.Series(np.random.default_rng(11).standard_normal(99) * 0.01)


def test_quantile_extreme_signal_long_when_last_return_far_below_distribution():
    returns = pd.concat([_TIGHT_RETURNS, pd.Series([-0.50])], ignore_index=True)   # ~50 std devs out
    sig = trade_planner.quantile_extreme_signal(returns, lookback=60)
    assert sig["direction"] == "LONG"
    assert sig["last_return"] == pytest.approx(-0.50)
    assert sig["threshold"] is not None and sig["last_return"] < sig["threshold"]


def test_quantile_extreme_signal_short_when_last_return_far_above_distribution():
    returns = pd.concat([_TIGHT_RETURNS, pd.Series([0.50])], ignore_index=True)
    sig = trade_planner.quantile_extreme_signal(returns, lookback=60)
    assert sig["direction"] == "SHORT"
    assert sig["last_return"] == pytest.approx(0.50)
    assert sig["threshold"] is not None and sig["last_return"] > sig["threshold"]


def test_quantile_extreme_signal_none_when_last_return_is_unremarkable():
    returns = pd.concat([_TIGHT_RETURNS, pd.Series([0.0])], ignore_index=True)
    sig = trade_planner.quantile_extreme_signal(returns, lookback=60)
    assert sig["direction"] is None


def test_quantile_extreme_signal_not_circular_with_quantile_levels():
    # Regression guard for the actual bug: quantile_extreme_signal's
    # threshold must be a RETURN (small magnitude, ~0.01-0.5 range here),
    # never a price level -- catches an accidental revert to comparing
    # price against price * exp(quantile) again.
    returns = pd.concat([_TIGHT_RETURNS, pd.Series([-0.50])], ignore_index=True)
    sig = trade_planner.quantile_extreme_signal(returns, lookback=60)
    assert abs(sig["threshold"]) < 1.0   # a price-level threshold would be ~100, not < 1


def test_quantile_extreme_signal_stricter_extreme_pct_requires_a_bigger_move():
    # 2026-07-30 (aggressive profile): extreme_pct is threaded through from
    # generate_plan() so a higher-leverage tier can require a rarer move
    # before firing -- e.g. 0.97 instead of the 0.90 default. A ~1.8 std
    # move clears the ~90th percentile (default) but not the ~97th.
    returns = pd.concat([_TIGHT_RETURNS, pd.Series([0.018])], ignore_index=True)
    default_sig = trade_planner.quantile_extreme_signal(returns, lookback=60, extreme_pct=0.90)
    strict_sig = trade_planner.quantile_extreme_signal(returns, lookback=60, extreme_pct=0.97)
    assert default_sig["direction"] == "SHORT"
    assert strict_sig["direction"] is None


# gpd_var_levels() -- EVT/GPD disaster-bound estimate (2026-07-28), fit on
# rolling MC_STEPS-bar cumulative returns so it's horizon-matched against
# mc_var_levels()'s own MC_STEPS-bar-ahead simulation.
_FAT_TAILED_RETURNS = pd.Series(stats.t.rvs(df=3, scale=0.02, size=400, random_state=3))
_NORMAL_RETURNS = pd.Series(np.random.default_rng(3).standard_normal(400) * 0.02)


def test_gpd_var_levels_none_when_evt_unavailable(monkeypatch):
    monkeypatch.setattr(trade_planner, "EVT_AVAILABLE", False)
    assert trade_planner.gpd_var_levels(_FAT_TAILED_RETURNS, 100.0) is None


def test_gpd_var_levels_none_on_insufficient_history():
    short_returns = _FAT_TAILED_RETURNS.iloc[:50]   # well under horizon(21) + 90
    assert trade_planner.gpd_var_levels(short_returns, 100.0) is None


def test_gpd_var_levels_down_below_price_up_above_price():
    price = 100.0
    gpd = trade_planner.gpd_var_levels(_FAT_TAILED_RETURNS, price)
    assert gpd is not None
    assert gpd["gpd_down"] < price
    assert gpd["gpd_up"] > price


def test_gpd_var_levels_wider_on_genuinely_fat_tailed_data_than_normal():
    # Same scale, different shape -- Student-t(df=3) has materially fatter
    # tails than a Normal at the same std. The GPD fit should reflect that:
    # a wider (further from price) downside bound on the fat-tailed series.
    price = 100.0
    gpd_fat = trade_planner.gpd_var_levels(_FAT_TAILED_RETURNS, price)
    gpd_normal = trade_planner.gpd_var_levels(_NORMAL_RETURNS, price)
    assert gpd_fat is not None and gpd_normal is not None
    assert gpd_fat["gpd_down"] < gpd_normal["gpd_down"]
