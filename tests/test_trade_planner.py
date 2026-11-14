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


def test_calc_position_size_zero_price_returns_zero():
    assert trade_planner.calc_position_size(100_000, 0.0, 0.02, 15.0) == (0.0, 0.0)


def test_calc_position_size_negative_stop_pct_treated_as_its_magnitude():
    # abs(stop_pct) is applied downstream -- a negative input must size
    # identically to its positive magnitude, not be rejected as degenerate.
    shares_pos, pct_pos = trade_planner.calc_position_size(100_000, 100, 0.02, 15.0)
    shares_neg, pct_neg = trade_planner.calc_position_size(100_000, 100, -0.02, 15.0)
    assert shares_neg == shares_pos
    assert pct_neg == pct_pos


def test_calc_position_size_sub_cent_asset_sizes_normally_not_zero():
    # Real bug, 2026-10-01: the OLD code rejected any (price, stop_pct) pair
    # whose product (risk_per_share) fell under an absolute $0.001 floor --
    # which a perfectly ordinary stop on a sub-cent asset clears easily.
    # Confirmed live on KBONK ($0.00386) and PUMP ($0.0057-0.0059), both
    # whole-units-only on Hyperliquid: every single candidate silently
    # zeroed out regardless of conviction/equity. A cheap asset is SUPPOSED
    # to need a large raw share count for the same dollar risk -- that's
    # not degenerate, and the leverage/max_position_pct cap just below
    # already clamps it safely either way.
    shares, pct = trade_planner.calc_position_size(
        capital=685.0, price=0.003875, stop_pct=0.05, leverage=1.5,
        max_risk_pct=0.045, max_position_pct=70.0)
    assert shares > 0
    assert pct > 0


def test_calc_position_size_extremely_tight_stop_on_a_cheap_asset_also_sizes():
    # Even a TIGHT stop (small risk_per_share from the other factor) on a
    # cheap asset must not be rejected -- only a truly zero price or stop
    # is degenerate, not a small risk_per_share product.
    shares, pct = trade_planner.calc_position_size(
        capital=685.0, price=0.0038, stop_pct=0.005, leverage=1.5,
        max_risk_pct=0.045, max_position_pct=70.0)
    assert shares > 0
    assert pct > 0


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


# ============================================================
# barrier_hit_probability() -- 2026-09-14, explicit user request: "a
# mathematical formula that tells us the probability it will hit this SL
# or TP, and that should also influence our decision." Closed-form two-
# absorbing-barrier hitting probability for log-price modeled as
# Brownian motion (see the function's own docstring for the derivation).
# ============================================================

def test_barrier_hit_probability_symmetric_driftless_is_fifty_fifty():
    # SL and TP equidistant from entry in PRICE terms and mu=0 (a driftless
    # price is a martingale) -> no reason to favor either barrier.
    p = trade_planner.barrier_hit_probability(100.0, 90.0, 110.0, "LONG", sigma=0.02)
    assert p == pytest.approx(0.5, abs=1e-3)


def test_barrier_hit_probability_driftless_equals_price_martingale_ratio():
    # Optional stopping on a martingale price: P(TP first) = (entry-sl)/(tp-sl),
    # for any sigma, both directions (2026-10-28 Ito-drift fix).
    for sigma in (0.01, 0.05, 0.3):
        assert trade_planner.barrier_hit_probability(100.0, 95.0, 110.0, "LONG", sigma=sigma) == pytest.approx(5 / 15)
        assert trade_planner.barrier_hit_probability(100.0, 105.0, 90.0, "SHORT", sigma=sigma) == pytest.approx(5 / 15)


def test_barrier_hit_probability_closer_tp_is_more_likely_long():
    p = trade_planner.barrier_hit_probability(100.0, 80.0, 102.0, "LONG", sigma=0.02)
    assert p > 0.5


def test_barrier_hit_probability_closer_sl_is_less_likely_long():
    p = trade_planner.barrier_hit_probability(100.0, 98.0, 150.0, "LONG", sigma=0.02)
    assert p < 0.5


def test_barrier_hit_probability_short_direction_mirrors_long():
    # SHORT: sl above entry, tp below entry -- same symmetric-distance
    # setup as the driftless LONG case above should still give ~0.5.
    p = trade_planner.barrier_hit_probability(100.0, 110.0, 90.0, "SHORT", sigma=0.02)
    assert p == pytest.approx(0.5, abs=1e-3)


def test_barrier_hit_probability_short_closer_tp_is_more_likely():
    p = trade_planner.barrier_hit_probability(100.0, 120.0, 98.0, "SHORT", sigma=0.02)
    assert p > 0.5


def test_barrier_hit_probability_is_pure_geometry_when_driftless_no_sigma_dependence():
    # The whole point of the driftless (mu=0) limit: only the barrier
    # geometry matters, not sigma's absolute value.
    p_low_vol  = trade_planner.barrier_hit_probability(100.0, 90.0, 105.0, "LONG", sigma=0.01)
    p_high_vol = trade_planner.barrier_hit_probability(100.0, 90.0, 105.0, "LONG", sigma=0.10)
    assert p_low_vol == pytest.approx(p_high_vol)


def test_barrier_hit_probability_positive_drift_toward_target_raises_probability():
    driftless = trade_planner.barrier_hit_probability(100.0, 90.0, 110.0, "LONG", sigma=0.02, mu=0.0)
    with_drift = trade_planner.barrier_hit_probability(100.0, 90.0, 110.0, "LONG", sigma=0.02, mu=0.01)
    assert with_drift > driftless


def test_barrier_hit_probability_drift_toward_stop_lowers_probability():
    driftless = trade_planner.barrier_hit_probability(100.0, 90.0, 110.0, "LONG", sigma=0.02, mu=0.0)
    against = trade_planner.barrier_hit_probability(100.0, 90.0, 110.0, "LONG", sigma=0.02, mu=-0.01)
    assert against < driftless


def test_barrier_hit_probability_short_drift_sign_is_mirrored():
    # Positive mu (underlying tends to rise) should HURT a SHORT's odds
    # of hitting its (lower) target first, same real-world direction as
    # the LONG "drift toward stop" case above, expressed with mu's sign
    # meaning "drift in the underlying," not "drift favorable to this trade."
    driftless = trade_planner.barrier_hit_probability(100.0, 110.0, 90.0, "SHORT", sigma=0.02, mu=0.0)
    against = trade_planner.barrier_hit_probability(100.0, 110.0, 90.0, "SHORT", sigma=0.02, mu=0.01)
    assert against < driftless


def test_barrier_hit_probability_extreme_drift_saturates_without_error():
    # Must not raise/overflow-to-nan for a huge theta -- clipped internally.
    p_up = trade_planner.barrier_hit_probability(100.0, 90.0, 110.0, "LONG", sigma=0.001, mu=10.0)
    p_down = trade_planner.barrier_hit_probability(100.0, 90.0, 110.0, "LONG", sigma=0.001, mu=-10.0)
    assert p_up == pytest.approx(1.0, abs=1e-6)
    assert p_down == pytest.approx(0.0, abs=1e-6)


def test_barrier_hit_probability_sl_on_wrong_side_is_degenerate_neutral():
    # sl above entry on a LONG (should be below) -- a malformed plan, not
    # a real trade -- fail neutral rather than a nonsensical number.
    assert trade_planner.barrier_hit_probability(100.0, 105.0, 110.0, "LONG", sigma=0.02) == 0.5


def test_barrier_hit_probability_tp_on_wrong_side_is_degenerate_neutral():
    assert trade_planner.barrier_hit_probability(100.0, 90.0, 95.0, "SHORT", sigma=0.02) == 0.5


def test_barrier_hit_probability_invalid_direction_is_degenerate_neutral():
    assert trade_planner.barrier_hit_probability(100.0, 90.0, 110.0, "SIDEWAYS", sigma=0.02) == 0.5


def test_barrier_hit_probability_missing_or_zero_sigma_is_degenerate_neutral():
    assert trade_planner.barrier_hit_probability(100.0, 90.0, 110.0, "LONG", sigma=0.0) == 0.5
    assert trade_planner.barrier_hit_probability(100.0, 90.0, 110.0, "LONG", sigma=None) == 0.5
    assert trade_planner.barrier_hit_probability(100.0, 90.0, 110.0, "LONG", sigma=float("nan")) == 0.5


def test_barrier_hit_probability_always_within_unit_interval():
    rng = np.random.default_rng(5)
    for _ in range(200):
        entry = 100.0
        sl_dist = rng.uniform(0.01, 0.5)
        tp_dist = rng.uniform(0.01, 0.5)
        direction = "LONG" if rng.random() < 0.5 else "SHORT"
        sl = entry * np.exp(-sl_dist) if direction == "LONG" else entry * np.exp(sl_dist)
        tp = entry * np.exp(tp_dist) if direction == "LONG" else entry * np.exp(-tp_dist)
        mu = rng.uniform(-0.05, 0.05)
        sigma = rng.uniform(0.001, 0.2)
        p = trade_planner.barrier_hit_probability(entry, sl, tp, direction, sigma=sigma, mu=mu)
        assert 0.0 <= p <= 1.0


def test_hit_probability_floor_is_a_real_module_constant():
    assert 0.0 < trade_planner.HIT_PROBABILITY_FLOOR < 0.5


# 2026-11-14: 30_live_executor passes fc_total_threshold=inf (MEANREVERT_FORECAST_BRANCH
# False) to switch off the mean-revert regime's Kalman+MRAC fallback branch.
def _forecast_only_setup(monkeypatch):
    rng = np.random.default_rng(11)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.02, 200)))
    df = pd.DataFrame({"open": close, "high": close * 1.01, "low": close * 0.99, "close": close,
                       "volume": 1.0}, index=pd.date_range("2026-01-01", periods=200, freq="D"))
    df["log_return"] = np.log(df["close"]).diff()
    df["simple_return"] = df["close"].pct_change()
    df = df.dropna()
    monkeypatch.setattr(trade_planner, "detect_regime", lambda df, ticker=None: (1, "Mean-Revert", "MEAN-REVERT"))
    monkeypatch.setattr(trade_planner, "forecast_return",
                        lambda r, horizon=5, df=None, ticker=None: (0.05, np.full(5, 0.01), "test"))
    monkeypatch.setattr(trade_planner, "quantile_extreme_signal",
                        lambda r, lookback=60, extreme_pct=0.90: {"direction": None, "last_return": 0.0, "threshold": None})
    monkeypatch.setattr(trade_planner, "detect_trend", lambda close, **k: ("NEUTRAL", 0.0))
    monkeypatch.setattr(trade_planner, "_get_strategy_override", lambda ticker: (None, None))
    return df


def test_forecast_branch_fires_at_default_threshold(monkeypatch):
    df = _forecast_only_setup(monkeypatch)
    plan = trade_planner.generate_plan(None, df)
    assert plan["direction"] == "LONG"


def test_infinite_threshold_turns_the_forecast_branch_off(monkeypatch):
    df = _forecast_only_setup(monkeypatch)
    plan = trade_planner.generate_plan(None, df, fc_total_threshold=float("inf"))
    assert plan["direction"] == "NO TRADE"
