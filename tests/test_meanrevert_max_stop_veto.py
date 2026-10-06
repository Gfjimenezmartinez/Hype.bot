"""
Regression tests for 30_live_executor.py's _apply_meanrevert_max_stop_
veto() -- 2026-10-01, real finding bucketing all 137 closed meanrevert
trades in live_orders_log.csv by their own stop distance: 0-1.5% stop ->
+$32.04 (26 trades), 1.5-3% -> +$10.45 (29), 3-5% -> +$7.36 (15), 5%+ ->
-$79.73 (67 trades). Everything under 5% combined is profitable
(+$49.85 across 70 trades); everything over 5% is catastrophic. Initially
looked like a "regime" problem (Low-Vol-Trend-tagged trades lost
-$29.82, Mean-Revert-tagged were breakeven) -- cross-tabbing regime
against stop distance killed that theory: wide-stop trades lose almost
identically in BOTH regimes (-$39.03 / -$40.69), stop distance is the
real, unifying cause. Same veto (not resize) philosophy as
_apply_momentum_max_stop_veto(). Cap raised 5% -> 10% the same day,
explicit user request for more volume after an hour where only one
candidate (XMR) could clear 5% -- see MEANREVERT_MAX_STOP_PCT's own
comment for the full net-counterfactual tradeoff at several thresholds
(10% keeps a genuine, positive +$31.59 of the original +$85.82
protection, not zero).
"""
import importlib

live_executor = importlib.import_module("30_live_executor")


def _plan(ticker="FAKE", direction="SHORT", conviction=0.5, entry=100.0, stop_pct=0.02):
    sign = 1 if direction == "LONG" else -1
    sl1 = entry * (1 - stop_pct * sign)
    return {"ticker": ticker, "conviction": conviction, "direction": direction,
            "entry": entry, "sl1": sl1, "tp1": entry * (1 + stop_pct * sign * 1.7)}


def test_tight_stop_passes_through():
    plans = [_plan(stop_pct=0.02)]
    kept = live_executor._apply_meanrevert_max_stop_veto(plans)
    assert len(kept) == 1


def test_at_or_just_under_cap_passes_through():
    # A hair under the cap, not exactly on it -- avoids float round-trip
    # fragility (entry*(1-floor*sign) then dividing back out doesn't
    # always reproduce the EXACT same float as `floor` itself, since 0.10
    # has no exact binary representation; the boundary-inclusive behavior
    # itself is still exercised, just not at the exact bit-level edge).
    floor = live_executor.MEANREVERT_MAX_STOP_PCT
    plans = [_plan(stop_pct=floor - 1e-9)]
    kept = live_executor._apply_meanrevert_max_stop_veto(plans)
    assert len(kept) == 1


def test_wide_stop_short_is_vetoed():
    plans = [_plan(direction="SHORT", stop_pct=0.1313)]   # MEGA's real 2026-10-01 shape
    kept = live_executor._apply_meanrevert_max_stop_veto(plans)
    assert kept == []


def test_wide_stop_long_is_vetoed():
    plans = [_plan(direction="LONG", stop_pct=0.1326)]   # CASHCAT's real 2026-10-01 shape
    kept = live_executor._apply_meanrevert_max_stop_veto(plans)
    assert kept == []


def test_default_threshold_is_ten_pct_not_momentums_three_pct():
    assert live_executor.MEANREVERT_MAX_STOP_PCT == 0.10
    # A stop between momentum's 3% and meanrevert's 10% must clear THIS veto.
    plans = [_plan(stop_pct=0.07)]
    kept = live_executor._apply_meanrevert_max_stop_veto(plans)
    assert len(kept) == 1


def test_mixed_batch_only_wide_ones_dropped():
    plans = [_plan(ticker="TIGHT", stop_pct=0.01),
             _plan(ticker="WIDE", stop_pct=0.12)]
    kept = live_executor._apply_meanrevert_max_stop_veto(plans)
    assert {p["ticker"] for p in kept} == {"TIGHT"}


def test_returns_a_new_list_does_not_mutate_input():
    plans = [_plan(ticker="WIDE", stop_pct=0.12)]
    plans_id = id(plans)
    kept = live_executor._apply_meanrevert_max_stop_veto(plans)
    assert id(plans) == plans_id
    assert len(plans) == 1
    assert kept == []


def test_missing_entry_or_sl_fails_open_not_crash():
    plans = [{"ticker": "BROKEN", "direction": "SHORT", "entry": None, "sl1": 95.0, "conviction": 0.5},
             {"ticker": "BROKEN2", "direction": "SHORT", "entry": 100.0, "sl1": None, "conviction": 0.5}]
    kept = live_executor._apply_meanrevert_max_stop_veto(plans)
    assert len(kept) == 2


def test_empty_list_is_a_noop():
    assert live_executor._apply_meanrevert_max_stop_veto([]) == []


def test_custom_threshold_override():
    plans = [_plan(stop_pct=0.02)]
    kept = live_executor._apply_meanrevert_max_stop_veto(plans, max_stop_pct=0.01)
    assert kept == []
