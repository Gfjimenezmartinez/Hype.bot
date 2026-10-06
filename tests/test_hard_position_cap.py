"""
Tests for _apply_hard_position_cap() (2026-09-16, explicit user request
following an architecture review's point almost verbatim: "A dumb, hard
per-position cap that sits outside the optimizer is cheap insurance").
portfolio_allocator.py's joint solve is an OPTIMIZER with a fallback path
-- _run_portfolio_allocator()'s own `except Exception` branch leaves every
candidate at its RAW pre-allocation size if the allocator fails entirely.
MAX_POSITION_PCT itself is 100% for main/restart, deliberately, on the
assumption the allocator is the real backstop -- this is a SEPARATE
ceiling that runs unconditionally regardless of whether that assumption
held this cycle.

No live network/broker -- pure function.
"""
import importlib

import pytest

live_executor = importlib.import_module("30_live_executor")


def _plan(ticker, position_pct, shares=100.0):
    return {"ticker": ticker, "position_pct": position_pct, "shares": shares}


def test_no_op_when_all_plans_under_the_cap():
    plans = [_plan("A", 30.0), _plan("B", 64.9)]
    live_executor._apply_hard_position_cap(plans)
    assert plans[0]["position_pct"] == 30.0
    assert plans[1]["position_pct"] == 64.9


def test_exactly_at_the_cap_is_not_clamped():
    plans = [_plan("A", live_executor.HARD_MAX_SINGLE_POSITION_PCT)]
    live_executor._apply_hard_position_cap(plans)
    assert plans[0]["position_pct"] == live_executor.HARD_MAX_SINGLE_POSITION_PCT
    assert plans[0]["shares"] == 100.0   # untouched


def test_over_the_cap_gets_clamped_to_exactly_the_ceiling():
    plans = [_plan("A", 100.0, shares=100.0)]
    live_executor._apply_hard_position_cap(plans)
    assert plans[0]["position_pct"] == pytest.approx(live_executor.HARD_MAX_SINGLE_POSITION_PCT)


def test_shares_shrink_proportionally_with_position_pct():
    plans = [_plan("A", 100.0, shares=100.0)]
    live_executor._apply_hard_position_cap(plans)
    expected_shares = 100.0 * (live_executor.HARD_MAX_SINGLE_POSITION_PCT / 100.0)
    assert plans[0]["shares"] == pytest.approx(expected_shares)


def test_the_insurance_scenario_uncapped_optimizer_failure():
    # Directly models the failure mode this exists for: the allocator
    # raised, its own except-block left this plan at a raw, uncapped
    # 100% pre-allocation size -- this is the ONLY thing standing between
    # that and a real order.
    plans = [_plan("WHOLE_BOOK", 100.0, shares=5000.0)]
    live_executor._apply_hard_position_cap(plans)
    assert plans[0]["position_pct"] == pytest.approx(65.0)
    assert plans[0]["shares"] == pytest.approx(3250.0)   # 5000 * 0.65


def test_only_the_offending_plan_is_touched_others_pass_through():
    plans = [_plan("SAFE", 20.0, shares=50.0), _plan("OVER", 90.0, shares=200.0)]
    live_executor._apply_hard_position_cap(plans)
    assert plans[0]["position_pct"] == 20.0
    assert plans[0]["shares"] == 50.0
    assert plans[1]["position_pct"] == pytest.approx(65.0)
    assert plans[1]["shares"] < 200.0


def test_missing_position_pct_is_a_silent_noop():
    plans = [{"ticker": "NO_PCT", "shares": 10.0}]
    live_executor._apply_hard_position_cap(plans)   # must not raise
    assert plans[0]["shares"] == 10.0


def test_zero_position_pct_from_a_zeroed_allocator_candidate_is_untouched():
    plans = [_plan("ZEROED", 0.0, shares=0.0)]
    live_executor._apply_hard_position_cap(plans)
    assert plans[0]["position_pct"] == 0.0


def test_empty_list_is_a_noop():
    live_executor._apply_hard_position_cap([])   # must not raise
