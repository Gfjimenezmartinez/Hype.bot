"""
Tests for _rescue_leverage_for_margin_floor() (2026-09-16, real finding
the same night RISK_PROFILES["main"]["max_leverage"] was raised to 25x:
raising the leverage ceiling pushed calc_leverage() to size several
otherwise-healthy candidates (real example: DOGE, $56 notional -- clears
MIN_TRADE_NOTIONAL_FLOOR comfortably -- but only $6.15 margin) at HIGHER
leverage than before, which SHRINKS margin for the same notional (margin
= notional/leverage -- risk-in-dollars is set by price levels, not
leverage). The leverage increase was making MORE trades miss the margin
floor, not fewer. Reducing leverage for a single trade changes nothing
about its risk, only which broker/leverage combo backs it -- this
rescues an otherwise-good, adequately-sized candidate instead of skipping
it outright.

No live network -- pure function.
"""
import importlib

import pytest

live_executor = importlib.import_module("30_live_executor")


def test_returns_none_when_notional_itself_is_too_small():
    # $10 notional can never clear a $15 margin floor at ANY leverage <= 1x
    # (margin can only get smaller as leverage rises above 1x, and margin
    # can't exceed notional at 1x) -- not a leverage problem.
    floor = live_executor.MIN_TRADE_MARGIN_FLOOR
    assert live_executor._rescue_leverage_for_margin_floor(floor - 1.0, 5.0) is None


def test_returns_none_when_leverage_is_not_the_cause():
    # notional=100, leverage=2 -> margin=50, already well above the floor --
    # the caller wouldn't actually reach this function in that case, but
    # the function itself should still recognize nothing needs rescuing.
    assert live_executor._rescue_leverage_for_margin_floor(100.0, 2.0) is None


def test_rescues_the_real_dogecoin_incident_shape():
    # The actual numbers from the live incident this was built for:
    # $56.14 notional, 9.1x leverage -> $6.17 margin, below the $15 floor.
    rescued = live_executor._rescue_leverage_for_margin_floor(56.14, 9.1)
    assert rescued is not None
    assert rescued == pytest.approx(56.14 / 15.0)
    # Confirm the rescued leverage actually clears the floor.
    assert 56.14 / rescued >= live_executor.MIN_TRADE_MARGIN_FLOOR - 1e-9


def test_rescued_leverage_is_lower_than_the_original():
    rescued = live_executor._rescue_leverage_for_margin_floor(56.14, 9.1)
    assert rescued < 9.1


def test_never_rescues_below_the_minimum_leverage_floor():
    # notional exactly at MIN_TRADE_MARGIN_FLOOR -> max_leverage_for_floor == 1.0
    floor = live_executor.MIN_TRADE_MARGIN_FLOOR
    rescued = live_executor._rescue_leverage_for_margin_floor(floor + 0.01, 50.0)
    assert rescued >= live_executor.RESCUE_LEVERAGE_MIN


def test_rescue_never_increases_leverage():
    # A large notional with already-low leverage must never come back
    # HIGHER than requested -- this function only ever reduces.
    rescued = live_executor._rescue_leverage_for_margin_floor(1000.0, 1.5)
    assert rescued is None   # margin already 1000/1.5=666, nothing to rescue


def test_boundary_notional_exactly_at_margin_floor():
    floor = live_executor.MIN_TRADE_MARGIN_FLOOR
    rescued = live_executor._rescue_leverage_for_margin_floor(floor, 2.0)
    assert rescued == pytest.approx(1.0)
