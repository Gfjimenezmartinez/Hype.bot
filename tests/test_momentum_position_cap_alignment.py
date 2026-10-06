"""
Regression test for 30_live_executor.py's MOMENTUM_MAX_POSITION_PCT --
2026-10-01, real finding: this per-ticker cap (used inside calc_position_
size() for every momentum candidate, before it ever reaches the
allocator) was set to 70.0, WIDER than HARD_MAX_SINGLE_POSITION_PCT
(65.0, the portfolio-level backstop, explicit user request). Confirmed
live via shadow_allocator_log.csv: whenever every other candidate got
filtered out that cycle (conviction floor, already-positioned, cooldowns
-- all working as designed) and exactly one momentum candidate reached
the allocator alone, its concave objective correctly gave it scale=1.0
(nothing to diversify against with a single candidate -- not a
miscalibration). If that lone candidate's own raw size already sat at
the old 70% ceiling, the result was exactly 70%, which then ALWAYS
tripped the 65% hard cap -- a routine, guaranteed clamp (HBAR 18:44:07,
ICP 16:01:07 on 2026-09-30, both real cycles) rather than the rare
"insurance against an optimizer failure" that backstop is meant to be.
"""
import importlib

import pytest

live_executor = importlib.import_module("30_live_executor")
trade_planner = importlib.import_module("17_trade_planner")


def test_momentum_cap_no_longer_exceeds_the_hard_backstop():
    # The actual invariant this fix establishes -- the per-ticker ceiling
    # calc_position_size() enforces for momentum can never exceed the
    # portfolio-level backstop that's supposed to be the ultimate bound.
    assert live_executor.MOMENTUM_MAX_POSITION_PCT <= live_executor.HARD_MAX_SINGLE_POSITION_PCT


def test_lone_momentum_candidate_at_the_cap_no_longer_trips_the_hard_backstop():
    # Replicates the real HBAR/ICP shape: a single momentum candidate,
    # correctly capped at MOMENTUM_MAX_POSITION_PCT by calc_position_size
    # itself (as if it were the only candidate the allocator saw that
    # cycle, scale=1.0). Before the fix this landed at 70% and the hard
    # cap below had to clamp it; after, it already sits at exactly 65%,
    # so the hard cap has nothing left to do.
    # stop_pct=0.03 keeps the UNCAPPED risk-based position_pct
    # (max_risk_pct/stop_pct*100 = 4.5/0.03 = 150%) and leverage*100 (350%)
    # both well above either ceiling, so max_position_pct is the one
    # that actually binds -- same shape as the real HBAR/ICP cycles.
    shares, position_pct = trade_planner.calc_position_size(
        capital=700.0, price=0.1069, stop_pct=0.03, leverage=3.5,
        max_risk_pct=live_executor.MOMENTUM_MAX_RISK_PCT,
        max_position_pct=live_executor.MOMENTUM_MAX_POSITION_PCT)
    assert position_pct == pytest.approx(live_executor.MOMENTUM_MAX_POSITION_PCT)

    plan = {"ticker": "HBAR", "shares": shares, "position_pct": position_pct}
    live_executor._apply_hard_position_cap([plan])
    # Unchanged -- already at or under the hard cap, nothing to clamp.
    assert plan["position_pct"] == pytest.approx(position_pct)
    assert plan["shares"] == pytest.approx(shares)


def test_a_candidate_that_would_have_hit_the_old_70_pct_is_now_capped_at_65_by_sizing_itself():
    # Direct before/after comparison at calc_position_size's own level --
    # same inputs, old cap vs new cap.
    shares_old, pct_old = trade_planner.calc_position_size(
        capital=700.0, price=0.1069, stop_pct=0.03, leverage=3.5,
        max_risk_pct=live_executor.MOMENTUM_MAX_RISK_PCT, max_position_pct=70.0)
    shares_new, pct_new = trade_planner.calc_position_size(
        capital=700.0, price=0.1069, stop_pct=0.03, leverage=3.5,
        max_risk_pct=live_executor.MOMENTUM_MAX_RISK_PCT,
        max_position_pct=live_executor.MOMENTUM_MAX_POSITION_PCT)
    assert pct_old == pytest.approx(70.0)
    assert pct_new == pytest.approx(65.0)
    assert shares_new < shares_old
