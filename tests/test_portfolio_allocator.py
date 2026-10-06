"""
Structural correctness tests for portfolio_allocator.py -- proves the
3 named heuristic bugs it replaces (see that module's own docstring)
are actually fixed, via synthetic adversarial cases designed to trigger
each one specifically. NOT a retroactive P&L backtest -- see
portfolio_allocator.py's "HONEST LIMIT on validation" section for why
live_orders_log.csv can't support one (SKIPPED rows record size=0, not
what would have been attempted).
"""
import pytest

cp = pytest.importorskip("cvxpy")

import portfolio_allocator as pa


def _cand(id, conviction, notional, margin):
    return {"id": id, "conviction": conviction, "notional": notional, "margin": margin}


def test_redistributes_leftover_from_capped_position():
    """
    OLD BUG (apply_portfolio_risk_adjustments stage 1): a single-pass
    proportional clip doesn't hand a capped candidate's UNUSED budget
    back to the rest -- the book can end up under the exposure cap it
    was supposed to fill. Here A has a small appetite (its own
    precomputed notional/margin, i.e. calc_position_size's own ceiling
    already capped it before this module ever sees it) that saturates
    at s=1 well before the shared exposure budget is exhausted; B wants
    much more but at lower conviction. A joint LP should max out A
    (more conviction-efficient per unit exposure: 0.9 vs 0.5) AND still
    hand every remaining unit of the exposure budget to B, rather than
    leaving it unused the way an independent per-candidate clip would.
    """
    equity = 1000.0
    candidates = [
        _cand("A", conviction=0.9, notional=100.0, margin=10.0),    # small appetite, saturates fast
        _cand("B", conviction=0.5, notional=2000.0, margin=200.0),  # huge appetite, lower conviction
    ]
    scales, diag = pa.allocate_capital(
        candidates, existing_margin_used=0.0, equity=equity,
        utilization_ceiling_pct=80.0,      # margin budget = 800 -- not the binding constraint here
        max_gross_exposure_pct=100.0,      # exposure budget = 1000 -- the binding constraint
    )
    assert diag["solver"] == "cvxpy"
    assert scales["A"] == pytest.approx(1.0, abs=1e-4)          # fully funded, its own small ceiling
    assert scales["B"] == pytest.approx(0.45, abs=1e-3)         # gets ALL the exposure A left behind
    exposure_used = scales["A"] * 100.0 + scales["B"] * 2000.0
    assert exposure_used == pytest.approx(1000.0, abs=1.0)      # the full budget, nothing stranded


def test_tight_budget_favors_higher_conviction_over_list_order():
    """
    OLD BUG (_fit_plan_to_utilization_ceiling's greedy per-ticker loop):
    whichever candidate is processed FIRST gets full size; a later,
    higher-conviction candidate gets whatever's left over, or nothing.
    Here the budget can fund at most one of two equally-sized
    candidates -- the LP must prefer the higher-conviction one
    regardless of which order they're passed in.
    """
    equity = 100.0
    low_first = [
        _cand("LOW", conviction=0.3, notional=90.0, margin=90.0),
        _cand("HIGH", conviction=0.9, notional=90.0, margin=90.0),
    ]
    high_first = [
        _cand("HIGH", conviction=0.9, notional=90.0, margin=90.0),
        _cand("LOW", conviction=0.3, notional=90.0, margin=90.0),
    ]
    for candidates in (low_first, high_first):
        scales, diag = pa.allocate_capital(
            candidates, existing_margin_used=0.0, equity=equity,
            utilization_ceiling_pct=100.0,   # margin budget = 100 -- only one candidate fits
            max_gross_exposure_pct=200.0,
        )
        assert scales["HIGH"] > scales["LOW"]
        assert scales["HIGH"] == pytest.approx(1.0, abs=1e-3)
        assert scales["LOW"] == pytest.approx(0.0, abs=1e-3)


def test_correlated_pair_cut_but_uncorrelated_untouched():
    """
    OLD BUG (apply_portfolio_risk_adjustments stage 2): the copula
    concentration check cuts EVERY position by the same factor the
    instant risk_mult > 1.3, even though per-pair tail dependence is
    available. Here A and B are highly correlated (tail_dep=0.9); C is
    uncorrelated with either. A+B should be constrained by the pair
    budget; C should be untouched by that constraint (only the shared
    margin/exposure budgets should ever move C, and this scenario gives
    it plenty of room).
    """
    equity = 1000.0
    candidates = [
        _cand("A", conviction=0.8, notional=400.0, margin=40.0),
        _cand("B", conviction=0.8, notional=400.0, margin=40.0),
        _cand("C", conviction=0.8, notional=400.0, margin=40.0),
    ]
    pair_tail_dep = {("A", "B"): 0.9}
    scales, diag = pa.allocate_capital(
        candidates, existing_margin_used=0.0, equity=equity,
        utilization_ceiling_pct=80.0, max_gross_exposure_pct=100.0,
        pair_tail_dep=pair_tail_dep, pair_budget_frac=0.35,
    )
    # C shares no pair constraint and there's ample margin/exposure room for
    # all three (120 margin vs 800 budget, 1200 notional vs 1000 exposure cap
    # -- exposure is the only binding shared constraint, split evenly across
    # equal conviction/notional candidates) -- C should not be singled out
    # below what the shared constraints alone would give it.
    #
    # A and B, constrained by their pair budget, should be scaled down from
    # what they'd get without the correlation constraint.
    solo_ab = pa.allocate_capital(
        [_cand("A", conviction=0.8, notional=400.0, margin=40.0)],
        existing_margin_used=0.0, equity=equity,
        utilization_ceiling_pct=80.0, max_gross_exposure_pct=100.0,
    )[0]["A"]
    assert scales["A"] < solo_ab
    assert scales["B"] < solo_ab
    # C should do meaningfully better than the correlated pair in this cycle.
    assert scales["C"] > scales["A"]
    assert scales["C"] > scales["B"]


def test_respects_min_notional_floor_instead_of_leaving_a_token_size():
    """A candidate whose fair share of a tight budget would round to a
    token size should be zeroed out entirely (freeing its share for the
    rest), never left resting at a sub-floor notional. With the concave
    (sqrt) objective, a candidate's fair share scales roughly with
    conviction^2 -- C's conviction (0.1) is far below A/B's (0.9/0.85),
    so its un-floored share works out to ~$6 notional against a $25
    floor, forcing a zero-and-resolve pass."""
    equity = 1000.0
    candidates = [
        _cand("A", conviction=0.9, notional=1000.0, margin=1000.0),
        _cand("B", conviction=0.85, notional=1000.0, margin=1000.0),
        _cand("C", conviction=0.1, notional=1000.0, margin=1000.0),
    ]
    scales, diag = pa.allocate_capital(
        candidates, existing_margin_used=0.0, equity=equity,
        utilization_ceiling_pct=100.0, max_gross_exposure_pct=1000.0,
        min_trade_notional_floor=25.0,
    )
    for cid, scale in scales.items():
        notional = next(c["notional"] for c in candidates if c["id"] == cid)
        assert scale == 0.0 or scale * notional >= 25.0 - 1e-6
    assert scales["C"] == 0.0
    assert "C" in diag.get("zeroed_below_floor", [])
    # A and B should have absorbed C's freed-up margin budget, not left it stranded.
    assert scales["A"] > 0.4 and scales["B"] > 0.4


def test_existing_margin_used_shrinks_available_budget():
    """Margin already committed by open positions must reduce THIS
    cycle's budget -- proving the LP actually reads existing_margin_used
    rather than pricing the whole ceiling as free every cycle."""
    equity = 1000.0
    candidates = [_cand("X", conviction=0.8, notional=500.0, margin=100.0)]
    scales_empty, _ = pa.allocate_capital(
        candidates, existing_margin_used=0.0, equity=equity,
        utilization_ceiling_pct=80.0, max_gross_exposure_pct=100.0,
    )
    scales_loaded, _ = pa.allocate_capital(
        candidates, existing_margin_used=750.0, equity=equity,   # only 50 margin room left (800-750)
        utilization_ceiling_pct=80.0, max_gross_exposure_pct=100.0,
    )
    assert scales_empty["X"] == pytest.approx(1.0, abs=1e-3)
    assert scales_loaded["X"] < scales_empty["X"]
    assert scales_loaded["X"] == pytest.approx(0.5, abs=1e-2)   # 50/100 margin room


def test_order_independence_full_scenario():
    """Shuffling candidate order must never change the solved scales --
    the defining property the greedy loop it replaces did NOT have."""
    equity = 500.0
    base = [
        _cand("A", 0.9, 200.0, 40.0), _cand("B", 0.5, 150.0, 30.0),
        _cand("C", 0.7, 300.0, 60.0), _cand("D", 0.3, 100.0, 20.0),
    ]
    scales1, _ = pa.allocate_capital(base, 0.0, equity, 80.0, 100.0)
    scales2, _ = pa.allocate_capital(list(reversed(base)), 0.0, equity, 80.0, 100.0)
    for cid in ("A", "B", "C", "D"):
        assert scales1[cid] == pytest.approx(scales2[cid], abs=1e-3)


def test_concave_objective_diversifies_similar_convictions():
    """
    Regression test for the real finding this module's docstring
    documents (2026-09-13): a plain LINEAR objective, tested against
    real same-cycle momentum candidates, put 100% of the budget into the
    single highest-conviction candidate and zeroed 5 other real SHORT
    signals -- a thin 0.53-vs-0.45 conviction gap is not enough basis to
    justify all-or-nothing concentration. Reproduces that exact shape
    (6 near-identical candidates, one slightly ahead) and asserts the
    concave objective spreads the budget across MULTIPLE candidates
    instead of collapsing to one.
    """
    equity = 237.25
    candidates = [
        _cand("DOT", 0.45, 166.07, 61.51), _cand("ETHFI", 0.45, 166.08, 61.51),
        _cand("XPL", 0.45, 166.08, 61.51), _cand("ETH", 0.53, 166.04, 59.30),
        _cand("BNB", 0.45, 166.05, 61.50), _cand("ADA", 0.45, 166.07, 61.51),
    ]
    scales, diag = pa.allocate_capital(
        candidates, existing_margin_used=50.14, equity=equity,
        utilization_ceiling_pct=80.0, max_gross_exposure_pct=100.0,
    )
    funded = [cid for cid, s in scales.items() if s > 0.01]
    assert len(funded) >= 3, (
        f"expected a diversified spread across several of these near-identical-conviction "
        f"candidates, got only {funded} funded -- objective may have regressed to a linear "
        f"(winner-take-all) shape")
    # Still rewards the higher-conviction name -- just not to the exclusion of everyone else.
    assert scales["ETH"] >= max(scales[t] for t in ("DOT", "ETHFI", "XPL", "BNB", "ADA"))


def test_no_valid_candidates_returns_empty_not_error():
    scales, diag = pa.allocate_capital([], existing_margin_used=0.0, equity=1000.0,
                                       utilization_ceiling_pct=80.0, max_gross_exposure_pct=100.0)
    assert scales == {}
    assert diag["status"] == "no_valid_candidates"


def test_fallback_used_when_solver_missing(monkeypatch):
    monkeypatch.setattr(pa, "CVXPY_AVAILABLE", False)
    candidates = [_cand("A", 0.9, 400.0, 40.0), _cand("B", 0.5, 400.0, 40.0)]
    scales, diag = pa.allocate_capital(candidates, existing_margin_used=0.0, equity=1000.0,
                                       utilization_ceiling_pct=80.0, max_gross_exposure_pct=100.0)
    assert diag["solver"] == "fallback"
    # fallback must still respect the margin budget (800), not hand out scale=1.0 blindly
    total_margin = sum(scales[c["id"]] * c["margin"] for c in candidates)
    assert total_margin <= 800.0 + 1e-6
