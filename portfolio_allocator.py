"""
================================================================
Portfolio Allocator — joint capital allocation across this cycle's
candidate trades (one LP solve, replacing 3 sequential heuristics)
================================================================
2026-09-13, built after tracing a real gap: this suite currently sizes
every candidate trade independently (calc_position_size(), no cross-
ticker awareness) and then tries to make the book-wide numbers behave
via THREE separate, sequential patches:

  1. apply_portfolio_risk_adjustments()'s gross-exposure cap
     (17_trade_planner.py) -- a single linear rescale by
     position_pct*conviction, clipped per-position at MAX_POSITION_PCT.
     Real bug: a clipped trade's "leftover" budget is never handed back
     to the others, so the book can end up UNDER the cap right after
     this fires, wasting real capacity.
  2. The same function's copula concentration check -- cuts EVERY
     position by the same factor the instant risk_mult > 1.3, even
     though get_concentration_adjustment() (18_copula_risk.py) already
     computes PER-PAIR tail dependence and throws it away after
     printing. An uncorrelated position gets punished for a correlated
     pair's risk.
  3. _fit_plan_to_utilization_ceiling() (30_live_executor.py) -- a
     GREEDY, order-dependent per-ticker loop: whichever candidate is
     processed first gets full size, later ones get shrunk or dropped
     regardless of conviction. Plus a hard MAX_CONCURRENT_NEW_ENTRIES
     truncation that drops signals entirely rather than trading off
     continuously, and runs on meanrevert/momentum as separate lists
     feeding the same greedy loop.

This module replaces all three with ONE convex program, solved jointly
across every candidate (both strategies together) once per cycle:

    maximize   sum(conviction_i * sqrt(notional_i * s_i))   -- CONCAVE, not
               linear -- s_i in [0,1] is how much of candidate i's
               ALREADY-COMPUTED size to actually take
    subject to:
      sum(margin_i * s_i) + existing_margin_used <= utilization_ceiling * equity
      sum(notional_i * s_i)                      <= max_gross_exposure_pct * equity
      for each correlated pair (tail_dep > PAIR_TAIL_DEP_THRESHOLD):
          tail_dep_ab * (notional_a*s_a + notional_b*s_b) <= pair_budget_frac * equity
      0 <= s_i <= 1

    WHY sqrt(), NOT A PLAIN LINEAR OBJECTIVE (real finding, 2026-09-13,
    from running this against TODAY's actual live momentum candidates
    before ever wiring it in -- see the shadow-mode validation this was
    caught in): a first draft used the plain linear objective
    sum(conviction_i * notional_i * s_i). Tested against 6 real same-cycle
    SHORT candidates (DOT/ETHFI/XPL/BNB/ADA at conviction 0.45, ETH at
    0.53, all near-identical notional/margin), the LINEAR version put
    100% of the whole margin budget into ETH alone (the single highest-
    conviction name) and ZEROED every other candidate -- a real signal,
    not a bug: a linear objective with linear constraints has NO
    diminishing-returns term, so the optimum is always a corner solution
    (all-in on whichever candidate has the best objective-per-unit-
    constraint ratio) whenever candidates are roughly substitutable. That
    is objectively "optimal" for the stated (linear) objective, but a
    materially WORSE real-world outcome than the OLD heuristic's much
    more diversified split across all 6 -- a 0.53-vs-0.45 conviction gap
    is a thin, noisy basis to justify concentrating the entire book into
    one name and abandoning five other live signals entirely. sqrt() is
    CONCAVE (diminishing marginal value per additional dollar committed
    to any single candidate), so the optimum naturally diversifies across
    multiple positive-conviction candidates instead of collapsing to one
    -- still weights toward higher conviction (a candidate with 2x the
    conviction still gets meaningfully more, roughly proportional to
    conviction^2 at the margin), just without the all-or-nothing cliff.
    Still a genuine convex program (concave maximization), still solved
    by cvxpy -- just not literally an LP anymore, so OSQP-only backends
    don't apply; cvxpy picks an appropriate conic solver (ECOS/Clarabel)
    automatically. See test_portfolio_allocator.py's
    test_concave_objective_diversifies_similar_convictions for the
    regression test this finding produced.

Then any candidate whose solved size falls below the notional floor is
zeroed and the LP is re-solved once more (freeing its margin/exposure
budget for the rest) -- same "not worth a token-sized order" floor the
old code already enforced, just applied via a clean re-solve instead of
a one-off check buried in the greedy loop.

PURE FUNCTION, same design discipline as risk_guards.py -- no broker,
no file I/O, no project-specific imports. Data in (plain dicts/floats),
decision out. Proved out standalone first (tests/test_portfolio_
allocator.py), THEN in shadow/observe-only mode inside 30_live_executor.py
against real cycles (which is what caught the 3 real bugs documented in
_run_portfolio_allocator()'s own docstring there) before being wired in
for real, 2026-09-13 -- NOT used by 17_trade_planner.py's own manual-sheet
path (apply_portfolio_risk_adjustments() there is untouched, still used by
dashboard/_shared.py and that script's own main()), only by
30_live_executor.py's live/dry-run execution path.

WHAT THIS DOES NOT CHANGE: per-ticker base sizing (calc_position_size,
conviction-based risk-scaling) still decides each candidate's notional/
margin/leverage at scale=1.0 -- this only ever decides how much of that
already-computed size to keep, never grows a trade beyond its own
scale=1.0 baseline.

HONEST LIMIT on validation: live_orders_log.csv's SKIPPED rows record
`size=0` (the size AFTER being skipped, not what would have been
attempted), so a true retroactive P&L replay of "what would the OLD
heuristic's dropped candidates have earned" isn't reconstructable from
this log as it stands -- conviction/ticker/strategy/timestamp ARE
preserved for skipped rows, notional/margin at skip-time are not. This
module is validated structurally instead (tests/test_portfolio_
allocator.py: proves each of the 3 named bugs above is actually fixed,
via synthetic adversarial cases plus real conviction/equity snapshots
pulled from the log) -- not via a claimed retroactive P&L improvement
the data can't support either way.
================================================================
"""

import numpy as np

try:
    import cvxpy as cp
    CVXPY_AVAILABLE = True
except ImportError:
    CVXPY_AVAILABLE = False

PAIR_TAIL_DEP_THRESHOLD = 0.15   # matches 18_copula_risk.py's own "Correlated pairs (tail dep > 15%)"
                                   # print threshold -- reuse the same cutoff this suite already
                                   # treats as "worth flagging" rather than inventing a new one
PAIR_BUDGET_FRAC = 0.35           # max allowed tail_dep-weighted joint notional (as a fraction of
                                   # equity) for a single correlated pair -- first-cut default, same
                                   # "picked by feel, not swept" honesty as the risk_mult>1.3 threshold
                                   # it replaces. Tune once real cycles show it binding too often/rarely.
MAX_FLOOR_RESOLVE_PASSES = 3      # candidates zeroed for falling below the notional floor free their
                                   # margin/exposure for the rest -- occasionally that lets ANOTHER
                                   # candidate's solved size dip below the floor too; a few passes
                                   # converges this rather than leaving a single dangling under-floor
                                   # candidate from only ever checking once


def _proportional_fallback(candidates, existing_margin_used, equity,
                           utilization_ceiling_pct, max_gross_exposure_pct):
    """
    Conservative fallback if cvxpy is unavailable or the solve fails --
    NEVER "let everyone through at scale=1.0" (that would silently
    defeat the entire point of this module the one time it can't run).
    Gives each candidate a conviction-weighted FAIR SHARE of both budgets
    (margin and exposure), same weighting scheme as
    apply_portfolio_risk_adjustments()'s OLD stage-1 heuristic this
    module replaces (weight = conviction * notional) -- strictly safer
    than a hard failure, and no worse than what the bot already ran with
    before this module existed.

    BUG FIXED 2026-09-13 (found in review, before this fallback path was
    ever exercised live): an earlier draft computed `weights`/
    `total_weight` and then discarded them -- both branches below
    returned the exact same UNIFORM `scale` for every candidate
    regardless of conviction, silently contradicting this function's own
    docstring/name. Fixed to actually give each candidate its own
    weighted share of the remaining margin/exposure budget, capped
    individually at scale<=1 and at whichever of the two budgets binds
    first for that candidate.
    """
    n = len(candidates)
    if n == 0:
        return {}, {"solver": "fallback", "status": "no_candidates"}

    margin_budget = max(0.0, (utilization_ceiling_pct / 100.0) * equity - existing_margin_used)
    exposure_budget = (max_gross_exposure_pct / 100.0) * equity

    weights = np.array([max(c["conviction"], 0.0) * c["notional"] for c in candidates])
    total_weight = float(weights.sum())
    if total_weight <= 0:
        # no usable conviction/notional signal to weight by -- split both budgets evenly
        # rather than arbitrarily favoring list order
        weights = np.ones(n)
        total_weight = float(n)

    result = {}
    for c, w in zip(candidates, weights):
        share = w / total_weight
        target_margin = margin_budget * share
        target_exposure = exposure_budget * share
        margin_cap = target_margin / c["margin"] if c["margin"] > 0 else 1.0
        exposure_cap = target_exposure / c["notional"] if c["notional"] > 0 else 1.0
        result[c["id"]] = float(max(0.0, min(1.0, margin_cap, exposure_cap)))

    return result, {"solver": "fallback", "status": "ok", "margin_budget": margin_budget,
                    "exposure_budget": exposure_budget}


def allocate_capital(candidates, existing_margin_used: float, equity: float,
                     utilization_ceiling_pct: float, max_gross_exposure_pct: float,
                     pair_tail_dep: dict = None, min_trade_notional_floor: float = 25.0,
                     pair_budget_frac: float = PAIR_BUDGET_FRAC,
                     pair_tail_dep_threshold: float = PAIR_TAIL_DEP_THRESHOLD) -> tuple:
    """
    candidates: list of {"id": hashable, "conviction": float (0..1ish),
    "notional": float ($ at scale=1.0), "margin": float ($ at scale=1.0,
    i.e. notional/leverage)}. Every field required; a candidate missing
    one is dropped before solving (never crashes the whole cycle on one
    malformed plan).

    pair_tail_dep: optional {(id_a, id_b): tail_dep_float} -- same
    pair_risks dict 18_copula_risk.get_concentration_adjustment()
    already computes and currently discards. Order within each tuple
    key doesn't matter (checked both ways).

    Returns (scales: {id: float in [0,1]}, diagnostics: dict) --
    diagnostics always includes "solver" ("cvxpy" or "fallback") and
    "status", so a caller can log/alert on a fallback firing without
    this module raising and taking the cycle down with it.
    """
    valid = [c for c in candidates
             if all(k in c for k in ("id", "conviction", "notional", "margin"))
             and c["notional"] > 0 and c["margin"] > 0]
    if not valid:
        return {}, {"solver": "n/a", "status": "no_valid_candidates"}

    if not CVXPY_AVAILABLE:
        return _proportional_fallback(valid, existing_margin_used, equity,
                                      utilization_ceiling_pct, max_gross_exposure_pct)

    try:
        scales, diag = _solve_with_floor(valid, existing_margin_used, equity,
                                         utilization_ceiling_pct, max_gross_exposure_pct,
                                         pair_tail_dep or {}, min_trade_notional_floor,
                                         pair_budget_frac, pair_tail_dep_threshold)
        return scales, diag
    except Exception as e:
        fb, diag = _proportional_fallback(valid, existing_margin_used, equity,
                                          utilization_ceiling_pct, max_gross_exposure_pct)
        diag["status"] = f"cvxpy solve failed ({e}), used fallback"
        return fb, diag


def _pair_lookup(pair_tail_dep, id_a, id_b):
    if (id_a, id_b) in pair_tail_dep:
        return pair_tail_dep[(id_a, id_b)]
    return pair_tail_dep.get((id_b, id_a))


def _solve_lp(active, existing_margin_used, equity, utilization_ceiling_pct,
             max_gross_exposure_pct, pair_tail_dep, pair_budget_frac,
             pair_tail_dep_threshold):
    """One LP solve over `active` candidates only (zeroed-out ones from
    a prior floor pass are excluded entirely, not just pinned to 0 --
    keeps the problem small and avoids a degenerate 0<=s<=0 bound)."""
    n = len(active)
    s = cp.Variable(n)
    conviction = np.array([c["conviction"] for c in active])
    notional = np.array([c["notional"] for c in active])
    margin = np.array([c["margin"] for c in active])

    margin_budget = max(0.0, (utilization_ceiling_pct / 100.0) * equity - existing_margin_used)
    exposure_budget = (max_gross_exposure_pct / 100.0) * equity

    constraints = [s >= 0, s <= 1,
                  margin @ s <= margin_budget,
                  notional @ s <= exposure_budget]

    for i in range(n):
        for j in range(i + 1, n):
            td = _pair_lookup(pair_tail_dep, active[i]["id"], active[j]["id"])
            if td is not None and td > pair_tail_dep_threshold:
                constraints.append(
                    td * (notional[i] * s[i] + notional[j] * s[j]) <= pair_budget_frac * equity)

    # Concave (sqrt) objective, not linear -- see module docstring's "WHY
    # sqrt(), NOT A PLAIN LINEAR OBJECTIVE" section for the real finding
    # (a linear objective went all-in on one candidate against today's
    # actual live signals). cp.sqrt(cp.multiply(notional, s)) requires
    # DCP-compliant composition (sqrt of an affine, nonneg expression is
    # concave -- valid); cvxpy picks a conic solver automatically.
    objective = cp.Maximize(conviction @ cp.sqrt(cp.multiply(notional, s)))
    prob = cp.Problem(objective, constraints)
    prob.solve()
    if s.value is None:
        raise RuntimeError(f"LP infeasible/failed (status={prob.status})")
    return np.clip(s.value, 0.0, 1.0)


def _solve_with_floor(valid, existing_margin_used, equity, utilization_ceiling_pct,
                      max_gross_exposure_pct, pair_tail_dep, min_trade_notional_floor,
                      pair_budget_frac, pair_tail_dep_threshold):
    active = list(valid)
    zeroed = []
    scales = {}
    # BUG FIXED 2026-09-13 (found via a real-data stress test, before this
    # was ever wired into live sizing): this used to zero out EVERY
    # below-floor candidate from a single solve at once. That's wrong
    # whenever a tight budget puts ALL candidates below the floor
    # simultaneously (checked live: 6 near-equal candidates against a
    # $19.80 margin budget all landed below floor together and got
    # zeroed as a group, on the very first pass, even though that same
    # budget comfortably funds the single best one alone once the
    # others are out of its way) -- the whole point of re-solving after
    # a floor violation is to let ONE removal free up enough budget to
    # lift the NEXT-worst candidate above the floor, which never gets a
    # chance if everyone is removed in the same pass. Now removes only
    # the SINGLE worst offender (smallest resulting notional) per pass,
    # and the pass budget scales with candidate count (worst case needs
    # up to n-1 removals to converge for n candidates), not a fixed
    # small constant.
    max_passes = max(MAX_FLOOR_RESOLVE_PASSES, len(valid))
    for _ in range(max_passes):
        if not active:
            break
        sol = _solve_lp(active, existing_margin_used, equity, utilization_ceiling_pct,
                        max_gross_exposure_pct, pair_tail_dep, pair_budget_frac,
                        pair_tail_dep_threshold)
        for c, sc in zip(active, sol):
            scales[c["id"]] = float(sc)
        below_floor = [(c, sc) for c, sc in zip(active, sol)
                      if 0 < sc * c["notional"] < min_trade_notional_floor]
        if not below_floor:
            break
        worst = min(below_floor, key=lambda cs: cs[1] * cs[0]["notional"])[0]
        scales[worst["id"]] = 0.0
        zeroed.append(worst["id"])
        active = [c for c in active if c["id"] != worst["id"]]
    return scales, {"solver": "cvxpy", "status": "ok", "zeroed_below_floor": zeroed,
                    "n_candidates": len(valid), "n_funded": sum(1 for v in scales.values() if v > 0)}
