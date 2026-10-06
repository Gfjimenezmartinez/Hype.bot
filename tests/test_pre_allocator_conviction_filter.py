"""
Tests for _apply_pre_allocator_conviction_filter() (2026-09-15, explicit
user request after a real day where the bot "barely made any entries" --
review of that day's actual log found 378 of 497 skips were "size rounds
to 0," traced to _run_portfolio_allocator()'s own concave (sqrt) objective
spreading a ~$199 account's risk budget across 15-25 simultaneous
meanrevert candidates every cycle (most conviction 0.09-0.30), most of
which then got zeroed by its own floor-enforcement re-solve anyway. This
filters out genuinely weak candidates BEFORE they dilute that solve.

Deliberately NOT a revival of the old MAX_CONCURRENT_NEW_ENTRIES hard
top-N truncation removed 2026-09-13 -- this is a signal-quality floor,
applied before the allocator runs at all, not a replacement for how the
allocator decides among candidates that do clear it.

No live network -- this is a pure function.
"""
import importlib

import pytest

live_executor = importlib.import_module("30_live_executor")


def _plan(ticker, conviction):
    return {"ticker": ticker, "conviction": conviction, "direction": "SHORT",
            "entry": 1.0, "sl1": 1.05, "tp1": 0.9}


def test_empty_list_returns_empty():
    assert live_executor._apply_pre_allocator_conviction_filter([]) == []


def test_all_above_floor_all_kept_when_under_the_cap():
    trades = [_plan("A", 0.75), _plan("B", 0.60), _plan("C", 0.45)]
    kept = live_executor._apply_pre_allocator_conviction_filter(trades)
    assert {p["ticker"] for p in kept} == {"A", "B", "C"}


def test_below_floor_candidates_are_dropped():
    trades = [_plan("STRONG", 0.75), _plan("WEAK", 0.05)]
    kept = live_executor._apply_pre_allocator_conviction_filter(trades)
    assert [p["ticker"] for p in kept] == ["STRONG"]


def test_floor_boundary_is_inclusive():
    floor = live_executor.MEANREVERT_PRE_ALLOCATOR_MIN_CONVICTION
    trades = [_plan("AT_FLOOR", floor)]
    kept = live_executor._apply_pre_allocator_conviction_filter(trades)
    assert [p["ticker"] for p in kept] == ["AT_FLOOR"]


def test_just_below_floor_is_dropped():
    floor = live_executor.MEANREVERT_PRE_ALLOCATOR_MIN_CONVICTION
    trades = [_plan("JUST_BELOW", floor - 0.001)]
    kept = live_executor._apply_pre_allocator_conviction_filter(trades)
    assert kept == []


def test_result_is_sorted_by_conviction_descending():
    trades = [_plan("MID", 0.50), _plan("HIGH", 0.80), _plan("LOW_BUT_ABOVE_FLOOR", 0.40)]
    kept = live_executor._apply_pre_allocator_conviction_filter(trades)
    assert [p["ticker"] for p in kept] == ["HIGH", "MID", "LOW_BUT_ABOVE_FLOOR"]


def test_max_candidates_cap_keeps_only_the_strongest():
    cap = live_executor.MEANREVERT_PRE_ALLOCATOR_MAX_CANDIDATES
    # cap+3 candidates, all comfortably above the conviction floor,
    # convictions spread so the top `cap` are unambiguous.
    trades = [_plan(f"T{i}", 0.99 - i * 0.01) for i in range(cap + 3)]
    kept = live_executor._apply_pre_allocator_conviction_filter(trades)
    assert len(kept) == cap
    assert [p["ticker"] for p in kept] == [f"T{i}" for i in range(cap)]


def test_does_not_mutate_the_input_list():
    trades = [_plan("A", 0.75), _plan("B", 0.10)]
    original_len = len(trades)
    live_executor._apply_pre_allocator_conviction_filter(trades)
    assert len(trades) == original_len   # input list itself untouched


def test_real_world_day_shape_keeps_the_two_that_actually_placed():
    # Mirrors the real 2026-09-15 conviction distribution that motivated
    # this fix. At the CURRENT floor (0.15, lowered 2026-10-01 -- see that
    # constant's own comment): MORPHO down through TAO/WIF (0.15) all
    # clear it, WLFI (0.14) is the first one dropped, AERO/AVAX (0.09)
    # are still the weakest of the day. XPL (the trade that actually
    # filled and profited that day) must survive the filter regardless
    # of exactly where the floor sits.
    convictions = {
        "MORPHO": 0.75, "REZ": 0.73, "HEMI": 0.70, "FARTCOIN": 0.60,
        "DOGE": 0.46, "XPL": 0.46, "KPEPE": 0.46, "ZEC": 0.45, "BTC": 0.45,
        "TRX": 0.46, "CASHCAT": 0.43, "KBONK": 0.42, "TRUMP": 0.39,
        "VVV": 0.32, "HBAR": 0.30, "ICP": 0.25, "SPX": 0.20, "MINA": 0.18,
        "DASH": 0.16, "CRV": 0.15, "TAO": 0.15, "WIF": 0.15, "WLFI": 0.14,
        "BNB": 0.13, "SOL": 0.13, "AAVE": 0.13, "ETHFI": 0.13, "XRP": 0.12,
        "LTC": 0.11, "AERO": 0.09, "AVAX": 0.09,
    }
    trades = [_plan(t, c) for t, c in convictions.items()]
    kept = live_executor._apply_pre_allocator_conviction_filter(trades)
    kept_tickers = {p["ticker"] for p in kept}
    assert "XPL" in kept_tickers
    assert "WLFI" not in kept_tickers   # first one below the current (0.15) floor
    assert "AERO" not in kept_tickers   # weakest of the day
    # Every kept candidate really does clear the floor.
    assert all(p["conviction"] >= live_executor.MEANREVERT_PRE_ALLOCATOR_MIN_CONVICTION for p in kept)
    # Cap still respected even though 22 candidates now clear the floor.
    assert len(kept) <= live_executor.MEANREVERT_PRE_ALLOCATOR_MAX_CANDIDATES
