"""
Regression tests for 30_live_executor.py's _exclude_already_positioned_
from_allocator() -- 2026-09-30, real capital-efficiency gap found live:
_run_portfolio_allocator() had no visibility into which candidates were
already-open positions or already-resting entry brackets, so a real
cycle budgeted real notional for 3 such candidates (SUI/JTO/XLM, $220.18
of $715.13 -- 31%) that were always going to be skipped moments later at
_process_*_ticker()'s own "position already open"/"already has a resting
entry bracket" check, leaving less for the 7 genuinely actionable
candidates to split.
"""
import importlib

import pytest

live_executor = importlib.import_module("30_live_executor")
exclude_already_positioned = live_executor._exclude_already_positioned_from_allocator


def _plan(ticker, conviction=0.5, shares=10.0):
    return {"ticker": ticker, "conviction": conviction, "shares": shares,
            "direction": "SHORT", "entry": 1.0, "leverage": 3.0}


class _FakeBroker:
    """resolve_native_coin: ticker -> coin, uppercased same as ccxt/
    Hyperliquid casing generally matches -- KBONK is the one real
    exception this suite already knows about (kBONK), included here to
    exercise that same casing-fix path resolve_coin() itself relies on."""
    CASING = {"KBONK": "kBONK"}

    def resolve_native_coin(self, ticker):
        if ticker == "NOPE":
            raise KeyError(ticker)
        return self.CASING.get(ticker, ticker)


class _FakeDataLoader:
    SYMBOLS = {"BTC": "BTC/USDC:USDC", "SUI": "SUI/USDC:USDC", "JTO": "JTO/USDC:USDC"}
    COMMON_SYMBOLS = {}


@pytest.fixture
def broker():
    return _FakeBroker()


@pytest.fixture
def dl():
    return _FakeDataLoader()


def test_candidate_with_open_position_is_excluded(dl, broker):
    plans = [_plan("BTC"), _plan("ETH")]
    kept = exclude_already_positioned(plans, dl, broker, open_positions={"ETH": {}}, resting_coins=set(),
                                      is_meanrevert=False)
    assert [p["ticker"] for p in kept] == ["BTC"]


def test_candidate_with_resting_bracket_is_excluded(dl, broker):
    plans = [_plan("BTC"), _plan("ETH")]
    kept = exclude_already_positioned(plans, dl, broker, open_positions={}, resting_coins={"ETH"},
                                      is_meanrevert=False)
    assert [p["ticker"] for p in kept] == ["BTC"]


def test_neither_open_nor_resting_is_kept(dl, broker):
    plans = [_plan("BTC")]
    kept = exclude_already_positioned(plans, dl, broker, open_positions={}, resting_coins=set(),
                                      is_meanrevert=False)
    assert [p["ticker"] for p in kept] == ["BTC"]


def test_the_real_incident_shape_three_of_ten_excluded(dl, broker):
    tickers = ["SUI", "JTO", "ZEC", "XLM", "JUP", "XMR", "PENDLE", "HBAR", "GRASS", "ICP"]
    plans = [_plan(t) for t in tickers]
    kept = exclude_already_positioned(plans, dl, broker,
                                      open_positions={"SUI": {}, "JTO": {}}, resting_coins={"XLM"},
                                      is_meanrevert=False)
    assert {p["ticker"] for p in kept} == {"ZEC", "JUP", "XMR", "PENDLE", "HBAR", "GRASS", "ICP"}


def test_returns_a_new_list_input_is_never_mutated(dl, broker):
    plans = [_plan("BTC"), _plan("ETH")]
    kept = exclude_already_positioned(plans, dl, broker, open_positions={"ETH": {}}, resting_coins=set(),
                                      is_meanrevert=False)
    assert kept is not plans
    assert len(plans) == 2   # the original list still has both -- entry-loop logging depends on this


def test_excluded_candidates_own_dict_objects_are_unchanged():
    # The SAME plan object should still be usable/loggable downstream --
    # this function must never mutate a plan it excludes, only omit it
    # from the returned list.
    broker, dl = _FakeBroker(), _FakeDataLoader()
    original = _plan("ETH", conviction=0.77, shares=42.0)
    plans = [original]
    exclude_already_positioned(plans, dl, broker, open_positions={"ETH": {}}, resting_coins=set(),
                               is_meanrevert=False)
    assert original == _plan("ETH", conviction=0.77, shares=42.0)


def test_resolution_failure_falls_back_to_including_the_candidate(dl, broker):
    # broker.resolve_native_coin("NOPE") raises KeyError -- must never
    # exclude on uncertainty, only on POSITIVE confirmation of a dupe.
    plans = [_plan("NOPE")]
    kept = exclude_already_positioned(plans, dl, broker, open_positions={"NOPE": {}}, resting_coins=set(),
                                      is_meanrevert=False)
    assert [p["ticker"] for p in kept] == ["NOPE"]   # included -- same as today's pre-fix behavior


def test_meanrevert_path_uses_resolve_coin_not_resolve_native_coin_directly(dl, broker):
    # meanrevert's ticker needs the dl.SYMBOLS lookup step first (resolve_
    # coin), not a bare broker.resolve_native_coin(ticker) call -- SUI
    # resolves to coin "SUI" either way here, but this confirms the
    # is_meanrevert=True branch is actually taken (a ticker with NO
    # dl.SYMBOLS/COMMON_SYMBOLS entry resolves to None via resolve_coin,
    # unlike the momentum/news path which would still resolve it directly
    # via the broker).
    plans = [_plan("UNLISTED")]   # not in _FakeDataLoader.SYMBOLS/COMMON_SYMBOLS
    kept_meanrevert = exclude_already_positioned(plans, dl, broker, open_positions={"UNLISTED": {}},
                                                 resting_coins=set(), is_meanrevert=True)
    kept_momentum = exclude_already_positioned(plans, dl, broker, open_positions={"UNLISTED": {}},
                                               resting_coins=set(), is_meanrevert=False)
    assert [p["ticker"] for p in kept_meanrevert] == ["UNLISTED"]   # resolve_coin -> None -> can't confirm -> kept
    assert kept_momentum == []                                      # broker resolves it directly -> excluded


def test_kbonk_casing_is_resolved_before_the_open_positions_lookup(dl, broker):
    # Real casing exception this suite already knows about: ccxt's
    # "KBONK" vs Hyperliquid's own "kBONK" -- open_positions/resting_coins
    # are keyed on the native (post-resolution) name.
    plans = [_plan("KBONK")]
    kept = exclude_already_positioned(plans, dl, broker, open_positions={"kBONK": {}}, resting_coins=set(),
                                      is_meanrevert=False)
    assert kept == []
