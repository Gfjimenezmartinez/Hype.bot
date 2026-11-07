"""
Regression tests for 30_live_executor.py's _cap_same_direction_
concentration() -- backstop added 2026-09-30 after tracing the single
biggest loss in the bot's history: 2026-09-24 09:47:10-09:47:59, 4
simultaneous meanrevert SHORTs (XPL/KAITO/JTO/FARTCOIN) all lost when a
broad market pump ran over all of them together (-$40.95 of the bot's
entire -$61.93 all-time net realized pnl from one 50-second window).
portfolio_allocator.py's pairwise copula tail-dependence guard didn't
catch this -- it measures PAIRWISE HISTORICAL correlation between
specific tickers, and these heterogeneous small-caps don't share
meaningful historical tail dependence even though they moved together on
this one live, regime-driven event. This function is the cheap,
correlation-agnostic backstop: cap how many same-direction candidates one
strategy can send in one cycle, keep the highest-conviction ones.
"""
import importlib

live_executor = importlib.import_module("30_live_executor")


def _plan(ticker, direction="SHORT", conviction=0.5):
    return {"ticker": ticker, "conviction": conviction, "shares": 10.0,
            "direction": direction, "entry": 1.0, "leverage": 3.0}


def test_at_threshold_nothing_dropped():
    trades = [_plan("XPL"), _plan("KAITO")]
    dropped = live_executor._cap_same_direction_concentration(trades, [], [], max_per_direction=2)
    assert dropped == set()
    assert {p["ticker"] for p in trades} == {"XPL", "KAITO"}


def test_real_incident_shape_keeps_top_conviction_drops_rest():
    # The actual 2026-09-24 cluster: 4 simultaneous meanrevert SHORTs.
    trades = [_plan("XPL", conviction=0.70), _plan("KAITO", conviction=0.55),
              _plan("JTO", conviction=0.60), _plan("FARTCOIN", conviction=0.45)]
    dropped = live_executor._cap_same_direction_concentration(trades, [], [], max_per_direction=2)
    assert dropped == {"KAITO", "FARTCOIN"}   # two lowest-conviction cut
    assert {p["ticker"] for p in trades} == {"XPL", "JTO"}   # two highest-conviction kept


def test_opposite_directions_within_same_strategy_dont_count_against_each_other():
    trades = [_plan("A", "SHORT"), _plan("B", "SHORT"), _plan("C", "LONG"), _plan("D", "LONG")]
    dropped = live_executor._cap_same_direction_concentration(trades, [], [], max_per_direction=2)
    assert dropped == set()
    assert {p["ticker"] for p in trades} == {"A", "B", "C", "D"}


def test_each_strategy_capped_independently():
    trades = [_plan("A", conviction=0.9), _plan("B", conviction=0.8), _plan("C", conviction=0.1)]
    momentum = [_plan("X", conviction=0.9), _plan("Y", conviction=0.2)]
    news = []
    dropped = live_executor._cap_same_direction_concentration(trades, momentum, news, max_per_direction=2)
    assert dropped == {"C"}
    assert {p["ticker"] for p in trades} == {"A", "B"}
    assert {p["ticker"] for p in momentum} == {"X", "Y"}   # momentum never exceeded the cap


def test_momentum_and_news_also_capped():
    momentum = [_plan("X", conviction=0.9), _plan("Y", conviction=0.8), _plan("Z", conviction=0.1)]
    news = [_plan("P", conviction=0.9), _plan("Q", conviction=0.8), _plan("R", conviction=0.1)]
    dropped = live_executor._cap_same_direction_concentration([], momentum, news, max_per_direction=2)
    assert dropped == {"Z", "R"}
    assert {p["ticker"] for p in momentum} == {"X", "Y"}
    assert {p["ticker"] for p in news} == {"P", "Q"}


def test_mutates_the_actual_list_objects_not_copies():
    trades = [_plan("A", conviction=0.9), _plan("B", conviction=0.8), _plan("C", conviction=0.1)]
    trades_id = id(trades)
    live_executor._cap_same_direction_concentration(trades, [], [], max_per_direction=2)
    assert id(trades) == trades_id
    assert {p["ticker"] for p in trades} == {"A", "B"}


def test_default_threshold_matches_module_constant():
    # Exercises the real call site's default (no max_per_direction override).
    trades = [_plan("A", conviction=0.9), _plan("B", conviction=0.8), _plan("C", conviction=0.1)]
    dropped = live_executor._cap_same_direction_concentration(trades, [], [])
    assert dropped == {"C"}
    assert live_executor.MAX_SAME_DIRECTION_NEW_ENTRIES_PER_CYCLE == 2


def test_tie_in_conviction_still_caps_correctly():
    trades = [_plan("A", conviction=0.5), _plan("B", conviction=0.5), _plan("C", conviction=0.5)]
    dropped = live_executor._cap_same_direction_concentration(trades, [], [], max_per_direction=2)
    assert len(dropped) == 1
    assert len(trades) == 2


def test_missing_conviction_key_fails_open_not_crash():
    trades = [{"ticker": "A", "direction": "SHORT", "entry": 1.0, "leverage": 3.0, "shares": 1.0},
              {"ticker": "B", "direction": "SHORT", "conviction": 0.5, "entry": 1.0, "leverage": 3.0, "shares": 1.0},
              {"ticker": "C", "direction": "SHORT", "conviction": 0.9, "entry": 1.0, "leverage": 3.0, "shares": 1.0}]
    dropped = live_executor._cap_same_direction_concentration(trades, [], [], max_per_direction=2)
    assert dropped == {"A"}   # missing conviction treated as 0.0, lowest, cut first
    assert {p["ticker"] for p in trades} == {"B", "C"}


def test_empty_lists_are_a_noop():
    trades, momentum, news = [], [], []
    dropped = live_executor._cap_same_direction_concentration(trades, momentum, news)
    assert dropped == set()
    assert trades == [] and momentum == [] and news == []


def test_well_under_cap_across_multiple_strategies_untouched():
    trades = [_plan("A"), _plan("B")]
    momentum = [_plan("C")]
    news = [_plan("D")]
    dropped = live_executor._cap_same_direction_concentration(trades, momentum, news)
    assert dropped == set()
    assert len(trades) == 2 and len(momentum) == 1 and len(news) == 1


def test_already_positioned_candidates_do_not_use_up_a_slot():
    # 2026-11-06 live: PAXG 0.60, ETH 0.59 (already open), BTC 0.59 (already
    # open), LTC 0.58 -- ETH/BTC held slots they could never use, LTC got cut.
    mom = [_plan("PAXG", conviction=0.60), _plan("ETH", conviction=0.59),
           _plan("BTC", conviction=0.59), _plan("LTC", conviction=0.58)]
    held = {"ETH", "BTC"}
    dropped = live_executor._cap_same_direction_concentration(
        [], mom, [], max_per_direction=2, cannot_enter=lambda pl, is_mr: pl["ticker"] in held)
    assert dropped == set()
    assert {p["ticker"] for p in mom} == {"PAXG", "ETH", "BTC", "LTC"}   # ETH/BTC skip at entry as before


def test_cap_still_applies_among_enterable_candidates():
    mom = [_plan("A", conviction=0.9), _plan("B", conviction=0.8), _plan("C", conviction=0.7),
           _plan("HELD", conviction=0.95)]
    dropped = live_executor._cap_same_direction_concentration(
        [], mom, [], max_per_direction=2, cannot_enter=lambda pl, is_mr: pl["ticker"] == "HELD")
    assert dropped == {"C"}
