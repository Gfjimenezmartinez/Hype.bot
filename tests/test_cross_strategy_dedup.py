"""
Regression tests for 30_live_executor.py's _dedupe_cross_strategy_same_
ticker_candidates() -- fixes a real bug found 2026-09-14 auditing
_run_portfolio_allocator() after a log review turned up FIL shorted by
BOTH momentum and meanrevert ~6h apart on 2026-09-13 (-$43.05 and
-$44.51, a cross-cycle version of this same collision). The SAME-cycle
version is worse: _run_portfolio_allocator() keys its candidates/scales/
by_ticker dicts on plain ticker, so when the same ticker reached it via
more than one of trades/momentum_actionable/news_actionable, one
strategy's plan silently absorbed BOTH allocator write-backs (scaled
down twice) while the other kept its fully RAW, un-throttled shares and
would have gone on to actually enter -- bypassing every portfolio-level
risk/margin constraint entirely. This function is the fix: called before
any candidate reaches the allocator.
"""
import importlib

live_executor = importlib.import_module("30_live_executor")


def _plan(ticker, conviction=0.5, shares=10.0):
    return {"ticker": ticker, "conviction": conviction, "shares": shares,
            "direction": "SHORT", "entry": 1.0, "leverage": 3.0}


def test_no_collision_leaves_everything_untouched():
    trades = [_plan("BTC")]
    momentum = [_plan("ETH")]
    news = [_plan("SOL")]
    dropped = live_executor._dedupe_cross_strategy_same_ticker_candidates(trades, momentum, news)
    assert dropped == set()
    assert [p["ticker"] for p in trades] == ["BTC"]
    assert [p["ticker"] for p in momentum] == ["ETH"]
    assert [p["ticker"] for p in news] == ["SOL"]


def test_meanrevert_and_momentum_same_ticker_meanrevert_wins():
    # This is the exact real-world shape: both strategies independently
    # signal the same coin, same direction, same cycle.
    trades = [_plan("FIL", conviction=0.63)]
    momentum = [_plan("FIL", conviction=0.45)]
    news = []
    dropped = live_executor._dedupe_cross_strategy_same_ticker_candidates(trades, momentum, news)
    assert dropped == {"FIL"}
    assert [p["ticker"] for p in trades] == ["FIL"]   # meanrevert kept
    assert momentum == []                              # momentum's dropped entirely


def test_momentum_and_news_same_ticker_momentum_wins():
    trades = []
    momentum = [_plan("SOL", conviction=0.5)]
    news = [_plan("SOL", conviction=0.9)]
    dropped = live_executor._dedupe_cross_strategy_same_ticker_candidates(trades, momentum, news)
    assert dropped == {"SOL"}
    assert [p["ticker"] for p in momentum] == ["SOL"]
    assert news == []


def test_all_three_strategies_same_ticker_meanrevert_wins_over_both():
    trades = [_plan("ETH")]
    momentum = [_plan("ETH")]
    news = [_plan("ETH")]
    dropped = live_executor._dedupe_cross_strategy_same_ticker_candidates(trades, momentum, news)
    assert dropped == {"ETH"}
    assert [p["ticker"] for p in trades] == ["ETH"]
    assert momentum == []
    assert news == []


def test_mutates_the_actual_list_objects_not_copies():
    # Critical for the real call site: momentum_actionable/news_actionable
    # get concatenated into a NEW list before being handed to
    # _run_portfolio_allocator(), so in-place mutation of the ORIGINAL
    # list objects (via slice-assignment, not rebinding) is what makes the
    # fix actually reach the downstream entry loops that iterate over
    # trades/momentum_actionable/news_actionable directly.
    trades = [_plan("BTC")]
    momentum = [_plan("BTC")]
    news = []
    trades_id, momentum_id = id(trades), id(momentum)
    live_executor._dedupe_cross_strategy_same_ticker_candidates(trades, momentum, news)
    assert id(trades) == trades_id and id(momentum) == momentum_id   # same objects, mutated in place
    assert momentum == []


def test_multiple_tickers_only_the_actual_collision_is_dropped():
    trades = [_plan("BTC"), _plan("FIL", conviction=0.63)]
    momentum = [_plan("ETH"), _plan("FIL", conviction=0.45)]
    news = []
    dropped = live_executor._dedupe_cross_strategy_same_ticker_candidates(trades, momentum, news)
    assert dropped == {"FIL"}
    assert {p["ticker"] for p in trades} == {"BTC", "FIL"}
    assert {p["ticker"] for p in momentum} == {"ETH"}   # FIL dropped, ETH untouched


def test_empty_lists_are_a_noop():
    trades, momentum, news = [], [], []
    dropped = live_executor._dedupe_cross_strategy_same_ticker_candidates(trades, momentum, news)
    assert dropped == set()
    assert trades == [] and momentum == [] and news == []
