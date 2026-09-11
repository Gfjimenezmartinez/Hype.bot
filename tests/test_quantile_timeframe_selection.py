"""
Regression tests for 2026-07-31's select_best_quantile_timeframe() fix.

Real bug, confirmed on a live 64-ticker sweep: the function required a
candidate interval to clear a minimum trade count to be "eligible," but
never required its Sharpe to actually be positive -- so a candidate could
"win" purely by being the only one with enough trades, even with a
strongly negative Sharpe (NEAR's real case: 4h won with Sharpe -1.67
because 1h/1d didn't clear 5 trades). Fixed by adding a `sharpe > 0`
requirement to the eligibility filter.

An earlier fix attempt (require the winner to beat 1d's own Sharpe) was
tried and rejected: 1d bars are coarser than 1h/4h over the same window,
so 1d itself almost never clears min_trades either, which would have
reverted every override (including genuinely good ones) back to 1d.
"""
import importlib

backtesting = importlib.import_module("16_backtesting")


def _stub_results(monkeypatch, per_interval):
    """per_interval: {interval: (sharpe, n_trades)}. Monkeypatches
    evaluate_quantile_timeframe so select_best_quantile_timeframe never
    needs real market data or a real backtest."""
    def _fake_evaluate(symbol, interval):
        sharpe, n_trades = per_interval[interval]
        return {"available": True, "sharpe": sharpe, "n_trades": n_trades}
    monkeypatch.setattr(backtesting, "evaluate_quantile_timeframe", _fake_evaluate)


def test_rejects_a_negative_sharpe_winner_with_no_competition(monkeypatch):
    # Exactly NEAR's real case: only 4h clears the trade minimum, and its
    # Sharpe is negative -- must NOT be crowned the winner.
    _stub_results(monkeypatch, {
        "1h": (2.21, 4),    # good Sharpe, but too few trades
        "4h": (-1.67, 6),   # only one that clears min_trades=5, but a real loser
        "1d": (-0.25, 4),   # too few trades
    })
    best, results = backtesting.select_best_quantile_timeframe("NEAR/USDC:USDC")
    assert best is None, "a negative-Sharpe candidate must never win just for having enough trades"


def test_picks_the_highest_positive_sharpe_among_eligible_candidates(monkeypatch):
    _stub_results(monkeypatch, {
        "1h": (0.5, 10),
        "4h": (1.8, 8),     # best positive Sharpe, clears min_trades
        "1d": (0.2, 6),
    })
    best, results = backtesting.select_best_quantile_timeframe("ETH/USDC:USDC")
    assert best == "4h"


def test_none_when_no_candidate_clears_min_trades_at_all(monkeypatch):
    # AAVE's real case -- already-correct behavior, must stay unchanged.
    _stub_results(monkeypatch, {
        "1h": (1.4, 3),
        "4h": (-0.6, 4),
        "1d": (0.6, 3),
    })
    best, results = backtesting.select_best_quantile_timeframe("AAVE/USDC:USDC")
    assert best is None


def test_ignores_negative_candidates_even_when_a_positive_one_exists(monkeypatch):
    _stub_results(monkeypatch, {
        "1h": (-3.0, 20),   # plenty of trades, but a clear loser
        "4h": (0.4, 6),     # smaller Sharpe, but genuinely positive
        "1d": (-1.0, 8),
    })
    best, results = backtesting.select_best_quantile_timeframe("BTC/USDC:USDC")
    assert best == "4h"


def test_none_when_every_eligible_candidate_is_negative(monkeypatch):
    _stub_results(monkeypatch, {
        "1h": (-0.1, 10),
        "4h": (-2.0, 12),
        "1d": (-0.5, 9),
    })
    best, results = backtesting.select_best_quantile_timeframe("XYZ/USDC:USDC")
    assert best is None
