"""
Unit tests for 59_beta_hedge.py's beta calculation and portfolio hedge
aggregation. Two things any correct implementation must get right:
  1. compute_beta() recovers the true beta on a synthetic series built
     with a known beta (self-beta ~1.0, a 2x-levered synthetic ~2.0).
  2. compute_portfolio_beta_hedge()'s hedge notional actually nets the
     aggregate dollar-beta exposure to ~zero -- the whole point of the
     calculation.
"""
import importlib

import numpy as np
import pandas as pd
import pytest

beta_hedge = importlib.import_module("59_beta_hedge")


def _synthetic_returns(n=200, seed=0):
    rng = np.random.default_rng(seed)
    btc = pd.Series(rng.normal(0, 0.02, n))
    return btc


def test_compute_beta_is_one_for_identical_series():
    btc = _synthetic_returns()
    beta = beta_hedge.compute_beta(btc, btc)
    assert beta == pytest.approx(1.0)


def test_compute_beta_recovers_known_multiple():
    rng = np.random.default_rng(1)
    btc = pd.Series(rng.normal(0, 0.02, 200))
    # ticker = 2x BTC's move plus a little idiosyncratic noise -- true beta is 2.0
    ticker = 2.0 * btc + pd.Series(rng.normal(0, 0.001, 200))
    beta = beta_hedge.compute_beta(ticker, btc)
    assert beta == pytest.approx(2.0, abs=0.15)


def test_compute_beta_none_on_insufficient_history():
    btc = _synthetic_returns(n=10)
    ticker = _synthetic_returns(n=10, seed=2)
    assert beta_hedge.compute_beta(ticker, btc) is None


def test_portfolio_hedge_nets_aggregate_to_zero():
    # Two long positions, both positive beta -- book is net long-beta, so
    # the hedge should be a SHORT of exactly the aggregate dollar-beta.
    positions = {
        "ETH": {"position_value": 1000.0, "side": "LONG"},
        "SOL": {"position_value": 500.0, "side": "LONG"},
    }
    betas = {"ETH": 1.2, "SOL": 1.5}
    result = beta_hedge.compute_portfolio_beta_hedge(positions, betas)
    expected_total = 1000.0 * 1.2 + 500.0 * 1.5
    assert result["aggregate_dollar_beta"] == pytest.approx(expected_total)
    assert result["hedge_side"] == "SHORT"
    assert result["hedge_notional"] == pytest.approx(expected_total)


def test_portfolio_hedge_short_position_flips_beta_contribution():
    # A SHORT position in a positive-beta asset contributes NEGATIVE
    # dollar-beta (it profits when BTC falls, same direction as a long
    # negative-beta asset would) -- confirms the sign isn't just copied
    # from position_value.
    positions = {"ETH": {"position_value": 1000.0, "side": "SHORT"}}
    betas = {"ETH": 1.2}
    result = beta_hedge.compute_portfolio_beta_hedge(positions, betas)
    assert result["aggregate_dollar_beta"] == pytest.approx(-1200.0)
    assert result["hedge_side"] == "LONG"
    assert result["hedge_notional"] == pytest.approx(1200.0)


def test_portfolio_hedge_flat_when_already_beta_neutral():
    positions = {
        "ETH": {"position_value": 1000.0, "side": "LONG"},
        "SOL": {"position_value": 1000.0, "side": "SHORT"},
    }
    betas = {"ETH": 1.0, "SOL": 1.0}
    result = beta_hedge.compute_portfolio_beta_hedge(positions, betas)
    assert result["hedge_side"] == "FLAT"
    assert result["hedge_notional"] == pytest.approx(0.0, abs=1e-6)


def test_portfolio_hedge_skips_coins_with_no_beta_estimate():
    positions = {
        "ETH": {"position_value": 1000.0, "side": "LONG"},
        "NEWLISTING": {"position_value": 200.0, "side": "LONG"},
    }
    betas = {"ETH": 1.0, "NEWLISTING": None}
    result = beta_hedge.compute_portfolio_beta_hedge(positions, betas)
    assert result["skipped"] == ["NEWLISTING"]
    assert result["aggregate_dollar_beta"] == pytest.approx(1000.0)
    assert "NEWLISTING" not in result["contributions"]
