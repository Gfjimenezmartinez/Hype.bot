"""
================================================================
Script 59 — Portfolio Beta Hedge (BTC market-factor neutralization)
================================================================
User's ask (2026-07-31): "how would Jim Simons or Citadel trade" -- one
concrete, structural difference from what this suite does today. Every
position this suite opens is naked directional exposure to a single,
highly-correlated asset class: crypto. A real market-neutral desk doesn't
try to eliminate that correlation by picking better tickers -- it HEDGES
the common factor out explicitly, so what's left in the book is (closer
to) pure idiosyncratic edge instead of "20 bets that all secretly move
together because BTC moved."

This script answers one question: given the account's REAL open positions
right now, what's the portfolio's aggregate dollar-beta exposure to BTC
(the obvious single-factor market proxy for this whole universe), and what
BTC-perp trade would net that exposure to ~zero?

Beta here is a classic CAPM-style RETURN regression (cov(ticker, BTC) /
var(BTC)) -- NOT 28_pairs_trading.py's compute_spread() hedge ratio, which
fits a TLS regression on PRICE LEVELS under a cointegration assumption for
a specific pair. Different question, different statistical setup: this is
"how much does this ticker's daily return move per unit of BTC's daily
return," not "are these two price series cointegrated."

Read-only / analysis only, same disclaimer as Scripts 55/56/57/58:
deliberately NOT wired into 30_live_executor.py or any live execution path.
Prints a recommendation; placing the actual hedge trade (if any) is a
separate, explicit decision.
================================================================
"""

import argparse
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

import data_loader as dl

BETA_LOOKBACK_DAYS = 90   # matches dashboard Risk Desk's own correlation-matrix window --
                          # same "how correlated is my book right now" horizon, not a
                          # separate/arbitrary choice.
MIN_BETA_HISTORY = 30     # minimum overlapping daily bars to trust a beta estimate at all


def compute_beta(ticker_returns, btc_returns, lookback=BETA_LOOKBACK_DAYS):
    """OLS/covariance beta of ticker_returns on btc_returns over the last
    `lookback` overlapping bars. Returns None if there's too little
    overlapping history to trust the estimate (new listing, etc.) or BTC's
    own variance over the window is degenerate (shouldn't happen in
    practice, guarded anyway)."""
    a = ticker_returns.rename("ticker")
    b = btc_returns.rename("btc")
    joined = pd.concat([a, b], axis=1, join="inner").dropna().tail(lookback)
    if len(joined) < MIN_BETA_HISTORY:
        return None
    # ddof=1 on both -- np.cov defaults to ddof=1 (sample covariance) while
    # np.var defaults to ddof=0 (population variance); mismatched ddof made
    # a ticker's self-beta against its own returns come out ~1.011 instead
    # of exactly 1.0 (caught by the identical-series unit test).
    cov = np.cov(joined["ticker"], joined["btc"])[0, 1]
    var = np.var(joined["btc"], ddof=1)
    if var <= 0:
        return None
    return float(cov / var)


def compute_portfolio_beta_hedge(positions, betas):
    """positions: {coin: {"position_value": float, "side": "LONG"/"SHORT", ...}}
    (straight from hyperliquid_broker.get_open_positions() -- extra keys
    ignored). betas: {coin: beta_to_btc or None}.

    A SHORT position's beta contribution is the NEGATIVE of its beta (if
    you're short a positive-beta asset, a BTC rally hurts you the same way
    a long negative-beta asset would) -- signed_value already encodes this
    (position_value * -1 for SHORT), so contribution = signed_value * beta
    falls out correctly without a separate sign flip.

    BTC's own beta to itself is definitionally 1.0, so the hedge notional
    that exactly zeroes the aggregate is simply -aggregate_dollar_beta of
    BTC-perp (SHORT if the book is net long-beta, LONG if net short-beta).

    Returns {"contributions": {coin: $}, "skipped": [coins with no beta],
    "aggregate_dollar_beta": $, "hedge_side": "LONG"/"SHORT"/"FLAT",
    "hedge_notional": $ (always >= 0)}."""
    contributions = {}
    skipped = []
    total = 0.0
    for coin, pos in positions.items():
        beta = betas.get(coin)
        if beta is None:
            skipped.append(coin)
            continue
        signed_value = pos["position_value"] * (1 if pos["side"] == "LONG" else -1)
        contrib = signed_value * beta
        contributions[coin] = contrib
        total += contrib

    if total > 1e-9:
        hedge_side = "SHORT"
    elif total < -1e-9:
        hedge_side = "LONG"
    else:
        hedge_side = "FLAT"

    return {
        "contributions": contributions,
        "skipped": skipped,
        "aggregate_dollar_beta": total,
        "hedge_side": hedge_side,
        "hedge_notional": abs(total),
    }


def _btc_symbol():
    return dl.SYMBOLS.get("BTC") or dl.COMMON_SYMBOLS.get("BTC")


def compute_book_beta_hedge(positions):
    """End-to-end: fetch BTC + every position's own history, compute betas,
    run compute_portfolio_beta_hedge(). Returns None if BTC itself can't be
    fetched (nothing to hedge against) or there are no open positions."""
    if not positions:
        return None
    btc_df = dl.fetch_ohlcv(_btc_symbol())
    if btc_df is None or btc_df.empty:
        return None
    btc_returns = btc_df["log_return"].dropna()

    betas = {}
    for coin in positions:
        symbol = dl.SYMBOLS.get(coin) or dl.COMMON_SYMBOLS.get(coin)
        if symbol is None:
            betas[coin] = None
            continue
        df = dl.fetch_ohlcv(symbol)
        if df is None or df.empty:
            betas[coin] = None
            continue
        betas[coin] = compute_beta(df["log_return"].dropna(), btc_returns)

    result = compute_portfolio_beta_hedge(positions, betas)
    result["betas"] = betas
    return result


def main():
    p = argparse.ArgumentParser(description="Script 59 — Portfolio Beta Hedge (BTC market-factor)")
    p.add_argument("--profile", choices=["main", "aggressive", "conservative", "testnet"],
                    default="main")
    args = p.parse_args()

    print("=" * 70)
    print(f"PORTFOLIO BETA HEDGE -- profile={args.profile}")
    print("=" * 70)

    from hyperliquid_broker import HyperliquidBroker
    broker = HyperliquidBroker(profile=args.profile)
    positions = broker.get_open_positions()

    if not positions:
        print("\n  No open positions -- nothing to hedge.")
        return

    result = compute_book_beta_hedge(positions)
    if result is None:
        print("\n  Couldn't fetch BTC's own history -- nothing to hedge against.")
        return

    print(f"\n  {len(positions)} open position(s), beta measured over the trailing "
          f"{BETA_LOOKBACK_DAYS} bars vs. BTC:\n")
    for coin, pos in positions.items():
        beta = result["betas"].get(coin)
        contrib = result["contributions"].get(coin)
        beta_txt = f"{beta:+.2f}" if beta is not None else "n/a"
        contrib_txt = f"${contrib:+,.2f}" if contrib is not None else "n/a (excluded)"
        print(f"  {coin:8s}  {pos['side']:5s}  ${pos['position_value']:>9,.2f}  "
              f"beta={beta_txt:>7s}  dollar-beta contribution={contrib_txt}")

    if result["skipped"]:
        print(f"\n  Skipped (insufficient history to trust a beta estimate): {result['skipped']}")

    print(f"\n  Aggregate portfolio dollar-beta exposure to BTC: ${result['aggregate_dollar_beta']:+,.2f}")
    if result["hedge_side"] == "FLAT":
        print("  Book is already ~beta-neutral -- no hedge needed.")
    else:
        print(f"  Recommended hedge: {result['hedge_side']} ${result['hedge_notional']:,.2f} "
              f"notional of BTC-perp.")
        print("  (This nets aggregate dollar-beta to ~$0 -- what's left in the book afterward "
              "is closer to pure idiosyncratic edge, not correlated market-wide exposure.)")

    print("\n  Analysis only -- NOT wired into 30_live_executor.py or any live execution path. "
          "Placing this hedge (if you want it) is a separate, explicit action.")


if __name__ == "__main__":
    main()
