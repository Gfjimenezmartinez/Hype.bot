"""
================================================================
close_small_positions.py — Close positions under a margin threshold
================================================================
One-off utility, same category as transfer_funds.py -- not part of the
automated pipeline. Closes every open position whose margin is below
--min-margin (default $10) via a reduce-only market close (Hyperliquid
SDK's own market_close -- IOC limit at an aggressive slippage-bounded
price, sized off the live position itself).

Always prints a dry-run table first (coin, margin used, position value,
unrealized P&L) -- requires --confirm to actually place any close order.

Usage:
    python close_small_positions.py                        # dry run, $10 default
    python close_small_positions.py --min-margin 15         # dry run, custom threshold
    python close_small_positions.py --confirm               # ACTUALLY CLOSES THEM
    python close_small_positions.py --profile testnet --confirm
================================================================
"""

import argparse

from hyperliquid_broker import HyperliquidBroker


def find_small_positions(broker: HyperliquidBroker, min_margin: float) -> dict:
    positions = broker.get_open_positions()
    return {coin: p for coin, p in positions.items() if p["margin_used"] < min_margin}


def print_table(small: dict):
    print(f"\n  {'Coin':<8}{'Side':<7}{'Margin':>10}{'Value':>12}{'uPnL':>10}")
    for coin, p in small.items():
        print(f"  {coin:<8}{p['side']:<7}{p['margin_used']:>10.2f}"
              f"{p['position_value']:>12.2f}{p['unrealized_pnl']:>+10.2f}")


def close_positions(broker: HyperliquidBroker, small: dict) -> dict:
    """Actually closes every coin in `small` via a reduce-only market
    close. Extracted from main() (2026-09-14) so this real behavior --
    one coin's close failing must never stop the rest -- has its own test
    coverage instead of only being exercised by hand against a live
    account. Returns {coin: "closed" or the exception string}."""
    results = {}
    for coin in small:
        try:
            resp = broker.market_close(coin)
            print(f"  {coin}: closed -- {resp}")
            results[coin] = "closed"
        except Exception as e:
            # One coin's close failing must not stop the rest.
            print(f"  {coin}: ERROR closing -- {e}")
            results[coin] = str(e)
    return results


def main():
    parser = argparse.ArgumentParser(description="Close every open position under a margin threshold")
    # BUG FIXED 2026-09-14 -- same stale-profile-list fix as dead_mans_
    # switch.py's own choices list, see that file's comment for why.
    parser.add_argument("--profile",
                         choices=["main", "aggressive", "conservative", "scout", "fade", "restart", "testnet"],
                         default="main")
    parser.add_argument("--min-margin", type=float, default=10.0, metavar="USDC",
                         help="Close any position with margin used below this (default $10).")
    parser.add_argument("--confirm", action="store_true",
                         help="Actually place the closes. Without this, only shows what would happen.")
    args = parser.parse_args()

    broker = HyperliquidBroker(profile=args.profile)
    small = find_small_positions(broker, args.min_margin)

    if not small:
        print(f"\n  No open positions under ${args.min_margin:,.2f} margin. Nothing to do.")
        return

    print(f"\n  {len(small)} position(s) under ${args.min_margin:,.2f} margin:")
    print_table(small)
    total_upnl = sum(p["unrealized_pnl"] for p in small.values())
    print(f"\n  Combined unrealized P&L if closed now: ${total_upnl:+,.2f}")

    if not args.confirm:
        print("\n  DRY RUN -- pass --confirm to actually close these positions.")
        return

    print(f"\n  !! LIVE — closing {len(small)} position(s) now.")
    close_positions(broker, small)

    print("\nDone. Re-run without --confirm to verify no small positions remain "
          "(fills can take a moment to reflect).")


if __name__ == "__main__":
    main()
