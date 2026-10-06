"""
================================================================
dead_mans_switch.py — Hyperliquid native Dead Man's Switch (cancel-only)
================================================================
Standalone operational utility, same category as transfer_funds.py --
NOT part of the automated pipeline. In particular, NOT called anywhere
from 30_live_executor.py, on purpose: the whole point of a dead man's
switch is surviving the main process dying, so it can't depend on that
same process (or its --loop) to keep working.

Uses Hyperliquid's own exchange-enforced schedule_cancel: arm a future
timestamp, and if nobody re-arms it before then, Hyperliquid itself
cancels every one of your resting orders -- protection that holds even
if this machine loses power or the bot crashes outright.

CANCEL-ONLY, BY DESIGN: schedule_cancel cancels ALL open orders
indiscriminately, including the reduce-only SL/TP trigger orders
protecting an already-OPEN position. Arming it while a position is
open would strip that position's stop-loss the instant the trigger
fires -- exactly the outcome a dead man's switch exists to prevent,
not cause. So --arm-minutes REFUSES to arm whenever any position is
open, and actively clears (disarms) any previously-scheduled cancel
time in that case too -- a stale arm from an earlier flat period must
not be allowed to fire later and strip protection off a position that
didn't exist yet when it was set.

Every path here (arm, refuse-and-clear, disarm) is itself a real signed
action against the real account -- there is no dry-run mode, unlike
every other script in this suite. Think before running this against a
live account with open positions.

Usage:
    python dead_mans_switch.py --arm-minutes 30
        # if flat: arms cancellation for now+30min
        # if any position is open: refuses to arm, disarms any pending
        #   schedule instead, and prints why

    python dead_mans_switch.py --disarm
        # unconditionally clears any pending scheduled cancellation

    python dead_mans_switch.py --profile testnet --arm-minutes 30
        # same, against the Hyperliquid Testnet account
        # (--profile also accepts main/aggressive/conservative/scout/fade/restart
        # -- one dead man's switch invocation only ever covers ONE wallet, so a
        # multi-wallet setup needs one scheduled task per profile)

Intended use: invoke this on a recurring schedule (cron / Windows Task
Scheduler) OUTSIDE this suite's own --loop -- e.g. every 10-15 minutes,
arming ~2-3x that far out, so a genuine outage (not just a slow cycle)
is what lets the arm actually expire.
================================================================
"""

import argparse
import time

from hyperliquid_broker import HyperliquidBroker


def arm(broker: HyperliquidBroker, minutes: float):
    positions = broker.get_open_positions()
    if positions:
        broker.schedule_cancel(None)
        print(f"  {len(positions)} position(s) open ({', '.join(positions)}) -- "
              "refusing to arm (would strip their SL/TP the instant it triggers). "
              "Cleared any previously-pending schedule instead.")
        return
    cancel_at_ms = int(time.time() * 1000) + int(minutes * 60_000)
    broker.schedule_cancel(cancel_at_ms)
    when = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(cancel_at_ms / 1000))
    print(f"  Armed -- flat right now, so all resting orders will auto-cancel at "
          f"{when} unless this is re-run before then.")


def disarm(broker: HyperliquidBroker):
    broker.schedule_cancel(None)
    print("  Disarmed -- any pending scheduled cancellation cleared.")


def main():
    p = argparse.ArgumentParser(
        description="Hyperliquid Dead Man's Switch (cancel-only, standalone -- see module docstring)")
    # BUG FIXED 2026-09-14 (found while auditing this suite's real-money
    # utility scripts for stale profile references): this list still had
    # "momentum" and "scalp" -- both retired this session (48_momentum_
    # executor.py and 54_scalp_trader.py deleted, hyperliquid_broker.py's
    # own _CONFIG_PATHS/_API_URLS no longer have those keys at all) -- and
    # was MISSING "fade"/"restart", two real, currently-active wallets
    # added this session that never got added here. Not a silent bug
    # (HyperliquidBroker.__init__ already raises a clear ValueError for an
    # unrecognized profile), but misleading either direction: offering two
    # dead profiles as if they still worked, and hiding two live ones that
    # actually need their own dead-man's-switch schedule. Sourced from
    # hyperliquid_broker._API_URLS's own current key set, not retyped.
    p.add_argument("--profile",
                    choices=["main", "aggressive", "conservative", "scout", "fade", "restart", "testnet"],
                    default="main")
    p.add_argument("--arm-minutes", type=float, default=None, metavar="MINUTES",
                    help="Arm (or re-arm) the switch this many minutes out. Refuses "
                         "to arm while any position is open (see module docstring).")
    p.add_argument("--disarm", action="store_true", help="Clear any pending scheduled cancellation.")
    args = p.parse_args()

    if not args.disarm and args.arm_minutes is None:
        p.print_help()
        return

    broker = HyperliquidBroker(profile=args.profile)

    if args.disarm:
        disarm(broker)
        return
    arm(broker, args.arm_minutes)


if __name__ == "__main__":
    main()
