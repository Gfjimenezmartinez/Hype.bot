"""b36 -- copy account 0x8e09...70c9 (display name 憨巴小龙) (selected 2026-11-28).

Leader  0x8e096995c3e4a3f0bc5b3ea1cba94de2aa4d70c9
        history 716d, 65% of 30-day windows profitable (n=23), all-time perp P&L $61.02M, worst give-back 79% of peak equity, largest single step 20% of total P&L
        at selection: equity $2.51M, 2 positions, 6.99x gross, 38 fills/day (0% maker), top coins BTC

Rules   every 5 minutes read the leader's open perp positions (public on-chain,
        clearinghouseState) and hold the same book at the same leverage on our
        $10k: target = leader notional / leader equity x our equity, then the lab
        caps (1x per coin, 3x gross; a more levered leader is scaled down across
        the whole book). core/portfolio.rebalance trades it: 30% resize band,
        25% disaster stop, taker fees, so the copy's lag and costs are measured.
        The leader's book is logged every cycle to leader_book.csv (imitation data).
        Leader frozen at launch: a different leader is a new bot.
Picked  see research/copytrade/SELECTION_2026-11-28.md (leaderboard + vaults ->
        consistency screen -> copyability screen).
"""
from core import copytrade

CONFIG = {"start_equity": 10_000, "cycle": "5m", "cycle_offset_s": 38, "shadow": False, "score_by": "equity",
          "control": False, "leader": "0x8e096995c3e4a3f0bc5b3ea1cba94de2aa4d70c9", "band": 0.3, "disaster_stop": 0.25}


def on_cycle(ctx):
    copytrade.run_cycle(ctx)
