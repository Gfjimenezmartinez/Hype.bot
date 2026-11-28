"""b35 -- copy account 0x418a...8888 (selected 2026-11-28).

Leader  0x418aa6bf98a2b2bc93779f810330d88cde488888
        history 492d, 62% of 30-day windows profitable (n=16), all-time perp P&L $40.86M, worst give-back 74% of peak equity, largest single step 20% of total P&L
        at selection: equity $0.53M, 2 positions, 6.31x gross, 8 fills/day (93% maker), top coins ETH,TRUMP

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

CONFIG = {"start_equity": 10_000, "cycle": "5m", "cycle_offset_s": 29, "shadow": False, "score_by": "equity",
          "control": False, "leader": "0x418aa6bf98a2b2bc93779f810330d88cde488888", "band": 0.3, "disaster_stop": 0.25}


def on_cycle(ctx):
    copytrade.run_cycle(ctx)
