"""b38 -- copy vault Long HYPE & BTC | Short Garbage (selected 2026-11-28).

Leader  0xac26cf5f3c46b5e102048c65b977d2551b72a9c7
        history 597d, 74% of 30-day windows profitable (n=19), all-time perp P&L $2.57M, worst give-back 19% of peak equity, largest single step 33% of total P&L
        at selection: equity $2.73M, 40 positions, 1.61x gross, 0 fills/day (0% maker), top coins HYPE,ETH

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

CONFIG = {"start_equity": 10_000, "cycle": "5m", "cycle_offset_s": 56, "shadow": False, "score_by": "equity",
          "control": False, "leader": "0xac26cf5f3c46b5e102048c65b977d2551b72a9c7", "band": 0.3, "disaster_stop": 0.25}


def on_cycle(ctx):
    copytrade.run_cycle(ctx)
