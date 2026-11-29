"""b136 -- CROSS-VENUE ARBITRAGE, Polymarket x Hyperliquid.

Hyperliquid lists BTC contracts that settle on Chainlink's BTC/USD 60s TWAP stream -- the
price Polymarket's Up/Down windows settle on. When both expire at the same time, YES on the
lower strike + NO on the higher strike pays >= $1 whatever happens; buy both legs (one per
venue) when they cost < $1 - fees - 1c. Polymarket strikes are estimated, so strikes must
differ by >= 3bp. Legs fill independently (legging risk kept). Seen live 2026-11-29: HL
threshold 59,416.48 vs Polymarket's 22:00-22:15 UTC strike ~59,485.
Code: core/predmkt/mathbots3.py:cross_arb. Run by run_predmkt.py in both venue threads. PAPER ONLY.
"""
CONFIG = {
    "start_equity": 10000,
    "usd": 100,
    "px_lo": 0.03,
    "px_hi": 0.97,
    "max_open": 40,
    "venue": "both",
    "strategy": "cross_arb",
    "min_edge": 0.01,
    "max_age_s": 8,
    "min_tau": 30,
    "min_gap_bp": 3.0,
    "ref": "chainlink-twap60"
}
