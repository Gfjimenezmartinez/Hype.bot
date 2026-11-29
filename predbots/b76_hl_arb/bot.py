"""b76_hl_arb -- arb on HYPERLIQUID.

NO-ARBITRAGE (core/predmkt/mathbots.py:arb). Buys combinations that pay >= $1 in every
outcome for < $1 after fees: YES+NO of one Polymarket market, or a strike ladder
YES(K1) + NO(K2), K1 < K2, on markets with the same coin, expiry and settlement price.
No forecast involved. Legs fill independently on their next snapshots (legging risk kept).

Same strategy and parameters as b75_pm_arb on the other venue.
Run by run_predmkt.py. PAPER ONLY.
"""
CONFIG = {
    "start_equity": 10000,
    "usd": 100,
    "px_lo": 0.03,
    "px_hi": 0.97,
    "max_open": 40,
    "venue": "hyperliquid",
    "strategy": "arb",
    "min_edge": 0.01,
    "max_age_s": 8,
    "min_tau": 30,
    "min_gap_bp": {
        "polymarket": 3.0,
        "hyperliquid": 0.0
    }
}
