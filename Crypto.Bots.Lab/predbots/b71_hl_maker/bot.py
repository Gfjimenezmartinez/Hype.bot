"""b71_hl_maker -- prediction-market strategy "maker" on HYPERLIQUID.

Rest bids 3c under fair value on both sides (no taker fee), re-quoted as fair moves;
filled only when a seller comes down to the bid (core/predmkt/book.py).

Venue: Hyperliquid HIP-4 outcomes (daily recurring binaries, deployer threshold and touch markets).
Same strategy and parameters as b70_pm_maker on the other venue: compare the two.
Code: core/predmkt/strategies.py:maker. Run by run_predmkt.py. PAPER ONLY.
"""
CONFIG = {
    "start_equity": 10000,
    "usd": 100,
    "px_lo": 0.03,
    "px_hi": 0.97,
    "max_open": 40,
    "venue": "hyperliquid",
    "strategy": "maker",
    "maker_edge": 0.03,
    "min_tau": 60
}
