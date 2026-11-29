"""b70_pm_maker -- prediction-market strategy "maker" on POLYMARKET.

Rest bids 3c under fair value on both sides (no taker fee), re-quoted as fair moves;
filled only when a seller comes down to the bid (core/predmkt/book.py).

Venue: Polymarket Up/Down (BTC/ETH/SOL/XRP; 5m, 15m, 1h, 4h, daily; Chainlink 60s TWAP).
Same strategy and parameters as b71_hl_maker on the other venue: compare the two.
Code: core/predmkt/strategies.py:maker. Run by run_predmkt.py. PAPER ONLY.
"""
CONFIG = {
    "start_equity": 10000,
    "usd": 100,
    "px_lo": 0.03,
    "px_hi": 0.97,
    "max_open": 40,
    "venue": "polymarket",
    "strategy": "maker",
    "maker_edge": 0.03,
    "min_tau": 60
}
