"""b133_hl_obi -- obi on HYPERLIQUID.

ORDER-BOOK IMBALANCE (the main bot's orderbook-imbalance study): in the first 30% of a
5-60 min window, if bid size minus ask size within 10bp of the Binance mid is >= 40% of the
total, bet that direction, paying at most fair + 2c.

Control: b68/b69 (momentum).
Same strategy and parameters as b132_pm_obi on the other venue.
Code: core/predmkt/mathbots3.py:obi_direction. Run by run_predmkt.py. PAPER ONLY.
"""
CONFIG = {
    "start_equity": 10000,
    "usd": 100,
    "px_lo": 0.03,
    "px_hi": 0.75,
    "max_open": 40,
    "venue": "hyperliquid",
    "strategy": "obi_direction",
    "max_dur": 3600,
    "max_elapsed": 0.3,
    "min_imbalance": 0.4,
    "max_premium": 0.02,
    "min_tau": 60
}
