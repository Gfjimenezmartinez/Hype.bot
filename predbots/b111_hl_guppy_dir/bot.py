"""b111_hl_guppy_dir -- guppy_dir on HYPERLIQUID.

GUPPY DIRECTION: in the first 25% of a window, bet the side of a full Guppy separation
(CryptoCartel guidebook pp. 67-93) on bars sized to the window, paying at most fair + 3c.

Control: b68_pm_momentum / b69_hl_momentum.
Same strategy and parameters as b110_pm_guppy_dir on the other venue.
Code: core/predmkt/mathbots2.py:guppy_direction. Run by run_predmkt.py. PAPER ONLY.
"""
CONFIG = {
    "start_equity": 10000,
    "usd": 100,
    "px_lo": 0.03,
    "px_hi": 0.75,
    "max_open": 40,
    "venue": "hyperliquid",
    "strategy": "guppy_direction",
    "max_elapsed": 0.25,
    "max_premium": 0.03,
    "min_tau": 60
}
