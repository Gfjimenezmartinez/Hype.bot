"""b69_hl_momentum -- prediction-market strategy "momentum" on HYPERLIQUID.

First 25% of the window: if the underlying moved >= 1 sigma over the last window-length,
bet it continues, paying at most fair + 3c. Tests momentum over the random-walk price;
also the main labelled-data source for a later ML model.

Venue: Hyperliquid HIP-4 outcomes (daily recurring binaries, deployer threshold and touch markets).
Same strategy and parameters as b68_pm_momentum on the other venue: compare the two.
Code: core/predmkt/strategies.py:momentum. Run by run_predmkt.py. PAPER ONLY.
"""
CONFIG = {
    "start_equity": 10000,
    "usd": 100,
    "px_lo": 0.03,
    "px_hi": 0.75,
    "max_open": 40,
    "venue": "hyperliquid",
    "strategy": "momentum",
    "max_elapsed": 0.25,
    "z_min": 1.0,
    "max_premium": 0.03,
    "min_tau": 60,
    "max_lookback_s": 3600
}
