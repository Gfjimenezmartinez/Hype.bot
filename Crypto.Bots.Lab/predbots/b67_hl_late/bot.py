"""b67_hl_late -- prediction-market strategy "late" on HYPERLIQUID.

Last 20% of the window only, likely winner only (fair >= 0.85), ask >= 1.5c below fair
after fees: near-decided contracts whose price lags the underlying.

Venue: Hyperliquid HIP-4 outcomes (daily recurring binaries, deployer threshold and touch markets).
Same strategy and parameters as b66_pm_late on the other venue: compare the two.
Code: core/predmkt/strategies.py:late. Run by run_predmkt.py. PAPER ONLY.
"""
CONFIG = {
    "start_equity": 10000,
    "usd": 100,
    "px_lo": 0.03,
    "px_hi": 0.99,
    "max_open": 40,
    "venue": "hyperliquid",
    "strategy": "late",
    "late_frac": 0.2,
    "min_fair": 0.85,
    "min_edge": 0.015,
    "min_tau": 10,
    "fair_cap": 0.99
}
