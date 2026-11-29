"""b65_hl_fair_value -- prediction-market strategy "fair_value" on HYPERLIQUID.

Take any side whose best ask sits at least 4c (after fees) below the model's fair value
(core/predmkt/pricing.py: lognormal random walk, Binance 1m volatility, TWAP-aware).

Venue: Hyperliquid HIP-4 outcomes (daily recurring binaries, deployer threshold and touch markets).
Same strategy and parameters as b64_pm_fair_value on the other venue: compare the two.
Code: core/predmkt/strategies.py:fair_value. Run by run_predmkt.py. PAPER ONLY.
"""
CONFIG = {
    "start_equity": 10000,
    "usd": 100,
    "px_lo": 0.03,
    "px_hi": 0.97,
    "max_open": 40,
    "venue": "hyperliquid",
    "strategy": "fair_value",
    "min_edge": 0.04,
    "min_tau": 20
}
