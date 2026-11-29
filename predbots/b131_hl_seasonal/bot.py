"""b131_hl_seasonal -- seasonal on HYPERLIQUID.

SEASONAL VOLATILITY (Crypto.Quant.AI.Bot.Auto/58_spectral_analysis.py): variance scaled by the hour-of-day /
weekend profile over the contract's own window (41 days of 1h bars).

Control: b64/b65.
Same strategy and parameters as b130_pm_seasonal on the other venue.
Code: core/predmkt/mathbots3.py:fair_value_dist. Run by run_predmkt.py. PAPER ONLY.
"""
CONFIG = {
    "start_equity": 10000,
    "usd": 100,
    "px_lo": 0.03,
    "px_hi": 0.97,
    "max_open": 40,
    "venue": "hyperliquid",
    "strategy": "fair_value_dist",
    "min_edge": 0.04,
    "min_tau": 20,
    "dist_model": "seasonal"
}
