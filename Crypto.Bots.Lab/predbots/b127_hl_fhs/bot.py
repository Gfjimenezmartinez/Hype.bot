"""b127_hl_fhs -- fhs on HYPERLIQUID.

FILTERED HISTORICAL SIMULATION (Crypto.Quant.AI.Bot.Auto/1_density_distribution_analysis.py): the empirical
distribution of past moves over the same horizon, each divided by the volatility at its
start, rescaled to today's volatility. No distribution assumed.

Control: b64/b65.
Same strategy and parameters as b126_pm_fhs on the other venue.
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
    "dist_model": "fhs"
}
