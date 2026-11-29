"""b125_hl_evt -- evt on HYPERLIQUID.

EXTREME VALUE TAILS (Crypto.Quant.AI.Bot.Auto/2_extreme_value_analysis.py): filtered historical simulation
with Generalized-Pareto tails beyond the 10th/90th percentile of standardized moves.

Control: b64/b65 (lognormal) and b126/b127 (same without the GPD tails).
Same strategy and parameters as b124_pm_evt on the other venue.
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
    "dist_model": "evt"
}
