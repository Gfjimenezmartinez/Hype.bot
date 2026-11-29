"""b129_hl_regime -- regime on HYPERLIQUID.

REGIME MIXTURE (Crypto.Quant.AI.Bot.Auto/15, 36, 56-57 regime scripts): 2-state Gaussian HMM on 1m returns;
the price is a mixture over the current calm/volatile state, with switching.

Control: b64/b65.
Same strategy and parameters as b128_pm_regime on the other venue.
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
    "dist_model": "regime"
}
