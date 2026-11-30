"""b149_hl_fused_late -- fused_late on HYPERLIQUID.

KALMAN-FUSED SPOT (Crypto.Quant.AI.Bot.Auto/20, 42): late's rules with the spot from a Kalman fusion of Binance,
Coinbase and Hyperliquid mids (each venue's noise learned online).

Control: b66/b67.
Same strategy and parameters as b148_pm_fused_late on the other venue.
Code: core/predmkt/mathbots4.py:fused_late. Run by run_predmkt.py. PAPER ONLY.
"""
CONFIG = {
    "start_equity": 10000,
    "usd": 100,
    "px_lo": 0.03,
    "px_hi": 0.99,
    "max_open": 40,
    "venue": "hyperliquid",
    "strategy": "fused_late",
    "late_frac": 0.2,
    "min_fair": 0.85,
    "min_edge": 0.015,
    "min_tau": 10,
    "fair_cap": 0.99
}
