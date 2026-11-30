"""b145_hl_gp -- gp on HYPERLIQUID.

GAUSSIAN PROCESS (Crypto.Quant.AI.Bot.Auto/37_gaussian_processes.py): fair_value's rules on the probability from a
GP fitted to the last 120 bars of log price (bar size by horizon), centred on the live spot.

Control: b64/b65.
Same strategy and parameters as b144_pm_gp on the other venue.
Code: core/predmkt/mathbots4.py:gp_value. Run by run_predmkt.py. PAPER ONLY.
"""
CONFIG = {
    "start_equity": 10000,
    "usd": 100,
    "px_lo": 0.03,
    "px_hi": 0.97,
    "max_open": 40,
    "venue": "hyperliquid",
    "strategy": "gp_value",
    "min_edge": 0.04,
    "min_tau": 20
}
