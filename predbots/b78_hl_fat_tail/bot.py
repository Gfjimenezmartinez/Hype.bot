"""b78_hl_fat_tail -- fat_tail on HYPERLIQUID.

FAT TAILS: fair_value's rules (same parameters as b64/b65) priced with a Student-t
(nu = 4, same variance) instead of the lognormal: far strikes and touches get more weight.

Control (same rules, original math): b64_pm_fair_value / b65_hl_fair_value.
Same strategy and parameters as b77_pm_fat_tail on the other venue.
Run by run_predmkt.py. PAPER ONLY.
"""
CONFIG = {
    "start_equity": 10000,
    "usd": 100,
    "px_lo": 0.03,
    "px_hi": 0.97,
    "max_open": 40,
    "venue": "hyperliquid",
    "strategy": "fair_value_model",
    "model": "student_t",
    "min_edge": 0.04,
    "min_tau": 20
}
