"""b84_hl_jump -- jump on HYPERLIQUID.

MERTON JUMP-DIFFUSION: fair_value's rules priced with diffusion + Poisson jumps, calibrated
on the last 25h of 1m returns (3-sigma jump rule; touches by Monte Carlo).

Control (same rules, original math): b64_pm_fair_value / b65_hl_fair_value.
Same strategy and parameters as b83_pm_jump on the other venue.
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
    "model": "merton",
    "min_edge": 0.04,
    "min_tau": 20
}
