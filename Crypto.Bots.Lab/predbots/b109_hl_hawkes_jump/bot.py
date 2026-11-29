"""b109_hl_hawkes_jump -- hawkes_jump on HYPERLIQUID.

HAWKES JUMPS: Merton jump-diffusion with a self-exciting jump rate (Hawkes fit on 3-sigma
1m jumps; adapted from the main bot's 51_hawkes_cascade_model.py), integrated over the
remaining time.

Control: b83_pm_jump / b84_hl_jump.
Same strategy and parameters as b108_pm_hawkes_jump on the other venue.
Code: core/predmkt/mathbots2.py:fair_value_hawkes. Run by run_predmkt.py. PAPER ONLY.
"""
CONFIG = {
    "start_equity": 10000,
    "usd": 100,
    "px_lo": 0.03,
    "px_hi": 0.97,
    "max_open": 40,
    "venue": "hyperliquid",
    "strategy": "fair_value_hawkes",
    "min_edge": 0.04,
    "min_tau": 20
}
