"""b82_hl_kelly -- kelly on HYPERLIQUID.

JOINT KELLY sizing: fair_value's entries (same min_edge), each stake the quarter-Kelly bet
given every open position, over correlated scenarios of all coins (corr ~0.9).

Control (same rules, original math): b64_pm_fair_value / b65_hl_fair_value.
Same strategy and parameters as b81_pm_kelly on the other venue.
Run by run_predmkt.py. PAPER ONLY.
"""
CONFIG = {
    "start_equity": 10000,
    "usd": 100,
    "px_lo": 0.03,
    "px_hi": 0.97,
    "max_open": 40,
    "venue": "hyperliquid",
    "strategy": "kelly",
    "min_edge": 0.04,
    "min_tau": 20,
    "kelly_frac": 0.25,
    "max_bet": 500,
    "min_bet": 10,
    "n_scen": 3000
}
