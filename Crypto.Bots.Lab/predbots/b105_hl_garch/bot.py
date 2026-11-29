"""b105_hl_garch -- garch on HYPERLIQUID.

GARCH VOLATILITY: fair_value's rules (same as b64/b65) with the variance forecast by a
GARCH(1,1)-t over the contract's remaining time (the main bot's model; non-converged fits
rejected) instead of the fixed 1h/4h realised blend.

Control: b64_pm_fair_value / b65_hl_fair_value.
Same strategy and parameters as b104_pm_garch on the other venue.
Code: core/predmkt/mathbots2.py:fair_value_vol. Run by run_predmkt.py. PAPER ONLY.
"""
CONFIG = {
    "start_equity": 10000,
    "usd": 100,
    "px_lo": 0.03,
    "px_hi": 0.97,
    "max_open": 40,
    "venue": "hyperliquid",
    "strategy": "fair_value_vol",
    "min_edge": 0.04,
    "min_tau": 20,
    "vol_model": "garch"
}
