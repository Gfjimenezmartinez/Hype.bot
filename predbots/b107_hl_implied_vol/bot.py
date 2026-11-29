"""b107_hl_implied_vol -- implied_vol on HYPERLIQUID.

IMPLIED VOLATILITY: fair_value's rules with Deribit's DVOL (30-day implied vol) as the
volatility. BTC and ETH only (no DVOL for other coins).

Control: b64_pm_fair_value / b65_hl_fair_value.
Same strategy and parameters as b106_pm_implied_vol on the other venue.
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
    "vol_model": "implied"
}
