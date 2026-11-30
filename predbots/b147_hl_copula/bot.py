"""b147_hl_copula -- copula on HYPERLIQUID.

COPULA CROSS-COIN (Crypto.Quant.AI.Bot.Auto/18_copula_risk.py): ETH/SOL/XRP/HYPE contracts priced with what the
same-expiry BTC contract's market price says beyond our BTC model, passed through a Gaussian
copula with the coins' 1m-return correlation; then fair_value's rules. BTC itself not traded.

Control: b64/b65.
Same strategy and parameters as b146_pm_copula on the other venue.
Code: core/predmkt/mathbots4.py:copula_value. Run by run_predmkt.py. PAPER ONLY.
"""
CONFIG = {
    "start_equity": 10000,
    "usd": 100,
    "px_lo": 0.03,
    "px_hi": 0.97,
    "max_open": 40,
    "venue": "hyperliquid",
    "strategy": "copula_value",
    "min_edge": 0.04,
    "min_tau": 20,
    "max_age_s": 8,
    "max_btc_spread": 0.05
}
