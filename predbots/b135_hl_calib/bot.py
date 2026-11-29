"""b135_hl_calib -- calib on HYPERLIQUID.

BAYESIAN CALIBRATION (Crypto.Quant.AI.Bot.Auto/25, 31-32): logistic regression of settled outcomes on
logit(model fair) and logit(market mid), trained hourly on our own recorded snapshots; trades
fair_value's rules on that probability ONLY while it beats the market's Brier score on the
newest 20% of markets. Idle until then (needs >= 150 settled markets per venue).

Control: b64/b65.
Same strategy and parameters as b134_pm_calib on the other venue.
Code: core/predmkt/mathbots3.py:calibrated_value. Run by run_predmkt.py. PAPER ONLY.
"""
CONFIG = {
    "start_equity": 10000,
    "usd": 100,
    "px_lo": 0.03,
    "px_hi": 0.97,
    "max_open": 40,
    "venue": "hyperliquid",
    "strategy": "calibrated_value",
    "min_edge": 0.04,
    "min_tau": 20
}
