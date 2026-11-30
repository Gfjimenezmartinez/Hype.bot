"""b151_hl_thompson -- thompson on HYPERLIQUID.

THOMPSON SAMPLING (Crypto.Quant.AI.Bot.Auto/31_bayesian_fundamentals.py): every 15 min, draw every same-venue
strategy bot's mean R from its posterior (prior N(0, 0.5^2), unit noise) and copy the new fills of
the best draw, at most $100 a market, until the next draw.

Control: the bots it copies.
Same strategy and parameters as b150_pm_thompson on the other venue.
Code: core/predmkt/mathbots4.py:thompson. Run by run_predmkt.py. PAPER ONLY.
"""
CONFIG = {
    "start_equity": 10000,
    "usd": 100,
    "px_lo": 0.03,
    "px_hi": 0.97,
    "max_open": 40,
    "venue": "hyperliquid",
    "strategy": "thompson",
    "redraw_s": 900
}
