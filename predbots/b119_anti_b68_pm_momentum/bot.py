"""b119_anti_b68_pm_momentum -- ANTI-bot of b68_pm_momentum (polymarket): whenever b68_pm_momentum buys a side (a take or a
maker fill, after this bot's start), buy the same number of shares of the OPPOSITE outcome
at its own ask on the next snapshot; hold to settlement. User's request 2026-11-29: the parent
was among the five worst prediction bots. Code: core/predmkt/anti.py. PAPER ONLY.
"""
CONFIG = {
    "start_equity": 10000,
    "venue": "polymarket",
    "strategy": "anti",
    "anti_of": "b68_pm_momentum"
}
