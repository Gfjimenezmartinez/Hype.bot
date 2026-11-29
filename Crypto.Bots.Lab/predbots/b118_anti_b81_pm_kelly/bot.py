"""b118_anti_b81_pm_kelly -- ANTI-bot of b81_pm_kelly (polymarket): whenever b81_pm_kelly buys a side (a take or a
maker fill, after this bot's start), buy the same number of shares of the OPPOSITE outcome
at its own ask on the next snapshot; hold to settlement. User's request 2026-11-29: the parent
was among the five worst prediction bots. Code: core/predmkt/anti.py. PAPER ONLY.
"""
CONFIG = {
    "start_equity": 10000,
    "venue": "polymarket",
    "strategy": "anti",
    "anti_of": "b81_pm_kelly"
}
