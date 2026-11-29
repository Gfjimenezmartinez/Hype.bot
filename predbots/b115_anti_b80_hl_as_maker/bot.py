"""b115_anti_b80_hl_as_maker -- ANTI-bot of b80_hl_as_maker (hyperliquid): whenever b80_hl_as_maker buys a side (a take or a
maker fill, after this bot's start), buy the same number of shares of the OPPOSITE outcome
at its own ask on the next snapshot; hold to settlement. User's request 2026-11-29: the parent
was among the five worst prediction bots. Code: core/predmkt/anti.py. PAPER ONLY.
"""
CONFIG = {
    "start_equity": 10000,
    "venue": "hyperliquid",
    "strategy": "anti",
    "anti_of": "b80_hl_as_maker"
}
