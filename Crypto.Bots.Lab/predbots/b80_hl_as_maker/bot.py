"""b80_hl_as_maker -- as_maker on HYPERLIQUID.

AVELLANEDA-STOIKOV market making: bids around a reservation price shifted against inventory
(r = f - q k_inv f(1-f)), half-spread gamma f(1-f)/2 + d0. Can hold both sides (a hedge).

Control (same rules, original math): b70_pm_maker / b71_hl_maker.
Same strategy and parameters as b79_pm_as_maker on the other venue.
Run by run_predmkt.py. PAPER ONLY.
"""
CONFIG = {
    "start_equity": 10000,
    "usd": 100,
    "px_lo": 0.03,
    "px_hi": 0.97,
    "max_open": 40,
    "venue": "hyperliquid",
    "strategy": "as_maker",
    "gamma": 0.1,
    "k_inv": 0.1,
    "d0": 0.01,
    "max_stakes": 3,
    "min_tau": 60
}
