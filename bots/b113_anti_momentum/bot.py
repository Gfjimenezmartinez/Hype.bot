"""b113 -- ANTI-b7: the momentum screener's trades mirrored (data collection, 2026-11-29).

b7 (the main bot's EXPLOSION / EXHAUSTION momentum screener) is the lab's worst main book live
(-8.9% in 4 days, 60 trades, -0.08R; its BTC-hedged alpha in the study was ~0). This bot takes the
other side of every b7 trade: side flipped, stop at b7's target, target at b7's stop, same time stop
(core/anti.py; b7's stop management is not mirrored). Compare against b7 and b33 (b7 shorts-only).
"""
from core import anti

CONFIG, on_cycle, parent = anti.make("b7_momentum")
