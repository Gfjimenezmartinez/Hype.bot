"""b87 -- ANTI-b29: Trader Mayne's Monday-range trades, mirrored (data collection, 2026-11-29).

b29 trades reclaims and sweeps of the Monday range in the SuperTrend direction, stop at the sweep
extreme, target the other side of the range (>= 2R). This bot takes the other side: stop at b29's
target, target at b29's stop -- many small wins, rare large losses -- same time limit; b29's
break-even stop move is not mirrored (core/anti.py). It asks whether the "lines" traders who run
this setup are the liquidity for the opposite trade. Replay (Binance 2022+, 3,370 trades): the
mirror wins 68% but -8.0bp per trade net of costs; no Hyperliquid replay. Compare against b29.
"""
from core import anti

CONFIG, on_cycle, parent = anti.make("b29_mayne_monday_range")
