"""b112 -- ANTI-b98: every classic chart-pattern trade mirrored (data collection, 2026-11-29).

b98 trades the classic breakout of triangles, wedges, head & shoulders and base reclaims, stop at the
pattern level, target 2R, 48h. This bot takes the other side: the "failed breakout" trade -- stop at
b98's 2R target, target at b98's stop, same 48h (core/anti.py). It asks whether the people trading
the lines are the liquidity for the opposite move. b98's replay (Binance 1h 2022+, 15,433 trades):
-0.048R per trade; ascending triangle longs -0.10R (t -4.8) and falling-wedge longs -0.09R (t -2.3)
are the clearest losers. A mirror pays costs too, so it wins only where b98's loss is its signal.
Compare against b98.
"""
from core import anti

CONFIG, on_cycle, parent = anti.make("b98_chart_patterns")
