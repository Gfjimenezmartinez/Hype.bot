"""b85 -- ANTI-b13: b13's capitulation-reversal trades, mirrored (data collection, 2026-11-29).

b13 fades a violent 1h candle with abnormal volume (crash -> long, blow-off -> short). This bot takes
the OTHER side of every b13 trade: stop at b13's target (the 50% retrace), target at b13's stop
(beyond the candle's extreme), same 12h time stop (core/anti.py). The thesis it tests: the
forced-flow candle keeps going -- the way a chart trader who "buys the breakout" would play it.
Replay (b13's shadow trades mirrored, before sizing): Binance 2022+ 21,177 trades, price move
+12.6bp per trade for the mirror but 13bp of costs -> +0.1bp net; Hyperliquid 776 trades -14.6bp.
Expected about break-even: b13 loses to its signal AND to costs. Compare against b13.
"""
from core import anti

CONFIG, on_cycle, parent = anti.make("b13_capitulation_reversal")
