"""b86 -- ANTI-b5: b5's cross-sectional z-fade trades, mirrored = relative-strength momentum (2026-11-29).

b5 fades a coin whose 24h move vs the market median is >= 2.5 sd (strong -> short, weak -> long).
This bot follows it instead (strong -> long, weak -> short): same 24h hold, a 3 x ATR stop on the
other side, no target (b5 has none) (core/anti.py). Replay (b5's shadow trades mirrored): Binance
2022+ 11,514 trades +3.9bp per trade net of 13bp costs; Hyperliquid 725 trades +11.2bp -- the only
one of the three anti-bots positive on both venues. Compare against b5.
"""
from core import anti

CONFIG, on_cycle, parent = anti.make("b5_xsec_zfade")
