"""b114 -- ANTI-b97: Kalman-hedge pairs, mirrored = trade the spread CONTINUING (2026-11-29).

b97 bets that a stretched cointegrated spread snaps back (enter beyond the 10th/90th percentile,
target the median, stop beyond the 1st/99th). Its replay (Binance 1h 2022+, 408 packages) lost
-0.46% per package and stopped out 68% of the time: stretched spreads kept stretching. This bot
opens the OPPOSITE package on the same signal: direction flipped, stop at b97's target (the fitted
median), target at b97's stop (the 1st/99th percentile), same 168h limit and sizing rule (1% of
equity at the stop distance, B leg = beta x A). Mirror of b97's replay, both legs' costs paid
twice: +0.02% per package, 68% wins -- about break-even. Compare against b97.
"""
import importlib.util
import os

import numpy as np
import pandas as pd

_B97 = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "b97_pairs_kalman", "bot.py")
_spec = importlib.util.spec_from_file_location("b97_for_b114", _B97)
b97 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(b97)

TAG = "anti_pairs_kalman"
CONFIG = dict(b97.CONFIG)


def mirror(sig):
    """b97 package -> the opposite package (dir flipped, stop and target swapped)."""
    return dict(sig, dir=-sig["dir"], stop=sig["target"], target=sig["stop"])


_b97_evaluate = b97.evaluate                            # the parent's own signal, kept before the swap


def evaluate(la, lb, cfg):
    sig = _b97_evaluate(la, lb, cfg)
    return None if sig is None else mirror(sig)


b97.evaluate = evaluate                                  # this private copy of b97 opens mirrored packages
b97.TAG = TAG


def on_cycle(ctx):
    b97.on_cycle(ctx)
