"""core/ta.py (CryptoCartel guidebook tools) on hand-built bars."""
import importlib.util
import os

import numpy as np
import pandas as pd
import pytest

from core import ta

LAB = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def bars(closes, spread=0.5, opens=None, vol=None):
    c = np.asarray(closes, float)
    o = np.asarray(opens, float) if opens is not None else np.r_[c[0], c[:-1]]
    h = np.maximum(o, c) + spread
    l = np.minimum(o, c) - spread
    v = np.asarray(vol, float) if vol is not None else np.full(len(c), 100.0)
    idx = pd.date_range("2026-01-01", periods=len(c), freq="4h")
    return pd.DataFrame({"o": o, "h": h, "l": l, "c": c, "v": v}, index=idx)


def test_guppy_groups_and_flip_in_a_trend_reversal():
    df = bars(list(np.linspace(200, 100, 120)) + list(np.linspace(100, 160, 60)))
    g = ta.guppy(df)
    assert g["t_max"].iloc[110] < g["i_min"].iloc[110]          # downtrend: traders fully below
    assert g["t_min"].iloc[-1] > g["i_max"].iloc[-1]            # uptrend: traders fully above
    assert ta.investors_ordered(g, 1) and not ta.investors_ordered(g, -1)


def test_countback_line_by_hand():
    # lows (no spread): 10, 9, 8, 8, 7.5, 9.5(high bar), 9.2 -> from the highest-high bar (idx 5, low 9.5):
    # left: 7.5 (<9.5) step1, 8 (<7.5? no), 8 no, 9 no, 10 no -> only one step -> None with steps=3
    lows = [10, 9, 8, 8, 7.5, 9.5, 9.2]
    highs = [11, 10, 9, 9, 8.5, 12, 10]
    df = pd.DataFrame({"o": lows, "h": highs, "l": lows, "c": lows, "v": 1.0})
    assert ta.countback_line(df, 1, lookback=7) is None
    # descending lows to the left of the high: 6, 7, 7, 8, 9, (high bar low 10) -> 9, 8, 7 (equal 7 once)
    lows = [6, 7, 7, 8, 9, 10]
    highs = [7, 8, 8, 9, 10, 15]
    df = pd.DataFrame({"o": lows, "h": highs, "l": lows, "c": lows, "v": 1.0})
    assert ta.countback_line(df, 1, lookback=6) == 7
    # short mirror: highs rising to the left of the lowest-low bar
    df2 = pd.DataFrame({"o": 0, "h": [14, 13, 13, 12, 11, 10], "l": [13, 12, 12, 11, 10, 5], "c": 0, "v": 1.0})
    assert ta.countback_line(df2, -1, lookback=6) == 13


def test_swings_and_structure():
    zig = [10, 12, 11, 14, 12, 16, 13, 18, 15, 20, 17, 21, 19]     # higher highs, higher lows
    def pts(xs):                                                     # one price per bar, +-0.1 wicks
        return pd.DataFrame({"o": xs, "h": [x + 0.1 for x in xs], "l": [x - 0.1 for x in xs], "c": xs, "v": 1.0})
    df = pts(zig)
    hs, ls = ta.swings(df, k=1)
    assert len(hs) >= 2 and all(b[1] > a[1] for a, b in zip(hs, hs[1:]))
    assert len(ls) >= 2 and all(b[1] > a[1] for a, b in zip(ls, ls[1:]))
    assert ta.structure(df, k=1) == 1
    assert ta.structure(pts([40 - x for x in zig]), k=1) == -1
    assert ta.structure(pts([10, 14, 11, 13, 12, 13.5, 11.5, 12]), k=1) == 0          # mixed


def test_order_block_and_first_touch():
    # up to a swing high (bar 4), pull back with a down candle (bar 6), rally through the high
    # (break of structure at bar 9), then come back into the down candle's range (bar 12)
    c = [100, 101, 102, 103, 105, 103, 101, 103, 104, 107, 108, 105, 102.5]
    o = [100, 100, 101, 102, 103, 105, 103, 101, 103, 104, 107, 108, 105]
    df = bars(c, spread=0.2, opens=o)
    zones = [z for z in ta.order_blocks(df, k=2) if z["side"] > 0]
    assert zones, "bullish block expected"
    z = zones[-1]
    assert z["ob"] == 6 and df["c"].iloc[6] < df["o"].iloc[6]           # last down candle before the impulse
    assert z["bos"] == 9 and df["c"].iloc[9] > df["h"].iloc[4]           # first close above the swing high
    assert ta.first_touch(df, z, z["bos"]) == 12


def test_clamp_stop():
    assert ta.clamp_stop(99.0, 1, 100.0, 2.0, 1.0, 4.0) == 98.0          # too tight -> 1 ATR
    assert ta.clamp_stop(80.0, 1, 100.0, 2.0, 1.0, 4.0) == 92.0          # too wide -> 4 ATR
    assert ta.clamp_stop(95.0, 1, 100.0, 2.0, 1.0, 4.0) == 95.0
    assert ta.clamp_stop(105.0, -1, 100.0, 2.0, 1.0, 4.0) == 105.0
    assert ta.clamp_stop(101.0, 1, 100.0, 2.0, 1.0, 4.0) == 98.0          # wrong side -> min distance


@pytest.mark.parametrize("name", ["b88_guppy_flip", "b89_guppy_pullback", "b90_guppy_squeeze_breakout",
                                  "b91_guppy_bubble_fade", "b92_order_block", "b93_breaker",
                                  "b94_ema13_sma30_break", "b95_golden_cross", "b96_structure_break"])
def test_bot_signals_run_on_random_walks(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(LAB, "bots", name, "bot.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    rng = np.random.default_rng(3)
    n_sig = 0
    for _ in range(6):
        c = 100 * np.exp(np.cumsum(rng.normal(0, 0.02, 450)))
        df = bars(c, spread=0.5, vol=rng.uniform(50, 300, 450))
        for end in range(260, 450, 3):
            sig = mod.signal(df.iloc[:end], mod.CONFIG)
            if sig:
                n_sig += 1
                assert sig["side"] in (1, -1)
                lvl = sig.get("stop_level")
                if lvl is not None:
                    assert np.isfinite(lvl)
    assert n_sig >= 0
