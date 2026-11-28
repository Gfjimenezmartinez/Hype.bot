"""b29 (added 2026-11-27): Trader Mayne's Monday Range rules as pure functions."""
import numpy as np
import pandas as pd

from test_strategies import load

m = load("b29_mayne_monday_range")
CFG = m.CONFIG
RNG = (110.0, 100.0, 103.0, 105.0)          # Monday high, low, open (bottom half), mid


def bars(rows):
    """rows: (o, h, l, c) tuples -> 1h frame."""
    idx = pd.date_range("2026-11-24 00:00", periods=len(rows), freq="h", tz=m.NY)
    return pd.DataFrame(rows, columns=["o", "h", "l", "c"], index=idx)


def test_monday_range_uses_new_york_monday():
    idx = pd.date_range("2026-11-23 00:00", periods=48, freq="h", tz=m.NY)       # Mon + Tue, NY
    h1 = pd.DataFrame({"o": 100.0, "h": 101.0, "l": 99.0, "c": 100.0}, index=idx)
    h1.loc[idx[5], "h"] = 120.0                                                 # Monday high
    h1.loc[idx[30], "l"] = 50.0                                                 # Tuesday: not in range
    assert m.monday_range(h1, pd.Timestamp("2026-11-23 20:00", tz=m.NY)) is None   # Monday not done
    hi, lo, op, mid = m.monday_range(h1, pd.Timestamp("2026-11-24 12:00", tz=m.NY))
    assert (hi, lo, op, mid) == (120.0, 99.0, 100.0, 109.5)


def test_reclaim_long_and_short():
    # closes below the Monday low twice, then closes back inside -> long, stop at the sweep low
    after = bars([(104, 105, 102, 103), (103, 103, 98, 99), (99, 100, 97, 98.5), (98.5, 102, 98, 101)])
    assert m.signal(after, RNG, +1) == ("reclaim", 1, 97.0, 110.0)
    assert m.signal(after, RNG, -1) is None                                     # against the daily trend
    rng_hi = (110.0, 100.0, 107.0, 105.0)
    up = bars([(108, 109, 107, 108), (108, 112, 108, 111), (111, 113, 109, 109.5)])
    assert m.signal(up, rng_hi, -1) == ("reclaim", -1, 113.0, 100.0)


def test_open_sweep_needs_bottom_half_green_close_and_a_real_sweep():
    # from above the open (103), wick to 102 and close green back above -> long
    after = bars([(105, 106, 104, 105), (105, 105, 103.5, 104), (103.2, 104.5, 102, 103.8)])
    assert m.signal(after, RNG, +1) == ("open_sweep", 1, 102.0, 110.0)
    red = bars([(105, 106, 104, 105), (105, 105, 103.5, 104), (104.5, 104.5, 102, 104.0)])
    red.iloc[-1, red.columns.get_loc("o")] = 104.4                                # closes red -> no long
    assert m.signal(red, RNG, +1) is None
    top_half = (110.0, 100.0, 107.0, 105.0)                                       # open in the top half
    assert m.signal(after, top_half, +1) is None
    base = bars([(102, 102.5, 101, 102), (102, 102.8, 101.5, 102.5), (102.5, 104, 102, 103.8)])
    assert m.signal(base, RNG, +1) is None                                       # never came from above


def test_two_r_minimum_and_supertrend():
    assert m.qualifies(1, 101.0, 97.0, 110.0, CFG)                                # 9 / 4 = 2.25R
    assert not m.qualifies(1, 104.0, 97.0, 110.0, CFG)                            # 6 / 7 < 2R
    assert not m.qualifies(1, 101.0, 100.9, 110.0, CFG)                           # stop under 0.25%
    up = np.linspace(100, 200, 80)
    df = pd.DataFrame({"o": up, "h": up * 1.01, "l": up * 0.99, "c": up})
    assert m.supertrend_dir(df) == 1
    dn = up[::-1]
    df2 = pd.DataFrame({"o": dn, "h": dn * 1.01, "l": dn * 0.99, "c": dn})
    assert m.supertrend_dir(df2) == -1
