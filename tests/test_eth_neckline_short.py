"""check_trigger() for the one-off ETH neckline-retest short."""
import numpy as np
import pandas as pd

import eth_neckline_short as m

SINCE = pd.Timestamp("2026-10-29")


def _bars(closes, highs=None):
    idx = pd.date_range(SINCE, periods=len(closes), freq="h")
    c = np.asarray(closes, float)
    h = np.asarray(highs, float) if highs is not None else c + 5
    return pd.DataFrame({"h": h, "l": c - 5, "c": c}, index=idx)


def test_highs_before_the_breakdown_are_not_a_retest():
    b = _bars([2350, 2340, 2250, 2245], highs=[2360, 2350, 2300, 2255])
    assert m.check_trigger(b, SINCE, 2245)[0] == "WAIT"


def test_waits_without_a_retest():
    assert m.check_trigger(_bars([2250, 2260, 2270]), SINCE, 2270)[0] == "WAIT"


def test_fires_after_retest_then_close_back_below():
    b = _bars([2250, 2300, 2315, 2290], highs=[2260, 2310, 2335, 2318])
    assert m.check_trigger(b, SINCE, 2292)[0] == "FIRE"


def test_waits_while_still_holding_at_the_neckline():
    b = _bars([2250, 2315, 2318], highs=[2260, 2335, 2330])
    assert m.check_trigger(b, SINCE, 2318)[0] == "WAIT"


def test_two_closes_above_zone_invalidate_for_good():
    b = _bars([2250, 2370, 2375, 2290], highs=[2260, 2380, 2380, 2300])
    assert m.check_trigger(b, SINCE, 2290)[0] == "INVALID"


def test_one_close_above_is_just_a_wick_not_a_reclaim():
    b = _bars([2250, 2370, 2300], highs=[2260, 2380, 2340])
    assert m.check_trigger(b, SINCE, 2300)[0] == "FIRE"


def test_refuses_to_chase_far_below_the_zone():
    b = _bars([2250, 2315, 2200], highs=[2260, 2330, 2310])
    assert m.check_trigger(b, SINCE, 2200)[0] == "MISSED"
