"""_stale_stop_reason (2026-11-04): skip an entry whose live price has already
used up most of the planned stop distance -- the DOGE 11/4 short filled
above its own stop and was stopped out 1.5s later."""
import importlib

live_executor = importlib.import_module("30_live_executor")
reason = live_executor._stale_stop_reason


def test_doge_1104_short_filled_through_its_stop_is_skipped():
    # plan anchor 0.07425, sl1 0.07741, price actually sent ~0.07778
    assert reason(False, 0.07778, 0.07425, 0.07741) is not None


def test_short_with_most_of_its_stop_left_passes():
    assert reason(False, 0.0750, 0.07425, 0.07741) is None


def test_long_mirror():
    assert reason(True, 95.0, 100.0, 94.0) is not None     # 1% left of a planned 6%
    assert reason(True, 99.0, 100.0, 94.0) is None         # ~5% left of 6%


def test_exactly_half_left_passes_just_under_half_skips():
    # planned 4% stop; half = 2% left at the live price
    assert reason(True, 100.0, 100.0, 96.0) is None
    assert reason(True, 97.9, 100.0, 96.0) is not None


def test_missing_inputs_never_block():
    assert reason(True, 100.0, 100.0, None) is None
    assert reason(False, None, 100.0, 104.0) is None
