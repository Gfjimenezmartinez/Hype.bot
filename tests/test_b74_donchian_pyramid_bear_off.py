"""b74 (added 2026-11-29): b44 with no new entries in a BTC bear market."""
import numpy as np
import pandas as pd

from test_strategies import load


def daily(closes):
    c = np.asarray(closes, float)
    return pd.DataFrame({"o": c, "h": c, "l": c, "c": c, "v": 1.0},
                        index=pd.date_range("2026-01-01", periods=len(c), freq="D"))


def test_only_the_bear_gate_differs_from_b44():
    m, b44 = load("b74_donchian_pyramid_bear_off"), load("b44_donchian_pyramid")
    assert {k for k in m.CONFIG if m.CONFIG[k] != b44.CONFIG.get(k)} == {"bear_lookback_d", "bear_threshold"}
    assert m.signal.__code__.co_code == b44.signal.__code__.co_code


def test_bear_definition():
    m = load("b74_donchian_pyramid_bear_off")
    assert m.is_bear(daily([100] * 30 + [89.0]), m.CONFIG)          # -11% over 30 days
    assert not m.is_bear(daily([100] * 30 + [91.0]), m.CONFIG)      # -9%
    assert not m.is_bear(daily([100] * 10), m.CONFIG)                # too little history


def test_wrapper_blocks_emit_but_forwards_everything_else():
    m = load("b74_donchian_pyramid_bear_off")

    class Log:
        def __init__(self):
            self.lines = []

        def info(self, *a):
            self.lines.append(a)

    class Ctx:
        cfg, log, state, now = m.CONFIG, Log(), {}, "t"

        def emit(self, *a, **k):
            raise AssertionError("emit must not be called in a bear market")

        def books(self):
            return ["main", "shadow"]

    w = m._NoNewEntries(Ctx())
    assert w.emit("ETH", -1, 100.0, 105.0, 0.01) == (None, None)
    assert w.books() == ["main", "shadow"] and w.now == "t"
    assert "BEAR" in w.log.lines[0][0]
