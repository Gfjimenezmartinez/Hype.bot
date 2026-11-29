"""b73 (added 2026-11-29): quiet-range breakout on 4h bars."""
import importlib.util
import os

import numpy as np
import pandas as pd
import pytest

from test_strategies import load

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def bars(n, seed=0, quiet_tail=0):
    rng = np.random.default_rng(seed)
    r = rng.normal(0, 0.01, n)
    if quiet_tail:
        r[-quiet_tail:] *= 0.2
    c = 100 * np.exp(np.cumsum(r))
    return pd.DataFrame({"o": c, "h": c * 1.002, "l": c * 0.998, "c": c, "v": 1.0},
                        index=pd.date_range("2025-01-01", periods=n, freq="4h"))


def test_quiet_rank_matches_the_research_definition():
    m = load("b73_quiet_breakout")
    spec = importlib.util.spec_from_file_location("vb", os.path.join(ROOT, "research", "volbreak", "vol_breakout.py"))
    V = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(V)
    d = bars(1300, seed=3)
    r = np.log(d["c"]).diff()
    rv = r.rolling(30).std()
    ref = rv.rolling(1080, min_periods=540).apply(lambda x: (x[:-1] < x[-1]).mean(), raw=True)
    got = m.quiet_rank(d["c"].values, 30, 1080, at=-2)
    assert got == pytest.approx(ref.iloc[-2], abs=1e-12)
    assert bool(V.quiet_flag(d["c"]).iloc[-2]) == (got <= 0.10)


def test_plan_fires_on_a_quiet_breakout_with_range_stop():
    m = load("b73_quiet_breakout")
    d = bars(1300, seed=1, quiet_tail=60)
    d.iloc[-1, d.columns.get_loc("c")] = d["h"].iloc[-31:-1].max() * 1.03     # break the range up
    p = m.plan(d, m.CONFIG)
    assert p["side"] == 1 and p["quiet"]
    lo = d["l"].iloc[-31:-1].min()
    assert p["stop_pct"] == pytest.approx(float(np.clip(d["c"].iloc[-1] / lo - 1, 0.01, 0.15)))
    flat = bars(1300, seed=1, quiet_tail=60)
    flat.iloc[-1, flat.columns.get_loc("c")] = flat["c"].iloc[-2]
    assert m.plan(flat, m.CONFIG) is None                                         # no breakout, no trade


def test_manage_moves_stop_to_entry_after_one_r():
    m = load("b73_quiet_breakout")

    class P:
        tag, side, entry_px, init_stop, stop, best_px = m.TAG, 1, 100.0, 90.0, 90.0, 111.0

    class Bk:
        def __init__(self):
            self.p, self.moved = P(), None

        def open_positions(self, tag=None):
            return [self.p]

        def set_stop(self, p, s):
            self.moved = s

    class Ctx:
        def __init__(self):
            self.bk = Bk()

        def books(self):
            return [self.bk]

    c = Ctx()
    m.manage(c)
    assert c.bk.moved == 100.0
    c2 = Ctx()
    c2.bk.p.best_px = 105.0                                                       # only +0.5R: unchanged
    m.manage(c2)
    assert c2.bk.moved is None
