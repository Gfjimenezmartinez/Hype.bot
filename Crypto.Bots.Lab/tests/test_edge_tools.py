"""Validation toolkit + collector storage/aggregation (docs/EDGE_RESEARCH_PLAN.md)."""
import gzip
import json
import os
import time

import numpy as np
import pytest

from core import validation as v


def test_psr_symmetry_and_monotone():
    rng = np.random.default_rng(1)
    x = rng.normal(0.1, 1, 500)
    p = v.probabilistic_sharpe(x)
    assert 0.9 < p <= 1.0
    assert abs(v.probabilistic_sharpe(-x) - (1 - p)) < 0.05
    assert v.probabilistic_sharpe(x, sr_benchmark=0.5) < p


def test_expected_max_sharpe_grows_with_trials():
    a, b = v.expected_max_sharpe(10, 0.01), v.expected_max_sharpe(1000, 0.01)
    assert 0 < a < b
    assert v.expected_max_sharpe(1, 0.01) == 0.0


def test_deflated_sharpe_penalises_trials():
    rng = np.random.default_rng(2)
    x = rng.normal(0.08, 1, 400)
    assert v.deflated_sharpe(x, 100) < v.deflated_sharpe(x, 2) <= v.probabilistic_sharpe(x) + 1e-12


def test_purged_kfold_no_overlap_and_embargo():
    n = 100
    ts = np.arange(n, dtype=float)
    te = ts + 5                                   # each label spans 5 steps
    for train, test in v.purged_kfold(ts, te, k=5, embargo_frac=0.05):
        lo, hi = ts[test].min(), te[test].max()
        assert not np.any((te[train] >= lo) & (ts[train] <= hi))
        assert not np.any((ts[train] > hi) & (ts[train] <= hi + 0.05 * (te.max() - ts.min())))
        assert len(set(train) & set(test)) == 0


def test_benjamini_hochberg_known_case():
    p = [0.001, 0.008, 0.039, 0.041, 0.042, 0.06, 0.074, 0.205, 0.212, 0.216]
    keep = v.benjamini_hochberg(p, q=0.05)
    assert keep.tolist() == [True, True] + [False] * 8


def test_stationary_bootstrap_covers_mean():
    rng = np.random.default_rng(3)
    x = rng.normal(1.0, 1, 300)
    lo, hi = v.stationary_bootstrap(x, n_boot=400)
    assert lo < 1.0 < hi


def test_cluster_t_counts_clusters_once():
    vals = [1.0] * 50 + [-1.0] * 50 + [0.5, 0.7]
    cl = [0] * 50 + [1] * 50 + [2, 3]
    m, t, n = v.cluster_t(vals, cl)
    assert n == 4 and abs(m - np.mean([1, -1, 0.5, 0.7])) < 1e-12


@pytest.fixture
def collect_root(tmp_path, monkeypatch):
    monkeypatch.setenv("LAB_COLLECT_ROOT", str(tmp_path / "collect"))
    return tmp_path / "collect"


def test_stream_roundtrip_and_torn_member(collect_root):
    from collectors.store import Stream, read_stream
    s = Stream("demo", ["ts", "a", "b"], flush_s=9999)
    now = time.time()
    for i in range(5):
        s.add({"ts": now, "a": i, "b": "x", "junk": 1})
    s.flush()
    s.add({"ts": now, "a": 99})
    s.flush()
    df = read_stream("demo")
    assert df["a"].tolist() == [0, 1, 2, 3, 4, 99] and "junk" not in df.columns
    path = next((collect_root / "demo").iterdir())
    raw = gzip.compress(b"%f,7,y\n%f,8,z" % (now, now))
    with open(path, "ab") as f:
        f.write(raw[: len(raw) // 2])             # a member torn by a hard kill
    df2 = read_stream("demo")
    assert df2["a"].tolist()[:6] == [0, 1, 2, 3, 4, 99]


def test_census_snapshot_bins_and_coverage(collect_root, monkeypatch):
    from collectors import census as cmod
    monkeypatch.setattr(cmod.hl, "perp_ctx", lambda ttl_s=30: {"BTC": {"mark": 100.0, "oi": 1000.0}})
    c = cmod.Census()
    now = time.time()
    c.book = {"0xa": {"ntl": 0, "smart": True}, "0xb": {"ntl": 0, "smart": False}}
    c.states = {
        "0xa": (now, [{"coin": "BTC", "szi": 10.0, "ntl": 1000.0, "entry_px": 95, "liq_px": 99.5, "lev": 10}]),
        "0xb": (now, [{"coin": "BTC", "szi": -20.0, "ntl": 2000.0, "entry_px": 101, "liq_px": 101.5, "lev": 5}]),
        "0xc": (now - 7 * 3600, [{"coin": "BTC", "szi": 50.0, "ntl": 5000.0, "entry_px": 1, "liq_px": 90, "lev": 2}]),
    }
    agg = c.snapshot()
    g = agg["BTC"]
    assert g["L"] == 1000.0 and g["S"] == 2000.0          # the 7h-old state is excluded
    assert g["bins"] == {"L-2": 1000.0, "S6": 2000.0}      # -0.5% -> bin -2, +1.5% -> bin 6
    assert g["smart"] == 1000.0 and g["smart_n"] == 1
    from collectors.store import read_stream
    row = read_stream("census_coin").iloc[0]
    assert row["coverage"] == pytest.approx(3000 / (2 * 100_000))
    assert row["liqL_1"] == 1000 and row["liqS_1"] == 0 and row["liqS_2"] == 2000
    assert json.loads(row["liq_bins"]) == {"L-2": 1000, "S6": 2000}


def test_census_interval_prioritises_size():
    from collectors.census import target_interval
    assert target_interval(1e7) < target_interval(2e6) < target_interval(5e5) < target_interval(5e4) < target_interval(10)
    assert target_interval(0, smart=True) == target_interval(0)          # empty smart account: no priority
    assert target_interval(5e4, smart=True) == 1200


# ---------------- studies: the graders must find planted signal and reject noise ----------------
import sys as _sys
_sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "research", "edge"))


def test_meta_label_lift_finds_signal_not_noise():
    import meta_label as m
    rng = np.random.default_rng(0)
    n = 400
    t0 = np.arange(n) * 3600 * 10 ** 9
    t1 = t0 + 4 * 3600 * 10 ** 9
    ctx = rng.normal(size=n)
    R = np.where(rng.random(n) < 1 / (1 + np.exp(-2 * ctx)), 1.0, -1.0)
    assert m.cv_lift(np.c_[ctx, rng.normal(size=(n, 3))], (R > 0).astype(int), R, t0, t1) > 0.3
    assert abs(m.cv_lift(rng.normal(size=(n, 4)), (R > 0).astype(int), R, t0, t1)) < 0.15


def test_execution_fill_requires_trade_through_and_chases():
    import pandas as pd
    import execution_study as e
    t0 = pd.Timestamp("2026-11-27 10:00:30")
    idx = pd.date_range("2026-11-27 10:00", periods=20, freq="1min")
    # price touches 99.9 exactly (no fill at a 10bp limit for a LONG), never goes through
    bars = pd.DataFrame({"o": 100.0, "h": 100.2, "l": 99.9, "c": 100.1}, index=idx)
    sig = {"t0": t0, "P": 100.0, "side": 1, "net_ret": 0.01}
    r = e.simulate(sig, bars)[(10, 5)]
    assert r["filled"] is False
    taker = 0.0002 + e.TAKER
    chase = (100.1 * 1.0002 / 100 - 1) + e.TAKER
    assert r["chase"] == pytest.approx(taker - chase)
    assert r["skip"] == pytest.approx(-0.01)
    bars.iloc[3, bars.columns.get_loc("l")] = 99.8                    # trades through at minute 3
    r = e.simulate(sig, bars)[(10, 5)]
    assert r["filled"] is True and r["chase"] == pytest.approx(taker - (-0.001 + e.MAKER))
    # the minute containing the signal (10:00) must never count as a fill
    bars2 = pd.DataFrame({"o": 100.0, "h": 100.2, "l": 99.9, "c": 100.1}, index=idx)
    bars2.iloc[0, bars2.columns.get_loc("l")] = 99.0
    assert e.simulate(sig, bars2)[(10, 1)]["filled"] is False


def test_positioning_decile_spread_detects_planted_effect():
    import pandas as pd
    import positioning_study as ps
    rng = np.random.default_rng(1)
    t = pd.date_range("2026-11-01", periods=3000, freq="5min")
    rows = []
    for coin in ["A", "B", "C"]:
        z = rng.normal(size=len(t))
        rows.append(pd.DataFrame({"t": t, "coin": coin, "z_x": z, "fwd": -0.002 * z + rng.normal(0, 0.004, len(t))}))
    df = pd.concat(rows, ignore_index=True)
    r = ps.decile_spread(df, "z_x", "fwd")
    assert r["spread_bp"] < -20 and r["t"] < -5 and np.sign(r["h1_bp"]) == np.sign(r["h2_bp"]) == -1
    null = ps.decile_spread(df, "z_x", "fwd", shuffle_seed=3)
    assert abs(null["spread_bp"]) < abs(r["spread_bp"]) / 3


def test_census_states_survive_restart(collect_root):
    from collectors import census as cmod
    c = cmod.Census()
    now = time.time()
    c.book = {"0xa": {"ntl": 1e6, "last": now, "smart": False}, "0xb": {"ntl": 5e4, "last": now, "smart": False},
              "0xold": {"ntl": 2e6, "last": now, "smart": False}}
    c.states = {"0xa": (now, [{"coin": "BTC", "szi": 1.0, "ntl": 1e6, "entry_px": 1, "liq_px": 2, "lev": 3}]),
                "0xold": (now - 7 * 3600, [{"coin": "ETH", "szi": 1.0, "ntl": 2e6, "entry_px": 1, "liq_px": 2, "lev": 3}])}
    c.save()
    c2 = cmod.Census()
    assert set(c2.states) == {"0xa"}                       # the 7h-old state is dropped on load
    assert c2.book["0xa"]["last"] == pytest.approx(now)     # has a state: keeps its schedule
    assert c2.book["0xb"]["last"] == 0.0 and c2.book["0xold"]["last"] == 0.0   # no state: due at once
