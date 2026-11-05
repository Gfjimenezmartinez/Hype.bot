"""
69_peer_pairs (2026-10-29) -- shadow-only peer-pair divergence logger.
Synthetic data, no network.
"""
import importlib

import numpy as np
import pandas as pd

peer = importlib.import_module("69_peer_pairs")
router = importlib.import_module("67_alt_strategy_router")
report = importlib.import_module("alt_strategy_report")
alt_executor = importlib.import_module("alt_executor")


def _zs(z_tail, beta=1.0):
    z = np.r_[np.zeros(10), z_tail]
    idx = pd.date_range("2026-10-01", periods=len(z), freq="h")
    return pd.DataFrame({"r_a": 0.0, "r_b": 0.0, "beta": beta, "z": z, "sd": 0.02}, index=idx)


def test_wired_live_and_replaces_original_pairs():
    assert alt_executor.LIVE_ENABLED["peer_pairs"] and not alt_executor.LIVE_ENABLED["pairs"]
    assert not alt_executor.LIVE_ENABLED["vol_breakout"]
    assert alt_executor.CATASTROPHIC_STOP_PCT["peer_pairs"] == 0.08
    # conftest blanks router.SCANNERS for isolation, so check the source tuple
    src = open(router.__file__).read()
    assert '("peer_pairs", "69_peer_pairs")' in src


def _sig(mode="revert", z=-2.5, sd=0.02, beta=0.75):
    zs = _zs([-1.0, z], beta=beta).assign(sd=sd)
    return peer.evaluate("ETH", "SOL", zs, mode)


def test_signal_carries_stop_distance_for_sizing():
    rev, fol = _sig("revert"), _sig("follow")
    assert abs(rev["stop_dist"] - 1.5 * 0.02) < 1e-12        # |z| 2.5 -> 4.0 stop
    assert abs(fol["stop_dist"] - 2.5 * 0.02) < 1e-12        # |z| 2.5 -> back to 0
    assert rev["direction"] == "LONG_SPREAD" and fol["direction"] == "SHORT_SPREAD"


def test_executor_sizes_from_risk_over_stop_distance():
    legs, why = alt_executor.plan_package(_sig(), equity=1000, spot_usdc=0, mids={})
    a, b = legs
    assert a["market"] == "ETH" and a["is_buy"] and b["market"] == "SOL" and not b["is_buy"]
    assert abs(a["notional"] - min(5 / 0.03, 500 / 1.75)) < 1e-9
    assert abs(b["notional"] - a["notional"] * 0.75) < 1e-9
    legs, why = alt_executor.plan_package({**_sig(), "stop_dist": 0.0}, 1000, 0, {})
    assert legs is None


def test_exit_rules_flip_with_mode():
    assert "target" in peer.exit_reason("revert", -2.5, 0.1)
    assert "stop" in peer.exit_reason("revert", -2.5, -4.2)
    assert peer.exit_reason("revert", -2.5, -3.0) is None
    assert "stop" in peer.exit_reason("follow", -2.5, 0.1)
    assert "target" in peer.exit_reason("follow", -2.5, -4.2)


def test_executor_exit_uses_live_z_and_time_stop(monkeypatch):
    import time
    pkg = {"strategy": "peer_pairs", "signal_type": "revert", "key": "ETH/SOL", "opened_at": time.time(),
           "params": {"z": -2.5, "hold_h": 72}, "legs": []}
    monkeypatch.setattr(peer, "live_z", lambda a, b: 0.3)
    assert "target" in alt_executor._exit_reason(pkg, {}, time.time())
    monkeypatch.setattr(peer, "live_z", lambda a, b: -3.0)
    assert alt_executor._exit_reason(pkg, {}, time.time()) is None
    assert "72h" in alt_executor._exit_reason(pkg, {}, time.time() + 73 * 3600)
    monkeypatch.setattr(peer, "live_z", lambda a, b: 1 / 0)          # data failure: hold
    assert alt_executor._exit_reason(pkg, {}, time.time()) is None


def test_fresh_cross_revert_fades_and_follow_rides():
    zs = _zs([1.0, 2.3])                                  # A rich vs B, just crossed
    rev = peer.evaluate("ETH", "SOL", zs, "revert")
    fol = peer.evaluate("SOL", "AVAX", zs, "follow")
    assert rev["direction"] == "SHORT_SPREAD" and rev["legs"][0]["side"] == "SELL"
    assert fol["direction"] == "LONG_SPREAD" and fol["legs"][0]["side"] == "BUY"


def test_no_signal_without_fresh_cross_or_past_stop():
    assert peer.evaluate("A", "B", _zs([2.2, 2.3, 2.4, 2.5]), "revert") is None   # stale divergence
    assert peer.evaluate("A", "B", _zs([1.0, 4.5]), "revert") is None             # already past stop
    assert peer.evaluate("A", "B", _zs([1.0, 1.5]), "revert") is None             # never crossed
    assert peer.evaluate("A", "B", _zs([-2.5, 2.3]), "revert") is None            # sign flipped, no same-side cross


def test_cross_one_bar_back_still_counts():
    assert peer.evaluate("A", "B", _zs([1.0, 2.2, 2.6]), "revert") is not None


def test_zscores_have_no_lookahead():
    rng = np.random.default_rng(0)
    idx = pd.date_range("2026-01-01", periods=1100, freq="h")
    a = pd.Series(np.exp(np.cumsum(rng.normal(0, 0.01, 1100))), index=idx)
    b = pd.Series(np.exp(np.cumsum(rng.normal(0, 0.01, 1100))), index=idx)
    full = peer.zscores(a, b)
    cut = peer.zscores(a.iloc[:1000], b.iloc[:1000])
    pd.testing.assert_series_equal(full.z.iloc[:1000], cut.z, check_names=False)


def test_replay_exits_and_sign():
    zs = _zs([2.3, 1.5, -0.2], beta=1.0)
    zs.loc[zs.index[-2:], "r_a"] = [-0.01, -0.01]          # A falls back: spread reverts
    bar = str(zs.index[-3])
    g, out, held = peer.replay(zs, bar, sign=-1, beta=1.0)
    assert out == "z_cross_0" and held == 2 and abs(g - 0.01) < 1e-12   # 2% spread move / (1+beta)
    g, out, held = peer.replay(_zs([2.3, 3.0]), str(_zs([2.3, 3.0]).index[-2]), -1, 1.0)
    assert (g, out, held) == (None, "open", None)


def test_grader_nets_four_fills(monkeypatch):
    zs = _zs([2.3, 1.5, -0.2], beta=1.0)
    zs.loc[zs.index[-2:], "r_a"] = [-0.01, -0.01]
    monkeypatch.setattr(peer, "zscores", lambda *a: zs)
    monkeypatch.setattr(report.data, "candles", lambda *a, **k: pd.DataFrame({"c": [1.0]}))
    monkeypatch.setattr(report, "_funding_paid", lambda *a: 0.0)
    sig = {"key": "ETH/SOL", "direction": "SHORT_SPREAD", "bar_time": str(zs.index[-3])}
    ret, out = report.grade_peer_pairs(sig, {"beta": 1.0})
    assert out == "z_cross_0" and abs(ret - (1.0 - 4 * report.FILL * 100)) < 1e-9
