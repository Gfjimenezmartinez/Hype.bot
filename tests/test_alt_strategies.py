"""
Alternative strategies (63-67 + alt_strategy_report), 2026-10-20 -- shadow
only. Pure signal logic, router dedupe/throttle/isolation, and the grader,
all on synthetic data (no network).
"""
import importlib
import json
import sys
import types

import numpy as np
import pandas as pd

carry = importlib.import_module("63_funding_carry")
pairs = importlib.import_module("64_pairs_stat_arb")
vbo = importlib.import_module("65_vol_breakout")
lst = importlib.import_module("66_lst_arb")
router = importlib.import_module("67_alt_strategy_router")
report = importlib.import_module("alt_strategy_report")

HOURLY = 1 / (24 * 365)


# --- 63 funding carry -------------------------------------------------------

def _perp(apy):
    return {"funding": str(apy * HOURLY), "markPx": "100.0"}


SPOT = {"pair_id": "@1", "mid": 99.9, "day_vlm": 5e6, "base": "UZEC", "quote": "USDC"}


def test_carry_fires_when_funding_is_persistently_high():
    sig = carry.evaluate("ZEC", _perp(0.30), SPOT, np.full(24, 0.25 * HOURLY))
    assert sig and sig["direction"] == "LONG_SPOT_SHORT_PERP"
    assert sig["breakeven_h"] < carry.MAX_BREAKEVEN_HOURS


def test_carry_rejects_funding_too_low_to_repay_costs_in_a_week():
    assert carry.evaluate("ZEC", _perp(0.155), SPOT, np.full(24, 0.155 * HOURLY)) is None


def test_carry_rejects_a_one_hour_spike():
    # 10/20 live ZEC: 28.7% APY now, 11.4% over 24h -- a spike, not carry
    assert carry.evaluate("ZEC", _perp(0.287), SPOT, np.full(24, 0.114 * HOURLY)) is None


def test_carry_blocked_in_crisis_regime():
    assert carry.evaluate("ZEC", _perp(0.30), SPOT, np.full(24, 0.30 * HOURLY), regime_id=2) is None


def test_spot_twins_maps_unit_prefix_and_filters_thin_books():
    perps = {"ZEC": {}, "BTC": {}, "PURR": {}}
    spots = [{"base": "UZEC", "quote": "USDC", "mid": 1.0, "day_vlm": 5e6, "pair_id": "@272"},
             {"base": "UBTC", "quote": "USDC", "mid": 1.0, "day_vlm": 1e3, "pair_id": "@142"},
             {"base": "PURR", "quote": "USDC", "mid": 1.0, "day_vlm": 2e6, "pair_id": "PURR/USDC"}]
    assert set(carry.spot_twins(perps, spots)) == {"ZEC", "PURR"}


# --- 64 pairs ---------------------------------------------------------------

def _coint_pair(n=900, beta=0.8, seed=1):
    rng = np.random.default_rng(seed)
    logB = np.cumsum(rng.normal(0, 0.01, n)) + 10
    noise = np.zeros(n)
    for t in range(1, n):
        noise[t] = 0.9 * noise[t - 1] + rng.normal(0, 0.002)
    return 0.5 + beta * logB + noise, logB


def test_kalman_recovers_hedge_ratio():
    logA, logB = _coint_pair()
    beta, _, _ = pairs.kalman_hedge(logA, logB)
    assert abs(beta[-1] - 0.8) < 0.15


def test_spread_signal_fires_long_when_A_drops_far_below():
    logA, logB = _coint_pair()
    logA = logA.copy()
    logA[-1] -= 0.02
    sig = pairs.evaluate_spread("A", "B", logA, logB, rets_corr=0.9)
    assert sig and sig["direction"] == "LONG_SPREAD"
    assert sig["legs"][0]["side"] == "BUY" and sig["legs"][1]["side"] == "SELL"
    assert sig["sl"] < sig["entry"] < sig["tp"]


def test_spread_beyond_its_own_stop_is_skipped():
    logA, logB = _coint_pair()
    logA = logA.copy()
    logA[-1] -= 0.05
    assert pairs.evaluate_spread("A", "B", logA, logB, rets_corr=0.9) is None


def test_spread_signal_needs_correlated_regime():
    logA, logB = _coint_pair()
    logA = logA.copy()
    logA[-1] -= 0.05
    assert pairs.evaluate_spread("A", "B", logA, logB, rets_corr=0.5) is None


def test_relative_move_fades_the_outperformer():
    a = np.full(30, 100.0); b = np.full(30, 100.0)
    a[-1] = 103.0                                     # A +3% vs B flat over 24h
    sig = pairs.evaluate_relative_move("ETH", "BTC", a, b, rets_corr=0.9)
    assert sig["direction"] == "SHORT_SPREAD" and sig["legs"][0] == {"market": "ETH", "side": "SELL", "weight": 1.0}
    a[-1] = 101.0
    assert pairs.evaluate_relative_move("ETH", "BTC", a, b, rets_corr=0.9) is None


# --- 65 vol breakout --------------------------------------------------------

def _bars(n=48, lo=99.0, hi=101.0):
    idx = pd.date_range("2026-10-01", periods=n, freq="h")
    return pd.DataFrame({"o": 100.0, "h": hi, "l": lo, "c": 100.0}, index=idx)


def test_vbo_only_fires_in_squeeze():
    assert vbo.evaluate("X", _bars(), 0.003, pctile=0.5) is None
    sig = vbo.evaluate("X", _bars(), 0.003, pctile=0.05)
    assert sig["box_hi"] == 101.0 and sig["box_lo"] == 99.0 and sig["sl"] == 100.0
    assert sig["tp_long"] == 103.0 and sig["tp_short"] == 97.0
    # mu=0 barrier probability is pure geometry: 1/(1+2) at 2R
    assert abs(sig["p_tp_long"] - 1 / 3) < 0.02


# --- 66 LST arb -------------------------------------------------------------

def test_lst_discount_fires_premium_does_not():
    n = lst.DIST_BARS + lst.FAIR_BARS + 10
    rng = np.random.default_rng(0)
    ratio = 1.027 * (1 + rng.normal(0, 0.001, n))
    disc = ratio.copy(); disc[-1] = 1.027 * 0.97
    sig = lst.evaluate("KHYPE", disc, day_vlm=12_000)
    assert sig and sig["discount_pct"] < 0 and sig["tradeable"] is False
    prem = ratio.copy(); prem[-1] = 1.027 * 1.03
    assert lst.evaluate("KHYPE", prem, day_vlm=12_000) is None


# --- 67 router --------------------------------------------------------------

def test_router_dedupes_within_cooldown():
    state = {"last_run": 0, "last_logged": {}}
    sig = {"strategy": "pairs", "signal_type": "relative_move", "key": "ETH/BTC", "direction": "SHORT_SPREAD"}
    assert len(router.new_signals([dict(sig)], state, now=1_000_000)) == 1
    assert router.new_signals([dict(sig)], state, now=1_000_000 + 3600) == []
    assert len(router.new_signals([dict(sig)], state, now=1_000_000 + 13 * 3600)) == 1


def _fake_scanner(monkeypatch, name, fn):
    mod = types.ModuleType(name)
    mod.scan = fn
    monkeypatch.setitem(sys.modules, name, mod)


def test_router_logs_throttles_and_survives_a_failing_scanner(monkeypatch):
    _fake_scanner(monkeypatch, "fake_good", lambda: [{"strategy": "vol_breakout", "key": "BTC",
                                                      "direction": "OCO", "entry": 1.0, "box_hi": 2.0}])
    _fake_scanner(monkeypatch, "fake_bad", lambda: 1 / 0)
    monkeypatch.setattr(router, "SCANNERS", (("vol_breakout", "fake_good"), ("pairs", "fake_bad")))
    assert len(router.run_shadow_cycle()) == 1
    log = pd.read_csv(router.LOG_PATH)
    assert list(log.key) == ["BTC"] and json.loads(log.details[0])["box_hi"] == 2.0
    assert router.run_shadow_cycle() == []            # throttled: < 55 min since last run


def test_suite_never_touches_the_real_shadow_log():
    assert "tmp" in router.LOG_PATH.lower() or "pytest" in router.LOG_PATH.lower()


# --- grader -----------------------------------------------------------------

def test_grader_vbo_long_breakout_hits_tp(monkeypatch):
    idx = pd.date_range("2026-10-01", periods=10, freq="h")
    c = pd.DataFrame({"o": 100.0, "h": 100.5, "l": 99.5, "c": 100.0}, index=idx)
    c.iloc[2:, c.columns.get_loc("l")] = 100.6        # never back to the 100 midpoint SL
    c.iloc[2, c.columns.get_loc("h")] = 101.2         # triggers buy stop at 101
    c.iloc[4, c.columns.get_loc("h")] = 103.5         # TP 103
    monkeypatch.setattr(report.data, "candles", lambda *a, **k: c)
    d = {"box_hi": 101.0, "box_lo": 99.0, "sl": 100.0, "tp_long": 103.0, "tp_short": 97.0,
         "entry_valid_h": 5, "hold_h": 4}
    ret, outcome = report.grade_vol_breakout({"key": "X", "bar_time": "2026-10-01 00:00"}, d)
    assert outcome == "TP" and abs(ret - ((103 / 101 - 1) * 100 - 2 * report.FILL * 100)) < 1e-9


def test_grader_reads_levels_from_the_router_log_format(monkeypatch):
    # Regression (10/20): `sl` lives in its own log column, not in `details`.
    idx = pd.date_range("2026-10-01", periods=10, freq="h")
    c = pd.DataFrame({"o": 100.0, "h": 100.5, "l": 99.5, "c": 100.0}, index=idx)
    monkeypatch.setattr(report.data, "candles", lambda *a, **k: c)
    sig = {"strategy": "vol_breakout", "key": "X", "direction": "OCO", "entry": 100.0, "box_hi": 101.0,
           "box_lo": 99.0, "sl": 100.0, "tp_long": 103.0, "tp_short": 97.0, "entry_valid_h": 5,
           "hold_h": 4, "bar_time": "2026-10-01 00:00:00"}
    router._append([sig])
    g = report.grade(pd.read_csv(router.LOG_PATH))
    assert g.outcome.iloc[0] == "never_triggered"


def test_vbo_requires_density_compression_when_checked():
    assert vbo.evaluate("X", _bars(), 0.003, pctile=0.05, density={"compressed": False}) is None
    assert vbo.evaluate("X", _bars(), 0.003, pctile=0.05, density={}) is None        # failed lookup
    sig = vbo.evaluate("X", _bars(), 0.003, pctile=0.05,
                       density={"compressed": True, "price_zone_fraction_of_max": 0.8})
    assert sig and sig["density_fraction_of_max"] == 0.8


def test_spread_signal_gated_by_live_cointegration():
    logA, logB = _coint_pair()
    logA = logA.copy()
    logA[-1] -= 0.02
    assert pairs.evaluate_spread("A", "B", logA, logB, 0.9, coint_p=0.40) is None
    assert pairs.evaluate_spread("A", "B", logA, logB, 0.9, coint_p=0.01) is not None
    assert pairs.coint_pvalue(logA, logB) < 0.05                    # truly cointegrated synthetic pair
    rng = np.random.default_rng(3)
    walk_a, walk_b = np.cumsum(rng.normal(0, .01, 900)), np.cumsum(rng.normal(0, .01, 900))
    assert pairs.coint_pvalue(walk_a, walk_b) > 0.10               # two independent random walks
