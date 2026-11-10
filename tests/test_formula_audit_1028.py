"""
Regression tests for the 2026-10-28 formula audit:
  - stop caps: a stop built exactly AT the cap (p*(1-cap)) reads back as
    cap + 4e-17 for most prices and was vetoed (INIT daily_breakout at
    $0.2222, "implied stop 5.0% exceeds the 5.0% cap").
  - RSI with no down bars in the window returned NaN -> neutral 50 instead
    of 100.
  - add_causal_ensemble_features froze after max_refits, so the live row
    carried ~7-week-old regime/bayes/adaptive values.
"""
import importlib

import numpy as np
import pytest
import pandas as pd

live_executor = importlib.import_module("30_live_executor")
r23 = importlib.import_module("23_ml_alpha_model")
r27 = importlib.import_module("27_momentum_screener")


def _plan_at_cap(entry, cap, direction="LONG", signal_type="daily_breakout"):
    sl1 = entry * (1 - cap) if direction == "LONG" else entry * (1 + cap)
    return {"ticker": "INIT", "direction": direction, "entry": entry, "sl1": sl1,
            "conviction": 1.0, "signal_type": signal_type}


def test_momentum_stop_exactly_at_cap_passes_at_real_prices():
    cap = live_executor.MOMENTUM_BREAKOUT_MAX_STOP_PCT
    assert abs(0.2222 - 0.2222 * (1 - cap)) / 0.2222 > cap   # the float overshoot behind the bug
    for px in (0.2222, 0.2130, 1.63, 24.30, 2364.0, 81332.0):
        for d in ("LONG", "SHORT"):
            assert len(live_executor._apply_momentum_max_stop_veto([_plan_at_cap(px, cap, d)])) == 1, (px, d)


def test_momentum_stop_clearly_over_cap_still_vetoed():
    cap = live_executor.MOMENTUM_BREAKOUT_MAX_STOP_PCT
    assert live_executor._apply_momentum_max_stop_veto([_plan_at_cap(0.2222, cap + 0.001)]) == []


def test_meanrevert_stop_exactly_at_cap_passes():
    cap = live_executor.MEANREVERT_MAX_STOP_PCT
    for px in (0.2222, 0.08096, 598.83):
        pl = _plan_at_cap(px, cap, "SHORT", signal_type=None)
        assert len(live_executor._apply_meanrevert_max_stop_veto([pl])) == 1, px


def test_rsi_is_100_with_no_down_bars():
    close = pd.Series(np.linspace(1.0, 2.0, 40))
    assert r27.compute_rsi(close).iloc[-1] == 100.0
    assert r23._rsi(close).iloc[-1] == 100.0


def test_rsi_is_50_when_flat_and_nan_during_warmup():
    close = pd.Series([5.0] * 40)
    assert r27.compute_rsi(close).iloc[-1] == 50.0
    assert np.isnan(r27.compute_rsi(close).iloc[5])


def test_rsi_unchanged_for_normal_series():
    rng = np.random.default_rng(0)
    close = pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.01, 200))))
    delta = close.diff()
    g = delta.clip(lower=0).rolling(14).mean()
    l = (-delta.clip(upper=0)).rolling(14).mean()
    expected = 100 - 100 / (1 + g / l)
    pd.testing.assert_series_equal(r27.compute_rsi(close), expected, check_names=False)


def test_ensemble_features_refit_on_last_bar(monkeypatch):
    calls = []

    def fake_bayes(returns):
        calls.append(len(returns))
        return {"p_up": len(returns), "confidence": 0.5}

    monkeypatch.setattr(r23, "BAYES_AVAILABLE", True)
    monkeypatch.setattr(r23, "REGIME_AVAILABLE", False)
    monkeypatch.setattr(r23, "ADAPTIVE_AVAILABLE", False)
    monkeypatch.setattr(r23, "bayes_posterior", fake_bayes, raising=False)
    n = 400
    df = pd.DataFrame({"close": np.linspace(1, 2, n), "log_return": np.full(n, 0.001)})
    out = r23.add_causal_ensemble_features(df, min_history=120, refit_every=5, max_refits=40)
    # last row's feature comes from a window ending at the last bar, not bar 315
    assert out["bayes_p_up"].iloc[-1] == n
    # rows between the last capped checkpoint and the final bar keep the old cadence
    assert out["bayes_p_up"].iloc[-2] == 120 + 5 * 39 + 1


# ---- second pass (same day): fees, forming-bar vol_z, t-copula, tail direction ----
import risk_guards

r18 = importlib.import_module("18_copula_risk")


def _fill(t, d, sz, start, side, pnl=0.0, fee=0.1):
    return {"time": t, "dir": d, "sz": str(sz), "px": "1.0", "startPosition": str(start),
            "side": side, "closedPnl": str(pnl), "fee": str(fee)}


def test_fees_cover_open_and_close_fills_of_this_trade_only():
    fills = [_fill(1, "Open Long", 10, 0, "B", fee=0.05),
             _fill(2, "Close Long", 10, 10, "A", pnl=1.0, fee=0.07),
             _fill(3, "Open Long", 5, 0, "B", fee=0.5)]   # a later, separate trade
    closes = live_executor._close_fills_for_this_trade(fills)
    assert live_executor._fees_for_this_trade(fills, closes) == pytest.approx(0.12)


def test_net_pnl_subtracts_fees_and_treats_missing_as_gross():
    df = pd.DataFrame({"realized_pnl": [1.0, 0.05, -1.0], "fees_paid": [0.2, 0.1, np.nan]})
    assert list(risk_guards.net_pnl(df)) == pytest.approx([0.8, -0.05, -1.0])


def test_track_record_counts_gross_win_net_loss_as_loss():
    df = pd.DataFrame({"mode": ["LIVE"], "closed": [True], "realized_pnl": [0.05],
                       "fees_paid": [0.10], "origin": ["bot_entry"]})
    bd = live_executor.compute_track_record_breakdown(df)
    assert bd["combined"]["n_wins"] == 0 and bd["combined"]["total_pnl"] == pytest.approx(-0.05)


def test_screener_vol_z_ignores_partial_forming_bar():
    n = 200
    close = pd.Series(np.linspace(1, 1.1, n))
    vol = pd.Series(np.r_[np.random.default_rng(1).normal(100, 5, n - 2), 400.0, 30.0])  # spike, then partial bar
    feat = r27.compute_features("X", pd.DataFrame({"close": close, "volume": vol}), {"info": {}})
    assert feat["vol_z"] > 3   # judged on the closed 400 bar, not the forming 30


def test_t_copula_prefers_low_nu_for_heavy_tailed_dependence():
    rng = np.random.default_rng(0)
    nu_true, T = 4, 1500
    z = rng.multivariate_normal([0, 0], [[1, 0.6], [0.6, 1]], T)
    x = z / np.sqrt(rng.chisquare(nu_true, T) / nu_true)[:, None]   # bivariate t, common mixing
    U = np.column_stack([pd.Series(c).rank().values / (T + 1) for c in x.T])
    _, nu_hat, _ = r18.fit_t_copula(U, max_nu=30)
    assert nu_hat <= 8

    g = rng.multivariate_normal([0, 0], [[1, 0.6], [0.6, 1]], T)   # Gaussian: no tail dependence
    Ug = np.column_stack([pd.Series(c).rank().values / (T + 1) for c in g.T])
    _, nu_g, _ = r18.fit_t_copula(Ug, max_nu=30)
    assert nu_g > nu_hat


def test_concentration_pairs_are_direction_aware():
    names = ["A", "B"]
    lower = np.array([[1.0, 0.1], [0.1, 1.0]])
    upper = np.array([[1.0, 0.4], [0.4, 1.0]])
    _, longs = r18.concentration_score([("A", "LONG", 50), ("B", "LONG", 50)], lower, names, upper)
    _, shorts = r18.concentration_score([("A", "SHORT", 50), ("B", "SHORT", 50)], lower, names, upper)
    _, hedge = r18.concentration_score([("A", "LONG", 50), ("B", "SHORT", 50)], upper, names, upper)
    assert longs == {} and shorts == {"A/B": 0.4} and hedge == {}


# ---- third pass: alt sizing/candle cache, KMeans scaling, backtest costs ----
import alt_executor
import alt_strategy_data

r15 = importlib.import_module("15_regime_detection")
r16 = importlib.import_module("16_backtesting")


def test_vbo_legs_each_risk_the_same_budget():
    sig = {"strategy": "vol_breakout", "key": "CRV", "box_hi": 0.3985, "box_lo": 0.36071,
           "sl": (0.3985 + 0.36071) / 2, "tp_long": 0.44, "tp_short": 0.32}
    legs, why = alt_executor.plan_package(sig, equity=1000.0, spot_usdc=0.0, mids={"CRV": 0.38})
    assert why is None
    long_leg, short_leg = legs
    risk_long = long_leg["notional"] * (0.3985 - sig["sl"]) / 0.3985
    risk_short = short_leg["notional"] * (sig["sl"] - 0.36071) / 0.36071
    assert risk_long == pytest.approx(risk_short)
    assert short_leg["notional"] < long_leg["notional"]


def test_candle_cache_refetches_after_a_new_bar_closes(tmp_path, monkeypatch):
    monkeypatch.setattr(alt_strategy_data, "CACHE_DIR", str(tmp_path))
    calls = []

    def fetch():
        calls.append(1)
        return len(calls)

    assert alt_strategy_data._cached("k", 3600, fetch) == 1
    assert alt_strategy_data._cached("k", 3600, fetch) == 1                       # fresh, same bar
    future = __import__("time").time() + 10
    assert alt_strategy_data._cached("k", 3600, fetch, not_before=future) == 2    # a bar closed since


def test_kmeans_regimes_do_not_depend_on_feature_units():
    # Raw scales (ret ~1e-3, vol ~3e-2, autocorr ~1e-1) used to decide which
    # feature the clusters split on; after standardizing, rescaling any one
    # feature must leave the regime labels unchanged.
    rng = np.random.default_rng(3)
    n = 200
    vol = np.r_[np.full(n, 0.01), np.full(n, 0.03), np.full(n, 0.08)] + rng.normal(0, 0.002, 3 * n)
    ret = np.r_[np.full(n, 0.002), np.full(n, 0.0), np.full(n, -0.004)] + rng.normal(0, 0.0005, 3 * n)
    ac = rng.normal(0, 0.15, 3 * n)
    f = np.column_stack([ret, vol, ac])
    base = r15._fit_manual(f, 3)[0]
    rescaled = r15._fit_manual(f * np.array([1000.0, 1.0, 0.01]), 3)[0]
    assert (base == rescaled).mean() > 0.99


def test_backtest_trade_pnl_includes_both_sides_fees_and_final_close():
    df = pd.DataFrame({"close": [100.0, 100.0, 100.0, 100.0]})
    equity, trades = r16.backtest(df, np.array([0, 1, 1, 1]), initial_cap=10_000, commission=0.001, slippage=0.0)
    assert len(trades) == 1                                    # forced final close is recorded
    notional = 10_000 * 0.95
    assert trades[0]["pnl"] == pytest.approx(-2 * 0.001 * notional, rel=1e-6)
    assert equity[-1] == pytest.approx(10_000 + trades[0]["pnl"])


# ---- fourth pass: ma_cross gets its formula-matched stop cap ----
def test_ma_cross_stop_inside_its_own_five_pct_formula_passes():
    for stop in (0.035, 0.05):
        pl = _plan_at_cap(0.3389, stop, "SHORT", signal_type="ma_cross")   # CRV-like
        assert len(live_executor._apply_momentum_max_stop_veto([pl])) == 1, stop


def test_plain_momentum_keeps_the_tighter_three_pct_cap():
    pl = _plan_at_cap(0.3389, 0.035, "SHORT", signal_type="structure_fade")
    assert live_executor._apply_momentum_max_stop_veto([pl]) == []


# ---- fifth pass (10/29): shadow-report attribution + funding windows ----
import er_shadow_report
import alt_strategy_report


def _hl_fill(t, oid, d, sz, start, side, pnl=0.0, fee=0.0):
    return {"tid": t, "time": t, "oid": oid, "coin": "X", "dir": d, "sz": str(sz),
            "startPosition": str(start), "side": side, "closedPnl": str(pnl), "fee": str(fee)}


def test_round_trips_split_a_flip_and_attribute_old_orders(monkeypatch, tmp_path):
    fills = [_hl_fill(1, 10, "Open Long", 5, 0, "B"),
             _hl_fill(2, 11, "Long > Short", 8, 5, "A", pnl=1.0),   # closes 5 long, opens 3 short
             _hl_fill(3, 12, "Close Short", 3, -3, "B", pnl=-0.5)]
    hist = [{"order": {"oid": 11, "tif": "Gtc"}}, {"order": {"oid": 12, "tif": "Gtc"}}]   # oid 10 aged out

    def post(body):
        return fills if body["type"] == "userFillsByTime" else hist
    monkeypatch.setattr(er_shadow_report, "_post", post)
    monkeypatch.setattr(er_shadow_report, "SUITE_DIR", str(tmp_path))
    pd.DataFrame({"timestamp": [pd.Timestamp(0, unit="ms").isoformat()], "coin": ["X"], "size": [5.0]}) \
        .to_csv(tmp_path / "live_orders_log.csv", index=False)
    t = er_shadow_report._round_trips("0x", 0)
    assert len(t) == 2
    assert list(t["net"]) == pytest.approx([1.0, -0.5])
    assert list(t["open_sz"]) == pytest.approx([5.0, 3.0])
    assert not t["manual"].iloc[0]          # unknown tif, but size matches the bot's logged entry

    (tmp_path / "live_orders_log.csv").write_text("timestamp,coin,size\n")
    assert er_shadow_report._round_trips("0x", 0)["manual"].iloc[0]   # no bot entry -> excluded, not bot


def test_funding_window_excludes_the_stamp_before_entry(monkeypatch):
    idx = pd.date_range("2026-10-01", periods=5, freq="h")
    monkeypatch.setattr(alt_strategy_report.data, "funding_history",
                        lambda coin, hours: pd.Series([1.0, 2.0, 4.0, 8.0, 16.0], index=idx))
    assert alt_strategy_report._funding_paid("X", idx[0], idx[2]) == 6.0


def test_kelly_drawdown_kill_switch_matches_the_drawdown_law():
    # quarter-Kelly, 5%: (1-D)^7 = 0.05 -> D = 1 - 0.05^(1/7)
    d = live_executor.kelly_drawdown_limit(0.25, 0.05)
    assert abs(d - 0.3480) < 1e-3
    assert abs((1 - d) ** (2 / 0.25 - 1) - 0.05) < 1e-12
    # half-Kelly tolerates a deeper drawdown; full Kelly: P(DD >= D) = 1 - D
    assert live_executor.kelly_drawdown_limit(0.5, 0.05) > d
    assert abs(live_executor.kelly_drawdown_limit(1.0, 0.05) - 0.95) < 1e-12
    # 2026-11-09: live switch is a flat 30%, deliberately tighter than the Kelly limit
    assert live_executor.OVERALL_DRAWDOWN_KILL_SWITCH_PCT == 0.30
    assert live_executor.OVERALL_DRAWDOWN_KILL_SWITCH_PCT < live_executor.kelly_drawdown_limit(
        live_executor.KELLY_FRACTION, live_executor.KILL_SWITCH_CONFIDENCE)
