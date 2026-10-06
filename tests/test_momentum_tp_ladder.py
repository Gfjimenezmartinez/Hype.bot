"""
Momentum two-leg quantile TP ladder (2026-10-06): momentum used to exit
100% at one target (or, with the trailing stop off, only at a far 30xcv
backstop). Now tp1/tp2 = MOMENTUM_TP_QUANTILES of the coin's own 8h
favorable-move distribution, half the position each.
"""
import importlib

import numpy as np
import pandas as pd
import pytest

live_executor = importlib.import_module("30_live_executor")


def _bars(n=1200, step=0.001):
    # gentle zig-zag uptrend so favorable moves are well-defined
    c = 100 * np.cumprod(1 + np.where(np.arange(n) % 2, step, -step * 0.5))
    return pd.DataFrame({"close": c, "high": c * 1.002, "low": c * 0.998})


def test_ladder_uses_quantiles_and_is_ordered(monkeypatch):
    monkeypatch.setattr(live_executor, "fetch_intraday", lambda *a, **k: _bars())
    tp1, tp2 = live_executor._momentum_quantile_tp_ladder("X", "LONG", 100.0, 99.0)
    assert 100.0 < tp1 < tp2
    assert (tp1, tp2) != (101.0, 102.0)   # quantile-driven, not the 1R/2R fallback


def test_short_ladder_points_down(monkeypatch):
    monkeypatch.setattr(live_executor, "fetch_intraday", lambda *a, **k: _bars(step=-0.001))
    tp1, tp2 = live_executor._momentum_quantile_tp_ladder("X", "SHORT", 100.0, 101.0)
    assert tp2 < tp1 < 100.0


def test_targets_closer_than_min_r_fall_back_to_1r_2r(monkeypatch):
    monkeypatch.setattr(live_executor, "fetch_intraday", lambda *a, **k: _bars(step=1e-6))
    # stop is 10% away -> tiny quantile moves are < 0.5R -> fallback
    assert live_executor._momentum_quantile_tp_ladder("X", "LONG", 100.0, 90.0) == \
        pytest.approx((110.0, 120.0))


def test_data_failure_falls_back(monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("api down")
    monkeypatch.setattr(live_executor, "fetch_intraday", boom)
    assert live_executor._momentum_quantile_tp_ladder("X", "SHORT", 100.0, 102.0) == \
        pytest.approx((98.0, 96.0))


class _FillBroker:
    def __init__(self):
        self.tp_calls = []

    def get_open_positions(self):
        return {"ETH": {"szi": -1.0}}

    def get_open_orders(self):
        return []

    def take_profit(self, coin, is_buy, sz, px):
        self.tp_calls.append((sz, px))
        return {"response": {"data": {"statuses": [{"resting": {"oid": len(self.tp_calls)}}]}}}


def _row(**kw):
    base = {"mode": "LIVE", "status": "PENDING", "closed": False, "ticker": "ETH", "coin": "ETH",
            "timestamp": live_executor._utc_now_naive().isoformat(), "direction": "SHORT",
            "entry_price": 2700.0, "size": 1.0, "tp1": 2680.0, "strategy": "momentum"}
    base.update(kw)
    return base


def test_filled_momentum_row_with_ladder_gets_two_tp_legs(monkeypatch, tmp_path):
    monkeypatch.setattr(live_executor, "LOG_PATH", str(tmp_path / "log.csv"))
    pd.DataFrame([_row(tp2=2650.0, tp1_sz=0.5, tp2_sz=0.5)]).to_csv(live_executor.LOG_PATH, index=False)
    broker = _FillBroker()
    live_executor.reconcile_pending_entries(broker, open_positions={"ETH": {"szi": -1.0}},
                                            resting_coins=set(), live=True)
    assert broker.tp_calls == [(0.5, 2680.0), (0.5, 2650.0)]


def test_legacy_single_leg_momentum_row_still_full_size(monkeypatch, tmp_path):
    monkeypatch.setattr(live_executor, "LOG_PATH", str(tmp_path / "log.csv"))
    pd.DataFrame([_row()]).to_csv(live_executor.LOG_PATH, index=False)
    broker = _FillBroker()
    live_executor.reconcile_pending_entries(broker, open_positions={"ETH": {"szi": -1.0}},
                                            resting_coins=set(), live=True)
    assert broker.tp_calls == [(1.0, 2680.0)]


class _TrancheBroker:
    def __init__(self, resting):
        self.resting, self.stops = resting, []

    def get_open_positions(self):
        return {"ETH": {"szi": -1.4353, "entry_px": 2704.0}}

    def get_open_orders(self):
        return [{"coin": "ETH", "oid": o} for o in self.resting]

    def stop_loss(self, *a, **k):
        self.stops.append(a)
        return {"status": "ok", "response": {"data": {"statuses": [{"resting": {"oid": 5}}]}}}


def test_manual_add_while_tranche2_resting_is_not_finalized(monkeypatch, tmp_path):
    # 2026-10-06, live ETH: a manual 1.38 add was taken as "tranche 2 filled".
    monkeypatch.setattr(live_executor, "LOG_PATH", str(tmp_path / "log.csv"))
    monkeypatch.setattr(live_executor, "send_alert", lambda *a, **k: None)
    pd.DataFrame([{"mode": "LIVE", "status": "SL_ONLY", "closed": False, "ticker": "ETH", "coin": "ETH",
                   "timestamp": "2026-10-06T16:11:16", "direction": "SHORT", "entry_price": 2703.2,
                   "size": 0.0531, "sl1": 2785.0, "tp1": 2680.0, "tp2": 2650.0,
                   "tranche2_status": "RESTING", "tranche2_oid": 566898135855.0,
                   "tranche2_trigger_px": 2725.5, "strategy": "momentum"}]).to_csv(live_executor.LOG_PATH, index=False)
    broker = _TrancheBroker(resting=[566898135855])
    log_df, finalized = live_executor.reconcile_tranches(broker, live=True)
    assert finalized == [] and broker.stops == []
    row = log_df.iloc[0]
    assert row["tranche2_status"] == "RESTING" and "NOT the bot's" in row["detail"]
