"""
Re-protecting an already-TRACKED position that lost its live SL must never
widen its risk past the row's own recorded sl1 (2026-10-05, live GRASS
short: the fresh plan's %-distance re-applied to entry gave SL 0.77623 vs
the row's own 0.7474 -- ~50% more risk, and it stopped out there).
"""
import importlib

import pandas as pd
import pytest

live_executor = importlib.import_module("30_live_executor")


class _RecordingBroker:
    account_address = "0xMAIN"

    def __init__(self):
        self.stops = []

    def round_price(self, coin, px):
        return round(px, 5)

    def round_size(self, coin, sz):
        return round(sz, 1)

    def stop_loss(self, coin, closing_is_buy, sz, trigger_px):
        self.stops.append((coin, closing_is_buy, sz, trigger_px))
        return {"status": "ok", "response": {"data": {"statuses": [{"resting": {"oid": 111}}]}}}

    def take_profit(self, coin, closing_is_buy, sz, px):
        return {"status": "ok", "response": {"data": {"statuses": [{"resting": {"oid": 222}}]}}}


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setattr(live_executor, "SUITE_DIR", str(tmp_path))
    monkeypatch.setattr(live_executor, "LOG_PATH", str(tmp_path / "live_orders_log.csv"))
    monkeypatch.setattr(live_executor, "ADOPTION_CANDIDATE_STATE_PATH",
                        str(tmp_path / "main_adoption_candidates_state.json"))
    monkeypatch.setattr(live_executor, "send_alert", lambda *a, **kw: None)
    monkeypatch.setattr(live_executor, "_load_other_profile_owned_coins", lambda b, p: set())
    return tmp_path


def _seed_row(tmp_path, sl1):
    pd.DataFrame([{
        "timestamp": "2026-10-05T04:40:06", "mode": "LIVE", "ticker": "GRASS", "coin": "GRASS",
        "direction": "SHORT", "entry_price": 0.6898, "size": 44.9, "sl1": sl1,
        "tp1": 0.5881, "tp2": 0.6423, "status": "PLACED", "closed": False, "strategy": "meanrevert",
    }]).to_csv(tmp_path / "live_orders_log.csv", index=False)


def _run(broker, plan_sl1):
    # Plan whose SL %-distance (12.5%) is wider than the row's own (8.35%).
    plan = {"ticker": "GRASS", "direction": "SHORT", "entry": 1.0, "sl1": plan_sl1,
            "tp1": 0.85, "tp2": 0.93}
    positions = {"GRASS": {"side": "SHORT", "entry_px": 0.6898, "szi": -44.9,
                           "position_value": 31.0, "margin_used": 31.0}}
    return live_executor.adopt_unprotected_positions(
        broker, plan_by_coin_meanrevert={"GRASS": plan}, plan_by_coin_momentum={},
        open_positions=positions, open_orders=[], live=True, profile="main")


def test_reprotect_keeps_rows_tighter_sl(env):
    _seed_row(env, sl1=0.7474)
    broker = _RecordingBroker()
    adopted = _run(broker, plan_sl1=1.125)
    assert adopted and adopted[0]["action"] == "re-protected"
    assert broker.stops == [("GRASS", True, 44.9, 0.7474)]
    assert live_executor._load_log().iloc[-1]["sl1"] == pytest.approx(0.7474)


def test_reprotect_uses_plan_sl_when_it_is_tighter(env):
    _seed_row(env, sl1=0.80)
    broker = _RecordingBroker()
    _run(broker, plan_sl1=1.05)   # 0.6898 * 1.05 = 0.72429 < 0.80
    assert broker.stops[0][3] == pytest.approx(0.72429)


def test_resting_entry_order_is_not_protection(env):
    # 2026-10-06, live kBONK: a resting tranche-2 entry SELL (not reduce-only,
    # not a stop) made a stop-less tracked position look protected.
    _seed_row(env, sl1=0.7474)
    broker = _RecordingBroker()
    broker.get_frontend_open_orders = lambda: [
        {"coin": "GRASS", "sz": "44.9", "orderType": "Limit", "reduceOnly": False},
        {"coin": "GRASS", "sz": "22.4", "orderType": "Take Profit Market", "reduceOnly": True},
    ]
    plan = {"ticker": "GRASS", "direction": "SHORT", "entry": 1.0, "sl1": 1.125, "tp1": 0.85, "tp2": 0.93}
    positions = {"GRASS": {"side": "SHORT", "entry_px": 0.6898, "szi": -44.9,
                           "position_value": 31.0, "margin_used": 31.0}}
    adopted = live_executor.adopt_unprotected_positions(
        broker, plan_by_coin_meanrevert={"GRASS": plan}, plan_by_coin_momentum={},
        open_positions=positions, open_orders=[{"coin": "GRASS", "sz": "44.9", "reduceOnly": False}],
        live=True, profile="main")
    assert adopted and adopted[0]["action"] == "re-protected"
    assert broker.stops == [("GRASS", True, 44.9, 0.7474)]


def test_real_stop_still_counts_as_protection(env):
    _seed_row(env, sl1=0.7474)
    broker = _RecordingBroker()
    broker.get_frontend_open_orders = lambda: [
        {"coin": "GRASS", "sz": "44.9", "orderType": "Stop Market", "reduceOnly": True}]
    positions = {"GRASS": {"side": "SHORT", "entry_px": 0.6898, "szi": -44.9,
                           "position_value": 31.0, "margin_used": 31.0}}
    adopted = live_executor.adopt_unprotected_positions(
        broker, plan_by_coin_meanrevert={}, plan_by_coin_momentum={},
        open_positions=positions, open_orders=[], live=True, profile="main")
    assert adopted == [] and broker.stops == []


def test_reprotect_keeps_sl_only_while_tranche2_resting(env):
    # 2026-10-06, live kBONK: re-protection flipped SL_ONLY -> PLACED, so
    # reconcile_tranches() stopped watching the resting add and it was orphaned.
    pd.DataFrame([{
        "timestamp": "2026-10-06T01:24:16", "mode": "LIVE", "ticker": "GRASS", "coin": "GRASS",
        "direction": "SHORT", "entry_price": 0.6898, "size": 44.9, "sl1": 0.7474,
        "tp1": 0.5881, "tp2": 0.6423, "status": "SL_ONLY", "closed": False, "strategy": "meanrevert",
        "tranche2_status": "RESTING", "tranche2_oid": 999,
    }]).to_csv(env / "live_orders_log.csv", index=False)
    broker = _RecordingBroker()
    _run(broker, plan_sl1=1.125)
    row = live_executor._load_log().iloc[-1]
    assert row["status"] == "SL_ONLY" and row["tranche2_status"] == "RESTING"


def test_reprotect_skipped_when_position_closed_since_snapshot(env):
    # 2026-10-06, live SUPER: stale snapshot said open, it had already stopped out.
    _seed_row(env, sl1=0.7474)
    broker = _RecordingBroker()
    broker.get_open_positions = lambda: {}
    adopted = _run(broker, plan_sl1=1.125)
    assert broker.stops == [] and adopted == []
