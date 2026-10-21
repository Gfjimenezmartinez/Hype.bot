"""
Tranche 1's own TPs go on at fill time, not after tranche 2 resolves
(2026-10-20, live STRK 10/13: price ran through both TP levels with no TP
order resting, then tranche 2 filled near the top and the SL fired).
"""
import importlib

import pandas as pd

live_executor = importlib.import_module("30_live_executor")


def _ok(oid):
    return {"status": "ok", "response": {"data": {"statuses": [{"resting": {"oid": oid}}]}}}


class _Broker:
    def __init__(self, positions, open_orders=()):
        self.positions = positions
        self.open_orders = list(open_orders)
        self.tps, self.sls, self.cancelled = [], [], []
        self._next = 1000

    def get_open_positions(self):
        return self.positions

    def get_open_orders(self):
        return self.open_orders

    def take_profit(self, coin, is_buy, sz, px):
        self._next += 1
        self.tps.append((coin, sz, px, self._next))
        return _ok(self._next)

    def stop_loss(self, coin, is_buy, sz, px):
        self._next += 1
        self.sls.append((coin, sz, px))
        return _ok(self._next)

    def cancel_order(self, coin, oid):
        self.cancelled.append(int(oid))

    def round_size(self, coin, sz):
        return round(sz, 4)


def _row(**kw):
    base = {"timestamp": "2026-10-13T04:33:09", "mode": "LIVE", "ticker": "STRK", "coin": "STRK",
            "direction": "SHORT", "entry_price": 0.08685, "size": 1818.0, "sl1": 0.091192,
            "tp1": 0.086169, "tp2": 0.083627, "tp1_sz": 909.0, "tp2_sz": 909.0,
            "status": "PENDING", "closed": False, "strategy": "momentum",
            "tranche2_status": "RESTING", "tranche2_oid": 555, "tranche2_trigger_px": 0.0890,
            "sl_oid": 444}
    base.update(kw)
    return base


def _setup(tmp_path, monkeypatch, row):
    log_path = str(tmp_path / "orders_log.csv")
    monkeypatch.setattr(live_executor, "LOG_PATH", log_path)
    monkeypatch.setattr(live_executor, "send_alert", lambda *a, **k: None)
    pd.DataFrame([row]).to_csv(log_path, index=False)
    return log_path


def test_tranche1_fill_attaches_tps_while_tranche2_rests(tmp_path, monkeypatch):
    log_path = _setup(tmp_path, monkeypatch, _row())
    broker = _Broker({"STRK": {"szi": -1818.0}})
    live_executor.reconcile_pending_entries(broker, resting_coins={"STRK"})
    assert [(sz, px) for _, sz, px, _ in broker.tps] == [(909.0, 0.086169), (909.0, 0.083627)]
    row = pd.read_csv(log_path).iloc[0]
    assert row["status"] == "SL_ONLY" and row["tranche2_status"] == "RESTING"
    assert int(row["tp1_oid"]) == broker.tps[0][3] and int(row["tp2_oid"]) == broker.tps[1][3]


def test_tranche2_fill_replaces_tranche1_tps(tmp_path, monkeypatch):
    log_path = _setup(tmp_path, monkeypatch, _row(status="SL_ONLY", tp1_oid=901, tp2_oid=902))
    broker = _Broker({"STRK": {"szi": -3636.0}}, open_orders=[])   # tranche 2 gone from book = filled
    live_executor.reconcile_tranches(broker)
    assert len(broker.tps) == 2 and sum(sz for _, sz, _, _ in broker.tps) == 3636.0
    assert {901, 902, 444} <= set(broker.cancelled)
    row = pd.read_csv(log_path).iloc[0]
    assert row["status"] == "PLACED" and row["tranche2_status"] == "FILLED"


def test_tp_hit_before_tranche2_cancels_the_add(tmp_path, monkeypatch):
    log_path = _setup(tmp_path, monkeypatch, _row(status="SL_ONLY", tp1_oid=901, tp2_oid=902))
    broker = _Broker({"STRK": {"szi": -909.0}}, open_orders=[{"oid": 555, "coin": "STRK"}, {"oid": 902}])
    live_executor.reconcile_tranches(broker)
    assert broker.cancelled == [555] and broker.tps == []
    row = pd.read_csv(log_path).iloc[0]
    assert row["status"] == "PLACED" and row["tranche2_status"] == "CANCELLED"


def test_tranche2_expired_does_not_double_place_tps(tmp_path, monkeypatch):
    log_path = _setup(tmp_path, monkeypatch, _row(status="SL_ONLY", tp1_oid=901, tp2_oid=902))
    broker = _Broker({"STRK": {"szi": -1818.0}}, open_orders=[])
    live_executor.reconcile_tranches(broker)
    assert broker.tps == []
    assert pd.read_csv(log_path).iloc[0]["status"] == "PLACED"


def test_waiting_row_without_tps_gets_them_attached(tmp_path, monkeypatch):
    log_path = _setup(tmp_path, monkeypatch, _row(status="SL_ONLY"))
    broker = _Broker({"STRK": {"szi": -1818.0}}, open_orders=[{"oid": 555, "coin": "STRK"}])
    live_executor.reconcile_tranches(broker)
    assert len(broker.tps) == 2
    row = pd.read_csv(log_path).iloc[0]
    assert row["status"] == "SL_ONLY" and pd.notna(row["tp1_oid"])
