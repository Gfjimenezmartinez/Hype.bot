"""
reconcile_live_orders must cancel a still-RESTING tranche-2 add once its
position is flat (2026-10-06, live kBONK: the non-reduce-only add outlived
the position and could have opened a fresh, stop-less short).
"""
import importlib

import pandas as pd

live_executor = importlib.import_module("30_live_executor")


class _Broker:
    def __init__(self):
        self.cancelled = []

    def get_open_positions(self):
        return {}

    def get_open_orders(self):
        return []

    def get_fills_since(self, coin, since_ms):
        return [{"dir": "Close Short", "closedPnl": "0.43", "sz": "100", "px": "0.00376",
                 "time": since_ms + 60_000, "startPosition": "-100", "side": "B"}]

    def cancel_order(self, coin, oid):
        self.cancelled.append((coin, oid))


def test_resting_tranche2_cancelled_when_position_closes(tmp_path, monkeypatch):
    log_path = str(tmp_path / "orders_log.csv")
    monkeypatch.setattr(live_executor, "LOG_PATH", log_path)
    monkeypatch.setattr(live_executor, "fetch_intraday", lambda *a, **k: None)
    pd.DataFrame([{"timestamp": "2026-10-06T01:24:16", "mode": "LIVE", "ticker": "KBONK",
                   "coin": "kBONK", "direction": "SHORT", "entry_price": 0.003795, "size": 100.0,
                   "status": "PLACED", "closed": False, "strategy": "meanrevert",
                   "tranche2_status": "RESTING", "tranche2_oid": 566389913393}]).to_csv(log_path, index=False)
    broker = _Broker()
    live_executor.reconcile_live_orders(broker)
    assert broker.cancelled == [("kBONK", 566389913393)]
    row = pd.read_csv(log_path).iloc[0]
    assert bool(row["closed"]) and row["tranche2_status"] == "CANCELLED"
