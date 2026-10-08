"""
check_stop_coverage_gaps auto-covers a partially protected position with an
extra reduce-only stop at the existing trigger (2026-10-07, live XLM: a
manual 407 add on a 245-covered short rode with no stop).
"""
import importlib

import pytest

live_executor = importlib.import_module("30_live_executor")


class _Broker:
    def __init__(self):
        self.stops = []

    def round_size(self, coin, sz):
        return round(sz, 0)

    def stop_loss(self, coin, closing_is_buy, sz, trigger_px):
        self.stops.append((coin, closing_is_buy, sz, trigger_px))
        return {"status": "ok", "response": {"data": {"statuses": [{"resting": {"oid": 1}}]}}}


@pytest.fixture(autouse=True)
def _isolate(tmp_path, monkeypatch):
    monkeypatch.setattr(live_executor, "STOP_COVERAGE_ALERT_STATE_PATH", str(tmp_path / "s.json"))
    monkeypatch.setattr(live_executor, "send_alert", lambda *a, **k: None)


def _stop(coin, sz, trig):
    return {"coin": coin, "sz": str(sz), "orderType": "Stop Market", "reduceOnly": True, "triggerPx": str(trig)}


def test_short_gap_gets_buy_stop_at_existing_trigger():
    b = _Broker()
    live_executor.check_stop_coverage_gaps({"XLM": {"szi": -652.0}}, [_stop("XLM", 245, 0.2161)],
                                           live=True, broker=b)
    assert b.stops == [("XLM", True, 407.0, 0.2161)]


def test_long_gap_gets_sell_stop_at_most_protective_trigger():
    b = _Broker()
    live_executor.check_stop_coverage_gaps({"ETH": {"szi": 3.0}},
                                           [_stop("ETH", 1, 2500.0), _stop("ETH", 1, 2550.0)],
                                           live=True, broker=b)
    assert b.stops == [("ETH", False, 1.0, 2550.0)]


def test_fully_covered_or_no_stop_places_nothing():
    b = _Broker()
    live_executor.check_stop_coverage_gaps({"FET": {"szi": -238.0}}, [_stop("FET", 238, 0.2548)],
                                           live=True, broker=b)
    live_executor.check_stop_coverage_gaps({"SOL": {"szi": 5.0}}, [], live=True, broker=b)   # adopt path's job
    assert b.stops == []


def test_dry_run_never_places():
    b = _Broker()
    live_executor.check_stop_coverage_gaps({"XLM": {"szi": -652.0}}, [_stop("XLM", 245, 0.2161)],
                                           live=False, broker=b)
    assert b.stops == []
