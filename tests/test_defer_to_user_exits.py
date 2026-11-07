"""
defer_to_user_exits (2026-11-06, user rule): a manual add on a bot-opened
position stays protected, but at the USER's own SL/TP when they set one --
the bot's own stops/TPs on that coin are replaced, never stacked.
"""
import importlib

import pandas as pd
import pytest

import manual_trade_guard as g

live_executor = importlib.import_module("30_live_executor")


class _Broker:
    def __init__(self, fail_stop=False):
        self.stops, self.cancels, self.fail_stop = [], [], fail_stop

    def round_size(self, coin, sz):
        return round(sz, 5)

    def stop_loss(self, coin, closing_is_buy, sz, trigger_px):
        if self.fail_stop:
            raise RuntimeError("rejected")
        self.stops.append((coin, closing_is_buy, sz, trigger_px))
        return {"status": "ok", "response": {"data": {"statuses": [{"resting": {"oid": 900}}]}}}

    def cancel_order(self, coin, oid):
        self.cancels.append((coin, oid))


@pytest.fixture(autouse=True)
def _isolate(tmp_path, monkeypatch):
    monkeypatch.setattr(live_executor, "STOP_COVERAGE_ALERT_STATE_PATH", str(tmp_path / "s.json"))
    monkeypatch.setattr(live_executor, "send_alert", lambda *a, **k: None)


def _o(oid, kind, trig, sz="0.1", pos_tpsl=False):
    return {"coin": "BTC", "oid": oid, "sz": sz, "orderType": kind, "reduceOnly": True,
            "isTrigger": True, "triggerPx": str(trig), "isPositionTpsl": pos_tpsl}


def _log():
    return pd.DataFrame([{"mode": "LIVE", "status": "PLACED", "closed": False, "coin": "BTC",
                          "timestamp": "2026-11-06T00:41:00", "origin": "bot_entry", "sl1": 78398.0,
                          "sl_oid": 1, "tp1_oid": 2, "tp2_oid": 3, "tranche2_oid": None}])


SHORT = {"BTC": {"szi": -0.5}}


def test_bot_position_with_user_exits_is_detected_but_not_hands_off():
    orders = [_o(1, "Stop Market", 78398), _o(10, "Stop Market", 76420, sz="0.0", pos_tpsl=True)]
    assert set(g.bot_positions_with_user_exits(_log(), SHORT, orders)) == {"BTC"}
    assert g.hands_off_coins(_log(), SHORT, orders) == set()


def test_bot_position_without_user_exits_is_not_detected():
    assert g.bot_positions_with_user_exits(_log(), SHORT, [_o(1, "Stop Market", 78398)]) == {}


def test_user_position_stop_replaces_bot_stop_and_tp():
    b = _Broker()
    user = [_o(10, "Stop Market", 76420, sz="0.0", pos_tpsl=True),
            _o(11, "Take Profit Market", 74800, sz="0.0", pos_tpsl=True)]
    orders = [_o(1, "Stop Market", 78398), _o(2, "Take Profit Market", 75096)] + user
    assert live_executor.defer_to_user_exits(b, {"BTC": user}, SHORT, orders, live=True)
    assert b.stops == []                      # position-panel stop already covers it all
    assert sorted(b.cancels) == [("BTC", 1), ("BTC", 2)]


def test_undersized_user_stop_is_topped_up_at_user_trigger_before_cancel():
    # Bot entry 0.1 with its stop; user added 0.4 and put a 0.4 stop on the add only.
    b = _Broker()
    user = [_o(10, "Stop Market", 76420, sz="0.4")]
    orders = [_o(1, "Stop Market", 78398, sz="0.1")] + user
    live_executor.defer_to_user_exits(b, {"BTC": user}, SHORT, orders, live=True)
    assert b.stops == [("BTC", True, 0.1, 76420.0)]   # closing a short = buy, at YOUR price
    assert b.cancels == [("BTC", 1)]
    assert 900 in live_executor._stop_coverage_patch_oids()   # top-up is a bot order, not "yours"


def test_failed_top_up_keeps_bot_stop():
    b = _Broker(fail_stop=True)
    user = [_o(10, "Stop Market", 76420, sz="0.4")]
    orders = [_o(1, "Stop Market", 78398, sz="0.1")] + user
    live_executor.defer_to_user_exits(b, {"BTC": user}, SHORT, orders, live=True)
    assert b.cancels == []


def test_existing_top_up_at_user_trigger_is_kept_not_duplicated():
    b = _Broker()
    user = [_o(10, "Stop Market", 76420, sz="0.4")]
    orders = [_o(900, "Stop Market", 76420, sz="0.1")] + user
    assert not live_executor.defer_to_user_exits(b, {"BTC": user}, SHORT, orders, live=True)
    assert b.stops == [] and b.cancels == []


def test_user_tp_only_keeps_bot_stop_cancels_bot_tp():
    b = _Broker()
    user = [_o(11, "Take Profit Market", 74800, sz="0.0", pos_tpsl=True)]
    orders = [_o(1, "Stop Market", 78398), _o(2, "Take Profit Market", 75096)] + user
    live_executor.defer_to_user_exits(b, {"BTC": user}, SHORT, orders, live=True)
    assert b.cancels == [("BTC", 2)]


def test_dry_run_changes_nothing():
    b = _Broker()
    user = [_o(10, "Stop Market", 76420, sz="0.4")]
    orders = [_o(1, "Stop Market", 78398, sz="0.1")] + user
    assert not live_executor.defer_to_user_exits(b, {"BTC": user}, SHORT, orders, live=False)
    assert b.stops == [] and b.cancels == []
