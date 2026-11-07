"""
Manual trades (2026-11-03, user request): a manual position with the user's
own SL/TP is left as is; any manual position is closed at -50% ROE. Bot-
opened positions are untouched by both rules.
"""
import importlib

import pandas as pd
import pytest

import manual_trade_guard as g

live_executor = importlib.import_module("30_live_executor")


def _log(*rows):
    base = {"mode": "LIVE", "status": "PLACED", "closed": False, "timestamp": "2026-11-03T00:00:00",
            "origin": "bot_entry", "sl1": 1.0, "sl_oid": None, "tp1_oid": None, "tp2_oid": None}
    return pd.DataFrame([{**base, **r} for r in rows])


def _order(coin, oid, kind="Stop Market", reduce_only=True, trigger=True):
    return {"coin": coin, "oid": oid, "sz": "1", "orderType": kind, "reduceOnly": reduce_only,
            "isTrigger": trigger, "triggerPx": "1.0"}


def _pos(pnl, margin=100.0, szi=1.0):
    return {"szi": szi, "side": "LONG" if szi > 0 else "SHORT", "unrealized_pnl": pnl,
            "margin_used": margin, "entry_px": 1.0, "position_value": 1000.0}


# --- classification -------------------------------------------------------

def test_untracked_with_user_stop_is_hands_off():
    assert g.hands_off_coins(_log(), {"SOL": _pos(0)}, [_order("SOL", 7)]) == {"SOL"}


def test_user_tp_alone_counts():
    orders = [_order("SOL", 7, kind="Take Profit Market")]
    assert g.hands_off_coins(_log(), {"SOL": _pos(0)}, orders) == {"SOL"}


def test_ui_position_tpsl_with_zero_size_counts():
    # 2026-11-06 BTC: the UI's position-panel SL/TP rests with sz 0.
    orders = [{**_order("BTC", 7), "sz": "0.0", "isPositionTpsl": True},
              {**_order("BTC", 8, kind="Take Profit Market"), "sz": "0.0", "isPositionTpsl": True}]
    assert g.hands_off_coins(_log(), {"BTC": _pos(0)}, orders) == {"BTC"}


def test_zero_size_non_position_order_still_ignored():
    orders = [{**_order("BTC", 7), "sz": "0.0"}]
    assert g.hands_off_coins(_log(), {"BTC": _pos(0)}, orders) == set()


def test_plain_limit_add_is_not_an_sl_tp():
    orders = [_order("SOL", 7, kind="Limit", reduce_only=False, trigger=False)]
    assert g.hands_off_coins(_log(), {"SOL": _pos(0)}, orders) == set()


def test_bot_placed_stop_on_adopted_position_is_not_hands_off():
    log = _log({"coin": "SOL", "origin": "adopted", "sl1": 0.9, "sl_oid": 7})
    assert g.hands_off_coins(log, {"SOL": _pos(0)}, [_order("SOL", 7)]) == set()


def test_adopted_existing_row_records_the_users_stop():
    # adopt-existing path: sl1 None, sl_oid = the user's own stop
    log = _log({"coin": "SOL", "origin": "adopted", "sl1": None, "sl_oid": 7, "status": "SL_ONLY"})
    assert g.hands_off_coins(log, {"SOL": _pos(0)}, [_order("SOL", 7)]) == {"SOL"}


def test_bot_opened_position_never_manual_even_with_a_foreign_stop():
    log = _log({"coin": "ETH", "sl_oid": 1})
    assert g.manual_positions(log, {"ETH": _pos(-90)}) == {}
    assert g.hands_off_coins(log, {"ETH": _pos(0)}, [_order("ETH", 99)]) == set()


def test_auto_cover_patch_is_a_bot_order():
    assert g.hands_off_coins(_log(), {"SOL": _pos(0)}, [_order("SOL", 7)], extra_bot_oids={7}) == set()


def test_excluded_owners_skipped():
    assert g.manual_positions(_log(), {"SOL": _pos(-90)}, exclude_coins={"SOL"}) == {}


# --- max loss -------------------------------------------------------------

class _Broker:
    def __init__(self):
        self.closed, self.cancelled = [], []

    def market_close(self, coin):
        self.closed.append(coin)

    def cancel_order(self, coin, oid):
        self.cancelled.append(oid)


def _run(positions, orders=(), live=True, log=None):
    b, alerts, booked = _Broker(), [], []
    log = _log() if log is None else log
    manual = g.manual_positions(log, positions)

    def finalize(df, idx, coin, reason):
        booked.append((idx, coin))
        return df

    _, closed = g.enforce_max_loss(b, log, positions, list(orders), manual, live=live,
                                   alert=alerts.append, finalize=finalize)
    return b, closed, alerts, booked


def test_closes_manual_at_minus_50pct_roe_and_cancels_exit_orders_only():
    orders = [_order("SOL", 7), _order("SOL", 8, kind="Limit", reduce_only=False, trigger=False)]
    b, closed, alerts, _ = _run({"SOL": _pos(-50.0)}, orders)
    assert closed == ["SOL"] and b.closed == ["SOL"]
    assert b.cancelled == [7]                      # the user's limit add is left, and called out
    assert "left resting" in alerts[0]


def test_below_threshold_left_alone():
    b, closed, _, _ = _run({"SOL": _pos(-49.0)})
    assert closed == [] and b.closed == []


def test_bot_trade_at_minus_90pct_untouched():
    b, closed, _, _ = _run({"ETH": _pos(-90.0)}, log=_log({"coin": "ETH"}))
    assert closed == [] and b.closed == []


def test_adopted_row_close_is_booked():
    log = _log({"coin": "SOL", "origin": "adopted"})
    _, closed, _, booked = _run({"SOL": _pos(-60.0)}, log=log)
    assert closed == ["SOL"] and booked == [(0, "SOL")]


def test_dry_run_never_closes():
    b, closed, _, _ = _run({"SOL": _pos(-80.0)}, live=False)
    assert closed == [] and b.closed == []


# --- executor wiring ------------------------------------------------------

@pytest.fixture
def _isolate(tmp_path, monkeypatch):
    monkeypatch.setattr(live_executor, "STOP_COVERAGE_ALERT_STATE_PATH", str(tmp_path / "s.json"))
    monkeypatch.setattr(live_executor, "send_alert", lambda *a, **k: None)


def test_stop_coverage_skips_hands_off(_isolate):
    class B:
        stops = []

        def round_size(self, coin, sz):
            return sz

        def stop_loss(self, *a):
            self.stops.append(a)
            return {"status": "ok", "response": {"data": {"statuses": [{"resting": {"oid": 1}}]}}}

    b = B()
    stop = {"coin": "XLM", "sz": "245", "orderType": "Stop Market", "reduceOnly": True, "triggerPx": "0.2"}
    live_executor.check_stop_coverage_gaps({"XLM": {"szi": -652.0}}, [stop], live=True, broker=b,
                                           hands_off_coins={"XLM"})
    assert b.stops == []


# --- adoption: a manual position with only the user's TP gets no bot SL/TP ---

class _AdoptBroker:
    account_address = "0xMAIN"

    def __init__(self):
        self.placed = []

    def round_price(self, coin, px):
        return round(px, 5)

    def round_size(self, coin, sz):
        return round(sz, 1)

    def stop_loss(self, *a):
        self.placed.append(("sl",) + a)
        return {"status": "ok", "response": {"data": {"statuses": [{"resting": {"oid": 111}}]}}}

    def take_profit(self, *a):
        self.placed.append(("tp",) + a)
        return {"status": "ok", "response": {"data": {"statuses": [{"resting": {"oid": 222}}]}}}

    def get_frontend_open_orders(self):
        return [_order("GRASS", 9, kind="Take Profit Market")]

    def get_open_positions(self):
        return _POSITIONS


_POSITIONS = {"GRASS": {"side": "SHORT", "entry_px": 0.69, "szi": -44.9,
                        "position_value": 31.0, "margin_used": 31.0}}


@pytest.fixture
def adopt_env(tmp_path, monkeypatch):
    monkeypatch.setattr(live_executor, "SUITE_DIR", str(tmp_path))
    monkeypatch.setattr(live_executor, "LOG_PATH", str(tmp_path / "live_orders_log.csv"))
    monkeypatch.setattr(live_executor, "ADOPTION_CANDIDATE_STATE_PATH", str(tmp_path / "cand.json"))
    monkeypatch.setattr(live_executor, "ADOPTION_GRACE_PERIOD_MINUTES", 0.0)
    monkeypatch.setattr(live_executor, "send_alert", lambda *a, **kw: None)
    monkeypatch.setattr(live_executor, "_load_other_profile_owned_coins", lambda b, p: set())


@pytest.mark.parametrize("hands_off, expect_orders", [({"GRASS"}, False), (set(), True)])
def test_user_tp_only_manual_position_is_adopted_without_bot_orders(adopt_env, hands_off, expect_orders):
    b = _AdoptBroker()
    plan = {"ticker": "GRASS", "direction": "SHORT", "entry": 1.0, "sl1": 1.1, "tp1": 0.85, "tp2": 0.93}
    kw = dict(plan_by_coin_meanrevert={"GRASS": plan}, plan_by_coin_momentum={},
              open_positions=_POSITIONS, open_orders=[], live=True, profile="main", hands_off_coins=hands_off)
    live_executor.adopt_unprotected_positions(b, **kw)   # first sighting: grace-period bookkeeping only
    live_executor.adopt_unprotected_positions(b, **kw)
    assert bool(b.placed) is expect_orders
    if not expect_orders:
        row = live_executor._load_log().iloc[-1]
        assert row["origin"] == "adopted" and pd.isna(row["sl_oid"])
