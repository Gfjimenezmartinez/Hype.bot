"""
Optimizer-independent hard gross-exposure cap (2026-10-05, architecture
review #5) -- the backstop that must hold even if portfolio_allocator's
cvxpy solve (or its proportional fallback) mis-sizes the whole book.
"""
import importlib

live_executor = importlib.import_module("30_live_executor")
CAP = live_executor.HARD_MAX_GROSS_EXPOSURE_PCT


def _positions(*values):
    return {f"C{i}": {"position_value": v} for i, v in enumerate(values)}


def test_within_cap_passes():
    assert live_executor._check_gross_exposure_cap(50.0, _positions(100.0, 100.0), 0.0, 100.0) is None


def test_breach_blocks_and_explains():
    eq = 100.0
    reason = live_executor._check_gross_exposure_cap(60.0, _positions(150.0, 100.0), 0.0, eq)
    assert reason and f"{CAP:.0f}%" in reason and "this order $60.00" in reason


def test_resting_entries_count_toward_cap():
    eq = 100.0
    assert live_executor._check_gross_exposure_cap(10.0, _positions(250.0), 0.0, eq) is None
    assert live_executor._check_gross_exposure_cap(10.0, _positions(250.0), 50.0, eq) is not None


def test_short_position_values_counted_as_absolute():
    assert live_executor._check_gross_exposure_cap(10.0, _positions(-300.0), 0.0, 100.0) is not None


def test_fails_open_without_equity():
    assert live_executor._check_gross_exposure_cap(1e9, _positions(1e9), 0.0, None) is None


def test_resting_entry_notional_ignores_stops_and_reduce_only():
    orders = [
        {"sz": "10", "limitPx": "2.0", "reduceOnly": False, "isTrigger": False},   # entry: 20
        {"sz": "5", "limitPx": "4.0", "reduceOnly": False, "isTrigger": False},    # tranche-2: 20
        {"sz": "100", "limitPx": "1.0", "reduceOnly": True, "isTrigger": True},    # SL
        {"sz": "100", "limitPx": "1.0", "reduceOnly": True, "isTrigger": False},   # TP limit
        {"sz": "bad", "limitPx": "1.0"},
    ]
    assert live_executor._resting_entry_notional(orders) == 40.0


class _Broker:
    def __init__(self, orders=None, boom=False):
        self.orders, self.boom = orders or [], boom

    def get_frontend_open_orders(self):
        if self.boom:
            raise RuntimeError("api down")
        return self.orders


def test_combined_helper_per_coin_cap_checked_first(monkeypatch):
    monkeypatch.setattr(live_executor, "_check_coin_concentration_cap", lambda *a: "per-coin breach")
    assert live_executor._hard_exposure_cap_reason(_Broker(), "X", 1.0, {}, 100.0, "main") == "per-coin breach"


def test_combined_helper_gross_still_checked_when_orders_unavailable(monkeypatch):
    monkeypatch.setattr(live_executor, "_check_coin_concentration_cap", lambda *a: None)
    monkeypatch.setattr(live_executor.manual_trade_guard, "manual_positions", lambda *a: {})
    reason = live_executor._hard_exposure_cap_reason(_Broker(boom=True), "X", 50.0,
                                                     _positions(CAP), 1.0 * 1.0 * 100.0 / 100.0, "main")
    assert reason is not None   # open positions alone already exceed the cap on $1 equity


def test_combined_helper_counts_resting_orders(monkeypatch):
    monkeypatch.setattr(live_executor, "_check_coin_concentration_cap", lambda *a: None)
    monkeypatch.setattr(live_executor.manual_trade_guard, "manual_positions", lambda *a: {})
    broker = _Broker(orders=[{"sz": "100", "limitPx": "1.0", "reduceOnly": False, "isTrigger": False}])
    eq = 100.0
    open_val = eq * CAP / 100.0 - 50.0
    assert live_executor._hard_exposure_cap_reason(_Broker(), "X", 10.0, _positions(open_val), eq, "main") is None
    assert live_executor._hard_exposure_cap_reason(broker, "X", 10.0, _positions(open_val), eq, "main") is not None


def test_manual_positions_left_out_of_gross_cap():
    # 11/7: manual BTC $3,082 + bot ETH $1,309 + PAXG $322 on $1,190 equity
    # blocked a $101 HYPE long; without BTC the bot's book fits under 300%.
    pos = {"BTC": {"position_value": 3082.0}, "ETH": {"position_value": 1309.0},
           "PAXG": {"position_value": 322.0}}
    assert live_executor._check_gross_exposure_cap(101.0, pos, 332.0, 1190.0) is not None
    assert live_executor._check_gross_exposure_cap(101.0, pos, 332.0, 1190.0, manual_coins={"BTC": None}) is None


def test_bot_positions_alone_still_hit_the_cap():
    pos = {"BTC": {"position_value": 5000.0}, "ETH": {"position_value": 400.0}}
    reason = live_executor._check_gross_exposure_cap(10.0, pos, 0.0, 100.0, manual_coins={"BTC": None})
    assert reason and "manual $5,000.00 not counted" in reason


def test_combined_helper_excludes_manual(monkeypatch):
    monkeypatch.setattr(live_executor, "_check_coin_concentration_cap", lambda *a: None)
    monkeypatch.setattr(live_executor.manual_trade_guard, "manual_positions", lambda *a: {"BTC": None})
    pos = {"BTC": {"position_value": 3082.0}, "ETH": {"position_value": 1309.0}}
    assert live_executor._hard_exposure_cap_reason(_Broker(), "HYPE", 101.0, pos, 1190.0, "main") is None


def test_combined_helper_counts_everything_if_manual_lookup_fails(monkeypatch):
    monkeypatch.setattr(live_executor, "_check_coin_concentration_cap", lambda *a: None)
    def boom(*a):
        raise RuntimeError("log unreadable")
    monkeypatch.setattr(live_executor.manual_trade_guard, "manual_positions", boom)
    pos = {"BTC": {"position_value": 3082.0}, "ETH": {"position_value": 1309.0}}
    assert live_executor._hard_exposure_cap_reason(_Broker(), "HYPE", 101.0, pos, 1190.0, "main") is not None
