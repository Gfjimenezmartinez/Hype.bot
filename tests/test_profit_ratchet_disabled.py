"""
Profit ratchet (trailing SL): the generic ratchet stays OFF for momentum
(2026-10-06); since 2026-11-21 momentum instead gets its own profit lock --
50% of the peak move once up 1R, and a 50%-of-peak runner trail after TP1
(was: breakeven). peak_price is still tracked. Meanrevert was
re-enabled 2026-11-04 at 2.5% / 0.80 (exit-rule replay); never on an adopted
(manual) position. Removing a strategy from PROFIT_RATCHET_DISABLED_STRATEGIES
must re-enable it.
"""
import importlib

import numpy as np
import pandas as pd
import pytest

live_executor = importlib.import_module("30_live_executor")
RATCHET = {"meanrevert": (0.02, 0.65, 0.005), "momentum": (0.008, 0.40, 0.01)}


class _Broker:
    def __init__(self):
        self.stops = []
        self.sizes = []

    def stop_loss(self, coin, closing_is_buy, sz, trigger_px):
        self.stops.append(trigger_px)
        self.sizes.append(sz)
        return {"status": "ok", "response": {"data": {"statuses": [{"resting": {"oid": 7}}]}}}

    def round_price(self, coin, px):
        return round(px, 4)

    def nudge_stop_away_from_round_number(self, coin, px, is_buy):
        return px

    def cancel_order(self, coin, oid):
        pass

    def get_open_orders(self):
        return []

    def market_close(self, coin):
        raise AssertionError("must not force-close")

    def get_fills_since(self, coin, since_ms):
        return []


def _setup(tmp_path, monkeypatch, strategy, origin="bot_entry"):
    log_path = str(tmp_path / "orders_log.csv")
    monkeypatch.setattr(live_executor, "LOG_PATH", log_path)
    monkeypatch.setattr(live_executor.news_feed, "get_position_news_signal",
                        lambda t, d: {"adverse": False, "favorable": False, "severity": None, "reason": ""})
    pd.DataFrame([{"timestamp": "2026-10-06T01:00:00", "mode": "LIVE", "ticker": "XMR", "coin": "XMR",
                   "direction": "LONG", "leverage": 1.2, "entry_price": 100.0, "size": 1.0,
                   "sl1": 95.0, "tp1": 110.0, "tp2": 112.0, "status": "PLACED", "detail": "",
                   "closed": False, "strategy": strategy, "origin": origin, "sl_oid": 1,
                   "peak_price": np.nan}]).to_csv(log_path, index=False)
    # +5% in profit, well past every ratchet trigger
    return {"XMR": {"side": "LONG", "entry_px": 100.0, "unrealized_pnl": 5.0,
                    "margin_used": 80.0, "szi": 1.0, "position_value": 105.0}}


@pytest.mark.parametrize("strategy", ["momentum"])
def test_profitable_position_under_1r_keeps_original_stop(tmp_path, monkeypatch, strategy):
    positions = _setup(tmp_path, monkeypatch, strategy)
    positions["XMR"].update(unrealized_pnl=4.0, position_value=104.0)   # +4% = 0.8R (stop 5% away)
    broker = _Broker()
    log_df, _ = live_executor.manage_open_positions(
        broker, {strategy: {"XMR": "LONG"}}, ratchet_params_by_strategy=RATCHET,
        open_positions=positions, open_orders=[], live=True)
    assert broker.stops == []
    row = log_df.iloc[-1]
    assert row["sl1"] == 95.0 and row["peak_price"] == pytest.approx(104.0)


def test_momentum_profit_lock_at_1r(tmp_path, monkeypatch):
    positions = _setup(tmp_path, monkeypatch, "momentum")   # +5% = 1R
    broker = _Broker()
    log_df, _ = live_executor.manage_open_positions(
        broker, {"momentum": {"XMR": "LONG"}}, ratchet_params_by_strategy=RATCHET,
        open_positions=positions, open_orders=[], live=True)
    assert broker.stops == [pytest.approx(102.5)]   # entry + 0.5 * (105 - 100)
    row = log_df.iloc[-1]
    assert row["sl_orig"] == pytest.approx(95.0) and "profit lock" in row["detail"]


def test_ratchet_reenabled_when_removed_from_disabled_set(tmp_path, monkeypatch):
    positions = _setup(tmp_path, monkeypatch, "meanrevert")
    monkeypatch.setattr(live_executor, "PROFIT_RATCHET_DISABLED_STRATEGIES", set())
    broker = _Broker()
    live_executor.manage_open_positions(
        broker, {"meanrevert": {"XMR": "LONG"}}, ratchet_params_by_strategy=RATCHET,
        open_positions=positions, open_orders=[], live=True)
    assert broker.stops and broker.stops[0] > 100.0   # moved into profit


def test_meanrevert_trails_at_live_main_preset(tmp_path, monkeypatch):
    preset = live_executor.RISK_PROFILES["main"]
    assert (preset["profit_ratchet_trigger_price_pct"], preset["profit_ratchet_lock_fraction"]) == (0.025, 0.80)
    positions = _setup(tmp_path, monkeypatch, "meanrevert")   # +5%, peak 105
    broker = _Broker()
    live_executor.manage_open_positions(
        broker, {"meanrevert": {"XMR": "LONG"}},
        ratchet_params_by_strategy={"meanrevert": (0.025, 0.80, 0.005), "momentum": RATCHET["momentum"]},
        open_positions=positions, open_orders=[], live=True)
    assert broker.stops == [pytest.approx(104.0)]   # entry + 0.80 * (105 - 100)


def test_meanrevert_ratchet_needs_the_trigger(tmp_path, monkeypatch):
    positions = _setup(tmp_path, monkeypatch, "meanrevert")
    positions["XMR"]["unrealized_pnl"] = 2.0   # +2% < 2.5% trigger
    broker = _Broker()
    live_executor.manage_open_positions(
        broker, {"meanrevert": {"XMR": "LONG"}},
        ratchet_params_by_strategy={"meanrevert": (0.025, 0.80, 0.005), "momentum": RATCHET["momentum"]},
        open_positions=positions, open_orders=[], live=True)
    assert broker.stops == []


def test_adopted_manual_position_never_trailed(tmp_path, monkeypatch):
    positions = _setup(tmp_path, monkeypatch, "meanrevert", origin="adopted")
    broker = _Broker()
    live_executor.manage_open_positions(
        broker, {"meanrevert": {"XMR": "LONG"}},
        ratchet_params_by_strategy={"meanrevert": (0.025, 0.80, 0.005), "momentum": RATCHET["momentum"]},
        open_positions=positions, open_orders=[], live=True)
    assert broker.stops == []


def _tp1_setup(tmp_path, monkeypatch, pnl=2.5):
    """Momentum long, entry 100, size 1.0, TP1 0.5 already filled (0.5 left)."""
    positions = _setup(tmp_path, monkeypatch, "momentum")
    df = pd.read_csv(live_executor.LOG_PATH)
    df["tp1_oid"], df["tp1_sz"], df["tp2_oid"], df["tp2_sz"] = 11, 0.5, 12, 0.5
    df.to_csv(live_executor.LOG_PATH, index=False)
    positions["XMR"].update(szi=0.5, unrealized_pnl=pnl, margin_used=40.0)
    return positions


def _run_momentum(positions, open_orders):
    broker = _Broker()
    log_df, _ = live_executor.manage_open_positions(
        broker, {"momentum": {"XMR": "LONG"}}, ratchet_params_by_strategy=RATCHET,
        open_positions=positions, open_orders=open_orders, live=True)
    return broker, log_df.iloc[-1]


def test_momentum_runner_trails_half_the_peak_after_tp1(tmp_path, monkeypatch):
    positions = _tp1_setup(tmp_path, monkeypatch)   # +5% on the remaining 0.5
    broker, row = _run_momentum(positions, [{"coin": "XMR", "oid": 12}])   # only TP2 resting
    assert broker.stops == [pytest.approx(102.5)] and broker.sizes == [pytest.approx(0.5)]
    assert row["sl1"] == pytest.approx(102.5) and "TP1 filled" in row["detail"]


def test_momentum_runner_trail_after_tp1_without_new_peak(tmp_path, monkeypatch):
    positions = _tp1_setup(tmp_path, monkeypatch, pnl=1.0)   # +2%, under 1R: trail only
    broker, row = _run_momentum(positions, [{"coin": "XMR", "oid": 12}])
    assert broker.stops == [pytest.approx(101.0)] and "runner trails" in row["detail"]


def test_momentum_trail_is_not_moved_without_a_new_peak(tmp_path, monkeypatch):
    positions = _tp1_setup(tmp_path, monkeypatch)
    _run_momentum(positions, [{"coin": "XMR", "oid": 12}])
    broker, _ = _run_momentum(positions, [{"coin": "XMR", "oid": 12}])   # next cycle
    assert broker.stops == []


def test_momentum_tp1_still_resting_keeps_stop(tmp_path, monkeypatch):
    positions = _tp1_setup(tmp_path, monkeypatch, pnl=1.5)   # +3% = 0.6R, under the 1R lock
    broker, _ = _run_momentum(positions, [{"coin": "XMR", "oid": 11}, {"coin": "XMR", "oid": 12}])
    assert broker.stops == []


def test_momentum_full_size_without_tp1_fill_keeps_stop(tmp_path, monkeypatch):
    positions = _tp1_setup(tmp_path, monkeypatch)
    positions["XMR"]["szi"] = 1.0   # open-orders fetch came back empty, but nothing was sold
    broker, _ = _run_momentum(positions, [])
    assert broker.stops == []


def test_momentum_below_entry_after_tp1_keeps_stop(tmp_path, monkeypatch):
    positions = _tp1_setup(tmp_path, monkeypatch, pnl=-0.5)   # price 99, under breakeven
    broker, _ = _run_momentum(positions, [{"coin": "XMR", "oid": 12}])
    assert broker.stops == []
