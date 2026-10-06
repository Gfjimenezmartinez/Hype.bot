"""
Profit ratchet (trailing SL) is OFF for meanrevert + momentum (2026-10-06,
user request after XMR/kBONK were ratcheted out early) -- a position well in
profit must keep its original SL; peak_price is still tracked. Removing a
strategy from PROFIT_RATCHET_DISABLED_STRATEGIES must re-enable it.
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

    def stop_loss(self, coin, closing_is_buy, sz, trigger_px):
        self.stops.append(trigger_px)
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


def _setup(tmp_path, monkeypatch, strategy):
    log_path = str(tmp_path / "orders_log.csv")
    monkeypatch.setattr(live_executor, "LOG_PATH", log_path)
    monkeypatch.setattr(live_executor.news_feed, "get_position_news_signal",
                        lambda t, d: {"adverse": False, "favorable": False, "severity": None, "reason": ""})
    pd.DataFrame([{"timestamp": "2026-10-06T01:00:00", "mode": "LIVE", "ticker": "XMR", "coin": "XMR",
                   "direction": "LONG", "leverage": 1.2, "entry_price": 100.0, "size": 1.0,
                   "sl1": 95.0, "tp1": 110.0, "tp2": 112.0, "status": "PLACED", "detail": "",
                   "closed": False, "strategy": strategy, "origin": "bot_entry", "sl_oid": 1,
                   "peak_price": np.nan}]).to_csv(log_path, index=False)
    # +5% in profit, well past every ratchet trigger
    return {"XMR": {"side": "LONG", "entry_px": 100.0, "unrealized_pnl": 5.0,
                    "margin_used": 80.0, "szi": 1.0, "position_value": 105.0}}


@pytest.mark.parametrize("strategy", ["meanrevert", "momentum"])
def test_profitable_position_keeps_original_stop(tmp_path, monkeypatch, strategy):
    positions = _setup(tmp_path, monkeypatch, strategy)
    broker = _Broker()
    log_df, _ = live_executor.manage_open_positions(
        broker, {strategy: {"XMR": "LONG"}}, ratchet_params_by_strategy=RATCHET,
        open_positions=positions, open_orders=[], live=True)
    assert broker.stops == []
    row = log_df.iloc[-1]
    assert row["sl1"] == 95.0 and row["peak_price"] == pytest.approx(105.0)


def test_ratchet_reenabled_when_removed_from_disabled_set(tmp_path, monkeypatch):
    positions = _setup(tmp_path, monkeypatch, "meanrevert")
    monkeypatch.setattr(live_executor, "PROFIT_RATCHET_DISABLED_STRATEGIES", set())
    broker = _Broker()
    live_executor.manage_open_positions(
        broker, {"meanrevert": {"XMR": "LONG"}}, ratchet_params_by_strategy=RATCHET,
        open_positions=positions, open_orders=[], live=True)
    assert broker.stops and broker.stops[0] > 100.0   # moved into profit
