"""
Regression tests for the 2026-09-21 "ETH row swallowed a second trade" bug.

reconcile_live_orders() (and _finalize_forced_close()) used to sum EVERY Close
fill on a coin since a row's entry timestamp. When a second position on that
coin opened after the row's own trade had already flattened -- and had no
logged row of its own -- the older row absorbed the newer trade's P&L, exit
price and exit_time. Confirmed against the exchange's own fills: the ETH row
(real trade +$0.49) logged +$5.66, which put $5.17 of a different trade into
the "automated" win-rate/pnl the executor prints every cycle.

_close_fills_for_this_trade() now keeps only the closes up to the fill that
takes the position back to flat, using the exchange's own `startPosition`.
Fill sizes/prices below are the real ones from that audit (ETH, BTC, DOGE).
"""
import importlib

import pandas as pd
import pytest

live_executor = importlib.import_module("30_live_executor")
closes_for_trade = live_executor._close_fills_for_this_trade


def _ms(ts):
    return int(pd.Timestamp(ts, tz="UTC").timestamp() * 1000)


def _fill(ts, direction, sz, px, before, pnl=0.0, coin="ETH"):
    side = "B" if direction in ("Open Long", "Close Short") else "A"
    return {"coin": coin, "time": _ms(ts), "dir": direction, "side": side, "sz": str(sz),
            "px": str(px), "startPosition": str(before), "closedPnl": str(pnl)}


ETH_TRADE_1_OPEN = _fill("2026-09-18 14:12:10", "Open Long", 0.055, 2561.2, 0)
ETH_TRADE_1_CLOSE = _fill("2026-09-18 15:45:40", "Close Long", 0.055, 2570.6, 0.055, pnl=0.49)
ETH_TRADE_2_OPEN = _fill("2026-09-18 15:47:02", "Open Long", 0.0912, 2578.1, 0)
ETH_TRADE_2_CLOSE = _fill("2026-09-19 13:39:43", "Close Long", 0.0912, 2634.8, 0.0912, pnl=5.17)


def test_second_trade_on_same_coin_is_not_swept_into_first_row():
    """The actual bug: only the first trade's close is returned."""
    fills = [ETH_TRADE_1_OPEN, ETH_TRADE_1_CLOSE, ETH_TRADE_2_OPEN, ETH_TRADE_2_CLOSE]
    assert closes_for_trade(fills) == [ETH_TRADE_1_CLOSE]


def test_partial_close_then_leftover_sliver_counts_both_closes():
    """BTC 2026-09-21: stop closed 0.00256 of 0.00288, the leftover 0.00032
    closed later. Both belong to the same trade -- the bound must not stop
    at the partial close."""
    fills = [
        _fill("2026-09-20 14:17:42", "Open Short", 0.00032, 80494, 0, coin="BTC"),
        _fill("2026-09-20 14:22:27", "Open Short", 0.00224, 80523, -0.00032, coin="BTC"),
        _fill("2026-09-20 16:11:31", "Open Short", 0.00032, 81156, -0.00256, coin="BTC"),
        _fill("2026-09-21 08:37:10", "Close Short", 0.00256, 82904, -0.00288, pnl=-5.92, coin="BTC"),
        _fill("2026-09-21 13:14:44", "Close Short", 0.00032, 85259, -0.00032, pnl=-1.49, coin="BTC"),
        _fill("2026-09-21 14:00:00", "Open Short", 0.001, 85000, 0, coin="BTC"),   # a later, separate trade
        _fill("2026-09-21 14:30:00", "Close Short", 0.001, 84000, -0.001, pnl=1.0, coin="BTC"),
    ]
    got = closes_for_trade(fills)
    assert [f["closedPnl"] for f in got] == ["-5.92", "-1.49"]


def test_adds_while_open_and_same_millisecond_closes_are_all_counted():
    """DOGE 2026-09-19/20: market adds took the position to 3,618, a stop
    closed the bot's 292, then two stops filled in the SAME millisecond
    (1,772 then 1,554). Even if the API hands the two same-ms fills back in
    the wrong order, both must be counted."""
    same_ms = "2026-09-20 16:33:00"
    fills = [
        _fill("2026-09-19 00:01:00", "Open Short", 146, 0.087537, 0, coin="DOGE"),
        _fill("2026-09-19 00:01:03", "Open Short", 146, 0.087532, -146, coin="DOGE"),
        _fill("2026-09-19 00:10:32", "Open Short", 621, 0.087567, -292, coin="DOGE"),
        _fill("2026-09-19 12:03:17", "Open Short", 750, 0.088509, -913, coin="DOGE"),
        _fill("2026-09-19 14:51:17", "Open Short", 1955, 0.089029, -1663, coin="DOGE"),
        _fill("2026-09-19 17:07:19", "Close Short", 292, 0.090391, -3618, pnl=-0.538, coin="DOGE"),
        _fill(same_ms, "Close Short", 1554, 0.086721, -1554, pnl=2.841, coin="DOGE"),   # flattening fill listed FIRST
        _fill(same_ms, "Close Short", 1772, 0.08672, -3326, pnl=3.241, coin="DOGE"),
    ]
    got = closes_for_trade(fills)
    assert len(got) == 3
    assert sum(float(f["closedPnl"]) for f in got) == pytest.approx(5.544)


def test_adopted_position_first_fill_is_a_close():
    """An adopted row's timestamp is AFTER the position opened, so the first
    fill in the window is already a close on a non-flat position. It counts;
    a later separate trade on the coin does not."""
    fills = [
        _fill("2026-09-21 05:26:19", "Close Short", 0.14, 111.96, -0.14, pnl=0.0658, coin="SOL"),
        _fill("2026-09-21 09:00:00", "Open Short", 1.0, 112.0, 0, coin="SOL"),
        _fill("2026-09-21 10:00:00", "Close Short", 1.0, 113.0, -1.0, pnl=-1.0, coin="SOL"),
    ]
    got = closes_for_trade(fills)
    assert [f["closedPnl"] for f in got] == ["0.0658"]


def test_fills_without_position_info_fall_back_to_all_closes():
    """Old exports / other callers' fakes have no startPosition/side -- keep
    the previous open-ended behavior rather than guessing a boundary."""
    bare = [
        {"time": 1, "dir": "Close Long", "sz": "1", "px": "10", "closedPnl": "1"},
        {"time": 2, "dir": "Close Long", "sz": "1", "px": "11", "closedPnl": "2"},
    ]
    assert closes_for_trade(bare) == bare


def test_no_close_fills_yet_returns_empty():
    assert closes_for_trade([ETH_TRADE_1_OPEN]) == []


# ---- end-to-end through the two real call sites -----------------------------

class FakeBroker:
    def __init__(self, fills, open_positions=None):
        self._fills = fills
        self._open = open_positions or {}

    def get_open_positions(self):
        return self._open

    def get_fills_since(self, coin, start_time_ms):
        return [f for f in self._fills if f["coin"] == coin and f["time"] >= start_time_ms]


def _eth_row():
    row = {c: None for c in live_executor.LOG_COLS}
    row.update({"timestamp": "2026-09-18T14:12:07.666683", "mode": "LIVE", "ticker": "ETH", "coin": "ETH",
                "direction": "LONG", "entry_price": 2561.2, "size": 0.055, "status": "PLACED",
                "closed": False, "strategy": "momentum", "origin": "bot_entry"})
    return pd.DataFrame([row], columns=live_executor.LOG_COLS)


@pytest.fixture
def eth_log(tmp_path, monkeypatch):
    monkeypatch.setattr(live_executor, "LOG_PATH", str(tmp_path / "test_orders_log.csv"))
    monkeypatch.setattr(live_executor, "fetch_intraday", lambda *a, **k: None)   # no network for MFE/MAE
    live_executor._save_log(_eth_row())


def test_reconcile_live_orders_logs_only_the_rows_own_trade(eth_log):
    fills = [ETH_TRADE_1_OPEN, ETH_TRADE_1_CLOSE, ETH_TRADE_2_OPEN, ETH_TRADE_2_CLOSE]
    log_df, newly_closed = live_executor.reconcile_live_orders(FakeBroker(fills))

    assert len(newly_closed) == 1
    assert newly_closed[0]["pnl"] == pytest.approx(0.49)          # was +5.66 before the fix
    row = log_df.iloc[0]
    assert bool(row["closed"]) is True
    assert float(row["realized_pnl"]) == pytest.approx(0.49)
    assert float(row["exit_price"]) == pytest.approx(2570.6)      # was a 2,610.65 blend
    assert row["exit_time"].startswith("2026-09-18T15:45:40")     # was 2026-09-19T13:39:43


def test_finalize_forced_close_is_bounded_the_same_way(eth_log):
    fills = [ETH_TRADE_1_OPEN, ETH_TRADE_1_CLOSE, ETH_TRADE_2_OPEN, ETH_TRADE_2_CLOSE]
    log_df = live_executor._load_log()
    log_df = live_executor._finalize_forced_close(log_df, log_df.index[0], FakeBroker(fills), "ETH")

    row = log_df.iloc[0]
    assert bool(row["closed"]) is True
    assert float(row["realized_pnl"]) == pytest.approx(0.49)
    assert float(row["exit_price"]) == pytest.approx(2570.6)
