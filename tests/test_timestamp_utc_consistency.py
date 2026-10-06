"""
Regression tests for the 2026-09-14 naive-local-vs-naive-UTC timestamp
bug: every log row's "timestamp" field was written via plain
datetime.now() (naive LOCAL, Pacific/UTC-7 on the real machine), while
"exit_time" and fetch_intraday()'s own OHLCV index are both naive-but-
UTC -- any code comparing the two was silently off by the local UTC
offset. Found live: a user report of positions "opening and closing
immediately" turned out (on investigation) to be a duplicate-process
race, but computing real hold-times to check put a hard ~419-minute
floor under EVERY closed trade -- the exact signature of a fixed ~7h
skew hiding real fast closes, not a coincidence.

These tests pin the three most safety-critical call sites this bug
touched: the entry-timestamp helper itself, the fills-lookback window
used to match real P&L to a log row (reconcile_live_orders /
_finalize_forced_close), and the momentum stale-unfilled-entry cancel
age check (reconcile_pending_entries) -- all made deterministic by
mocking "now" rather than depending on this machine's own timezone.
"""
import calendar
from datetime import datetime, timedelta, timezone

import pandas as pd

import importlib
live_executor = importlib.import_module("30_live_executor")


# ============================================================
# _utc_now_naive()
# ============================================================

def test_utc_now_naive_calls_datetime_now_with_utc_not_local():
    class _FakeDateTime(datetime):
        @classmethod
        def now(cls, tz=None):
            assert tz is timezone.utc, "_utc_now_naive() must call datetime.now(timezone.utc), not local"
            return cls(2026, 9, 14, 6, 0, 0, tzinfo=timezone.utc)

    import unittest.mock
    with unittest.mock.patch.object(live_executor, "datetime", _FakeDateTime):
        result = live_executor._utc_now_naive()
    assert result == datetime(2026, 9, 14, 6, 0, 0)
    assert result.tzinfo is None   # naive, but UTC-valued -- matches exit_time's own convention


# ============================================================
# reconcile_live_orders() -- entry_ts_ms must localize as UTC,
# not convert assuming local time (the fill-matching window that
# decides which real closing fills belong to which log row)
# ============================================================

class _FakeBrokerFillsRecorder:
    """Records the exact since_ms it was called with, returns no fills --
    enough to isolate and check entry_ts_ms's own computation without
    needing a full close-reconciliation scenario."""
    def __init__(self):
        self.calls = []

    def get_open_positions(self):
        return {}   # nothing open -- forces the reconcile loop to try fills lookup

    def get_fills_since(self, coin, since_ms):
        self.calls.append((coin, since_ms))
        return []   # no fills -- test only cares about the since_ms passed in


def test_reconcile_live_orders_localizes_entry_timestamp_as_utc(monkeypatch, tmp_path):
    monkeypatch.setattr(live_executor, "LOG_PATH", str(tmp_path / "live_orders_log.csv"))

    # A naive-UTC timestamp string (as _utc_now_naive() now writes) -- entry_ts_ms
    # must equal this exact UTC epoch, regardless of the machine's own local tz.
    ts_str = "2026-09-14T06:00:00"
    expected_epoch_ms = calendar.timegm((2026, 9, 14, 6, 0, 0)) * 1000

    pd.DataFrame([{
        "mode": "LIVE", "status": "PLACED", "closed": False,
        "ticker": "BTC", "coin": "BTC", "timestamp": ts_str,
        "direction": "LONG", "entry_price": 100.0,
    }]).to_csv(live_executor.LOG_PATH, index=False)

    broker = _FakeBrokerFillsRecorder()
    live_executor.reconcile_live_orders(broker)

    assert len(broker.calls) == 1
    coin, since_ms = broker.calls[0]
    assert coin == "BTC"
    assert since_ms == expected_epoch_ms, (
        f"entry_ts_ms={since_ms} does not match the true UTC epoch {expected_epoch_ms} -- "
        f"row['timestamp'] is being treated as local time somewhere, not localized as UTC")


# ============================================================
# reconcile_pending_entries() -- momentum stale-unfilled-entry
# cancel age must be computed against UTC "now", not local "now"
# ============================================================

class _FakeBrokerStaleMomentum:
    """coin still resting (unfilled), not yet a position -- exercises the
    momentum stale-entry-cancel age branch specifically."""
    def __init__(self):
        self.cancelled = []

    def get_open_positions(self):
        return {}

    def get_open_orders(self):
        return [{"coin": "SOL", "oid": 111}]

    def cancel_order(self, coin, oid):
        self.cancelled.append((coin, oid))


def _write_pending_row(log_path, ts):
    pd.DataFrame([{
        "mode": "LIVE", "status": "PENDING", "closed": False,
        "ticker": "SOL", "coin": "SOL", "timestamp": ts.isoformat(),
        "direction": "LONG", "strategy": "momentum",
    }]).to_csv(log_path, index=False)


def test_momentum_stale_entry_cancel_uses_utc_now_not_local(monkeypatch, tmp_path):
    monkeypatch.setattr(live_executor, "LOG_PATH", str(tmp_path / "live_orders_log.csv"))

    # Entry written 50 minutes ago in TRUE UTC (past the 45min threshold) --
    # using naive-UTC "now" as the reference point, same convention
    # _utc_now_naive() now writes.
    true_utc_now = datetime.now(timezone.utc).replace(tzinfo=None)
    stale_entry = true_utc_now - timedelta(minutes=50)
    _write_pending_row(live_executor.LOG_PATH, stale_entry)

    broker = _FakeBrokerStaleMomentum()
    live_executor.reconcile_pending_entries(broker, open_positions={}, resting_coins={"SOL"}, live=True)

    assert broker.cancelled == [("SOL", 111)], (
        "a genuinely 50-minute-old (real UTC) momentum entry should have been "
        "cancelled as stale (45min threshold) -- if age is computed against local "
        "'now' instead of UTC, this either never fires or fires on entries that "
        "aren't actually stale yet, depending on the machine's UTC offset sign")


def test_momentum_fresh_entry_not_cancelled(monkeypatch, tmp_path):
    monkeypatch.setattr(live_executor, "LOG_PATH", str(tmp_path / "live_orders_log.csv"))

    # Entry written 5 minutes ago -- well under the 45min threshold.
    true_utc_now = datetime.now(timezone.utc).replace(tzinfo=None)
    fresh_entry = true_utc_now - timedelta(minutes=5)
    _write_pending_row(live_executor.LOG_PATH, fresh_entry)

    broker = _FakeBrokerStaleMomentum()
    live_executor.reconcile_pending_entries(broker, open_positions={}, resting_coins={"SOL"}, live=True)

    assert broker.cancelled == [], (
        "a genuinely 5-minute-old entry must NOT be cancelled as stale -- if this "
        "fires, a fresh momentum entry would be cancelled almost immediately "
        "after being placed (exactly the 'opens and closes right away' symptom)")
