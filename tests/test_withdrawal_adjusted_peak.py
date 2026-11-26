"""Kill-switch peak must drop by withdrawals, never by a failed ledger read
(2026-11-13: a $324.74 withdrawal during a network outage was skipped and
the 30% kill switch halted entries with no trading loss)."""
import importlib
import time

import pytest

live_executor = importlib.import_module("30_live_executor")

NOW = int(time.time() * 1000)
HOUR = 3600 * 1000


class FakeBroker:
    def __init__(self, withdrawals=(), fail=False):
        self.withdrawals = list(withdrawals)
        self.fail = fail
        self.since = []

    def get_withdrawals(self, since_ms):
        self.since.append(since_ms)
        if self.fail:
            raise ConnectionError("captive portal")
        return [w for w in self.withdrawals if w["time"] >= since_ms]


def _w(wid, hours_ago, amount):
    return {"id": wid, "time": NOW - int(hours_ago * HOUR), "amount": amount}


def test_withdrawal_lowers_peak_once():
    state = {"peak_equity": 600.0, "last_ledger_check_ms": NOW - 2 * HOUR, "counted_withdrawals": {}}
    b = FakeBroker([_w("a", 1, 324.74)])
    assert live_executor._withdrawal_adjusted_peak(b, state) == pytest.approx(275.26)
    state["peak_equity"] = 275.26
    # next cycle re-reads the overlap and sees the same entry: no double count
    assert live_executor._withdrawal_adjusted_peak(b, state) == pytest.approx(275.26)


def test_failed_ledger_read_keeps_bookmark_so_withdrawal_is_caught_later():
    bookmark = NOW - 2 * HOUR
    state = {"peak_equity": 600.0, "last_ledger_check_ms": bookmark, "counted_withdrawals": {}}
    assert live_executor._withdrawal_adjusted_peak(FakeBroker(fail=True), state) == 600.0
    assert state["last_ledger_check_ms"] == bookmark          # window not marked as read
    ok = FakeBroker([_w("a", 1, 324.74)])
    assert live_executor._withdrawal_adjusted_peak(ok, state) == pytest.approx(275.26)


def test_late_ledger_entry_behind_bookmark_is_still_counted():
    # entry timestamped 1h ago but only visible now; bookmark already at 30 min ago
    state = {"peak_equity": 600.0, "last_ledger_check_ms": NOW - HOUR // 2, "counted_withdrawals": {}}
    b = FakeBroker([_w("late", 1, 88.0)])
    assert live_executor._withdrawal_adjusted_peak(b, state) == pytest.approx(512.0)
    assert b.since[0] <= NOW - HOUR


def test_first_run_on_old_state_does_not_recount_already_applied_withdrawals():
    # old logic already subtracted "old" (before its bookmark); only "new" is fresh
    state = {"peak_equity": 512.0, "last_ledger_check_ms": NOW - 2 * HOUR}
    b = FakeBroker([_w("old", 3, 88.0), _w("new", 1, 12.0)])
    assert live_executor._withdrawal_adjusted_peak(b, state) == pytest.approx(500.0)
    assert set(state["counted_withdrawals"]) == {"old", "new"}


def test_no_peak_yet_is_left_alone():
    state = {"peak_equity": None}
    b = FakeBroker([_w("a", 1, 50.0)])
    assert live_executor._withdrawal_adjusted_peak(b, state) is None
    assert b.since == []


def test_kill_switch_math_after_repair_matches_live_state():
    # 2026-11-13 live numbers: peak 600.78, $324.74 withdrawn, equity ~$273.4
    state = {"peak_equity": 600.78, "last_ledger_check_ms": NOW - 2 * HOUR, "counted_withdrawals": {}}
    peak = live_executor._withdrawal_adjusted_peak(FakeBroker([_w("w", 1, 324.74)]), state)
    drawdown = 1 - 273.4 / peak
    assert drawdown < live_executor.OVERALL_DRAWDOWN_KILL_SWITCH_PCT
