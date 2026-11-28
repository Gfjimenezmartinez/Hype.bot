"""core/hl.candles reuses cached CLOSED bars until the next bar closes (added 2026-11-28)."""
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from core import hl  # noqa: E402

STEP = hl.INTERVAL_MS["15m"]
T0 = 1_800_000_000_000 // STEP * STEP          # a 15m boundary


def setup(monkeypatch, clock):
    calls = []

    def fetch(coin, interval, start, end):
        calls.append((start, end))
        idx = pd.to_datetime(range(start // STEP * STEP, end, STEP), unit="ms")
        return pd.DataFrame({k: 1.0 for k in "ohlcv"}, index=idx)

    monkeypatch.setattr(hl, "_fetch_candles", fetch)
    monkeypatch.setattr(hl, "_disk_load", lambda *a: None)
    monkeypatch.setattr(hl, "_disk_save", lambda *a: None)
    monkeypatch.setattr(hl, "now_ms", lambda: clock[0])
    monkeypatch.setattr(hl.time, "time", lambda: clock[0] / 1000)
    hl._candles.clear()
    return calls


def test_closed_bars_reused_until_next_close(monkeypatch):
    clock = [T0 + 30_000]                        # 30s after a close
    calls = setup(monkeypatch, clock)
    a = hl.candles("BTC", "15m", 10)
    assert len(calls) == 1 and a.index[-1] == pd.Timestamp(T0 - STEP, unit="ms")
    clock[0] = T0 + 10 * 60_000                  # 10 min later, same bar still forming
    b = hl.candles("BTC", "15m", 10)
    assert len(calls) == 1 and b.equals(a)       # no refetch
    clock[0] = T0 + STEP + 20_000                # next bar has closed
    c = hl.candles("BTC", "15m", 10)
    assert len(calls) == 2 and c.index[-1] == pd.Timestamp(T0, unit="ms")


def test_bar_fetched_while_forming_is_refetched_once_closed(monkeypatch):
    clock = [T0 + STEP - 2_000]                  # 2s before the bar closes: cache holds it partial
    calls = setup(monkeypatch, clock)
    hl.candles("BTC", "15m", 10)
    clock[0] = T0 + STEP + 60_000                # it has closed since; the cached copy is partial
    hl.candles("BTC", "15m", 10)
    assert len(calls) == 2


def test_forming_callers_keep_the_short_ttl(monkeypatch):
    clock = [T0 + 30_000]
    calls = setup(monkeypatch, clock)
    hl.candles("BTC", "15m", 10, include_forming=True)
    clock[0] += 120_000
    hl.candles("BTC", "15m", 10, include_forming=True)
    assert len(calls) == 2
