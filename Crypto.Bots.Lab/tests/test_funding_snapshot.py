"""Funding booked from the hourly snapshot (core/hl.py) vs the per-coin fundingHistory fallback."""
from datetime import datetime, timezone

import pytest

from core import hl, paper

H = 3_600_000
T0 = 1_795_800_000_000 // H * H          # an hour boundary


@pytest.fixture
def book(tmp_path, monkeypatch):
    monkeypatch.setattr(hl, "_fund_snap", {})
    monkeypatch.setattr(hl, "mids", lambda *a, **k: {"BTC": 100.0})
    b = paper.Book("t", str(tmp_path), 10_000)
    now = datetime.fromtimestamp((T0 - 1_200_000) / 1000, tz=timezone.utc)   # 20 min before T0
    p = b.open("BTC", 1, 1.0, 100.0, now, stop=90.0)
    return b, p


def _at(monkeypatch, ms):
    monkeypatch.setattr(hl, "now_ms", lambda: ms)


def test_snapshot_used_and_no_per_coin_call(book, monkeypatch):
    b, p = book
    hl._fund_snap[T0 // H - 1] = (T0 - 20_000, {"BTC": 0.0001})       # taken at :59:40
    hl._fund_snap[T0 // H] = (T0 + H - 20_000, {"BTC": 0.0002})
    monkeypatch.setattr(hl, "funding_history", lambda *a, **k: pytest.fail("per-coin call made"))
    _at(monkeypatch, T0 + H + 100_000)
    b.accrue_funding(None)
    assert p.funding == pytest.approx(-(0.0001 + 0.0002) * 100.0)      # long pays positive funding, 2 hours
    assert p.last_funding_ms == T0 + H


def test_falls_back_without_snapshot(book, monkeypatch):
    b, p = book
    calls = []
    monkeypatch.setattr(hl, "funding_history", lambda c, s: calls.append(c) or [(T0 + 7, 0.0001)])
    _at(monkeypatch, T0 + 100_000)
    b.accrue_funding(None)
    assert calls == ["BTC"] and p.funding == pytest.approx(-0.01)


def test_stale_snapshot_is_ignored(book, monkeypatch):
    b, p = book
    hl._fund_snap[T0 // H - 1] = (T0 - 300_000, {"BTC": 0.0001})       # minute 55: too early
    assert hl.settled_funding("BTC", T0) is None
    monkeypatch.setattr(hl, "funding_history", lambda c, s: [(T0 + 7, 0.0003)])
    _at(monkeypatch, T0 + 100_000)
    b.accrue_funding(None)
    assert p.funding == pytest.approx(-0.03)


def test_mixed_sources_never_book_an_hour_twice(book, monkeypatch):
    b, p = book
    hl._fund_snap[T0 // H - 1] = (T0 - 20_000, {"BTC": 0.0001})
    _at(monkeypatch, T0 + 100_000)
    b.accrue_funding(None)                                             # hour T0 from the snapshot
    # next hour: no snapshot -> history, whose stamps sit a few ms past each hour
    monkeypatch.setattr(hl, "funding_history", lambda c, s: [(T0 + 3, 0.0001), (T0 + H + 70, 0.0002)])
    _at(monkeypatch, T0 + H + 100_000)
    b.accrue_funding(None)
    assert p.funding == pytest.approx(-(0.0001 + 0.0002) * 100.0)


def test_snapshots_survive_a_restart(tmp_path, monkeypatch):
    """Saved at each snapshot, reloaded at start: a restart between :59 and the booking pass
    must not send every position to fundingHistory (the 2026-11-29 10:10 restart did)."""
    path = str(tmp_path / "snaps.json")
    monkeypatch.setattr(hl, "_fund_snap", {T0 // H - 1: (T0 - 20_000, {"BTC": 0.0001})})
    monkeypatch.setattr(hl, "_snap_path", path)
    hl._save_snaps()
    monkeypatch.setattr(hl, "_fund_snap", {})                 # the new process
    assert hl.load_snaps(path) == 1
    assert hl.settled_funding("BTC", T0) == pytest.approx(0.0001)
    assert hl.load_snaps(str(tmp_path / "missing.json")) == 0


def test_no_disk_writes_without_the_live_thread(tmp_path, monkeypatch):
    monkeypatch.setattr(hl, "_snap_path", None)
    monkeypatch.setattr(hl, "_fund_snap", {1: (0, {"BTC": 0.0})})
    hl._save_snaps()                                           # replay / tests: no file anywhere
    assert not list(tmp_path.iterdir())
