"""Regression tests for the 2026-11-25 debugging pass."""
from datetime import datetime

import pandas as pd
import pytest

from core import hl, paper
from core.paper import Book

NOW = datetime(2026, 11, 25, 12, 0, 0)


class FakeResp:
    def __init__(self, code, data=None):
        self.status_code, self._data = code, data

    def raise_for_status(self):
        pass

    def json(self):
        return self._data


def test_429_sets_global_cooldown_then_succeeds(monkeypatch):
    calls = iter([FakeResp(429), FakeResp(200, {"ok": 1})])
    monkeypatch.setattr(hl._session, "post", lambda *a, **k: next(calls))
    slept = []
    monkeypatch.setattr(hl.time, "sleep", lambda s: slept.append(s))
    monkeypatch.setattr(hl, "_cooldown_until", 0.0)
    before = hl.stats["http_429"]
    assert hl.info({"type": "x"}, weight=1) == {"ok": 1}
    assert hl.stats["http_429"] == before + 1 and hl._cooldown_until > 0      # every caller pauses


def test_candle_cache_persists_across_restart(tmp_path, monkeypatch):
    monkeypatch.setattr(hl, "CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(hl, "_candles", {})
    step = hl.INTERVAL_MS["1h"]
    end = hl.now_ms() // step * step
    idx = pd.to_datetime([end - (100 - i) * step for i in range(101)], unit="ms")
    full = pd.DataFrame({"o": 1.0, "h": 1.0, "l": 1.0, "c": range(101), "v": 1.0}, index=idx, dtype=float)
    calls = []

    def fake(coin, interval, start, stop):
        calls.append((start, stop))
        return full[full.index >= pd.Timestamp(start, unit="ms")]

    monkeypatch.setattr(hl, "_fetch_candles", fake)
    assert len(hl.candles("ZZZ", "1h", 50)) == 50
    monkeypatch.setattr(hl, "_candles", {})                 # "restart": memory gone, disk kept
    hl.candles("ZZZ", "1h", 50)
    assert len(calls) == 2
    assert calls[1][0] == int(full.index[-1].value // 1_000_000)   # second fetch is incremental only


def test_empty_coin_not_refetched_every_call(tmp_path, monkeypatch):
    monkeypatch.setattr(hl, "CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(hl, "_candles", {})
    calls = []
    monkeypatch.setattr(hl, "_fetch_candles", lambda *a: calls.append(a) or pd.DataFrame(columns=["o", "h", "l", "c", "v"]))
    hl.candles("NEW", "4h", 10)
    hl.candles("NEW", "4h", 10)
    assert len(calls) == 1


@pytest.fixture
def book(tmp_path, monkeypatch):
    monkeypatch.setattr(paper.hl, "mids", lambda: {"BTC": 100.0})
    return Book("t", str(tmp_path), 10_000)


def test_first_check_uses_1m_then_5m(book, monkeypatch):
    seen = []
    monkeypatch.setattr(paper.hl, "candles_since", lambda coin, iv, since: seen.append(iv) or pd.DataFrame(columns=["o", "h", "l", "c"]))
    p = book.open("BTC", 1, 1, 100.0, datetime.utcnow(), stop=99.0, target=105.0)
    book.check_exits(datetime.utcnow())
    book.check_exits(datetime.utcnow())             # within 5 min of the last check: skipped (stop 1% away)
    assert seen == ["1m"]
    p.last_check_ms -= 6 * 60_000                   # 6 minutes later
    book.check_exits(datetime.utcnow())
    assert seen == ["1m", "5m"] and p.checked


def test_far_disaster_stop_checked_hourly(book, monkeypatch):
    seen = []
    monkeypatch.setattr(paper.hl, "candles_since", lambda coin, iv, since: seen.append(iv) or pd.DataFrame(columns=["o", "h", "l", "c"]))
    book.open("BTC", 1, 1, 100.0, datetime.utcnow(), stop=75.0)      # 25% away, no target
    for _ in range(5):
        book.check_exits(datetime.utcnow())
    assert len(seen) == 1                                             # one bar check, then mids until an hour passes


def test_funding_only_fetched_after_hour_boundary(book, monkeypatch):
    calls = []
    monkeypatch.setattr(paper.hl, "funding_history", lambda coin, start: calls.append(start) or [])
    p = book.open("BTC", 1, 1, 100.0, NOW)
    p.last_funding_ms = hl.now_ms()                                   # just booked
    book.accrue_funding(NOW)
    assert calls == []
    p.last_funding_ms = hl.now_ms() - 2 * 3_600_000                   # two hours ago
    book.accrue_funding(NOW)
    assert len(calls) == 1


def test_meanrevert_short_stop_uses_up_move():
    """b8 SHORT stop must be e^q98 - 1 (an up-move), not 1 - e^-q98 (fixed 2026-11-26)."""
    import numpy as np
    from scipy import stats
    from test_strategies import load
    m = load("b8_meanrevert")
    rng = np.random.default_rng(7)
    dn = list(100 * np.exp(np.cumsum(-0.004 + rng.normal(0, 0.03, 90))))
    closes = pd.Series(dn + [dn[-1] * 1.12])
    side, *_, stop_pct, target_pct = m.signal(closes, m.CONFIG)
    params = stats.t.fit(np.log(closes).diff().dropna().iloc[-60:].values)
    assert side == -1
    assert stop_pct == pytest.approx(min(max(np.exp(stats.t.ppf(0.98, *params)) - 1, 0.01), 0.10))
    assert target_pct == pytest.approx(max(1 - np.exp(min(stats.t.ppf(0.25, *params), 0)), 0.5 * stop_pct))


def test_atomic_write_retries_while_file_is_locked(tmp_path, monkeypatch):
    """OneDrive/antivirus can hold a file mid-sync: os.replace raises PermissionError (5 lab crashes, 2026-11-25)."""
    from core import paths
    real = paths.os.replace
    fails = iter([True, True, False])
    def flaky(a, b):
        if next(fails):
            raise PermissionError(5, "Access is denied")
        real(a, b)
    monkeypatch.setattr(paths.os, "replace", flaky)
    monkeypatch.setattr(paths.time, "sleep", lambda s: None)
    target = tmp_path / "state.json"
    paths.atomic_write(str(target), '{"ok": 1}')
    assert target.read_text() == '{"ok": 1}'


def test_tick_survives_a_save_that_keeps_failing(tmp_path, monkeypatch):
    from core import runner
    bot_dir = tmp_path / "bots" / "bx_save"
    bot_dir.mkdir(parents=True)
    (bot_dir / "bot.py").write_text("CONFIG = {'start_equity': 10000, 'cycle': '1h', 'shadow': False}\ndef on_cycle(ctx):\n    pass\n")
    monkeypatch.setenv("LAB_DATA_ROOT", str(tmp_path / "data"))
    monkeypatch.setattr(paper.hl, "mids", lambda: {})
    bot = runner.discover(str(tmp_path))[0]
    monkeypatch.setattr(bot.book, "save", lambda: (_ for _ in ()).throw(PermissionError(5, "Access is denied")))
    assert bot.tick(force_cycle=True) == "error"        # reported, not raised
    assert "save failed" in bot.last_error


def test_book_drops_position_already_closed_in_trade_log(tmp_path):
    """2026-11-28: a stale state.json (failed save, then a restart) held positions that
    trades.csv already showed closed; they were closed again and counted twice."""
    import shutil
    from datetime import datetime as _dt
    from core.paper import Book
    now = _dt(2026, 11, 28, 12, 0)
    b = Book("t", str(tmp_path), 10_000)
    p = b.open("ETH", 1, 1.0, 100.0, now, stop=90.0)
    q = b.open("BTC", -1, 0.1, 1000.0, now, stop=1100.0)
    b.save()
    shutil.copy(b.state_path, str(tmp_path / "stale.json"))     # the last save that succeeded
    b.close(p, now, "target", fill_px=110.0)                     # trade row written...
    shutil.copy(str(tmp_path / "stale.json"), b.state_path)      # ...but the state save was lost
    r = Book("t", str(tmp_path), 10_000)
    assert r.reconciled == [p.id] and p.id not in r.positions and q.id in r.positions
    assert abs(r.cash - b.cash) < 1e-3          # same cash as if the save had worked (rows round to 1e-4)
    r.save()
    assert Book("t", str(tmp_path), 10_000).reconciled == []    # idempotent once saved
