"""Copy-trader core (b34-b43, 2026-11-28): leader book parsing and target scaling."""
import pytest

from core import copytrade


def test_targets_mirror_leverage_and_respect_caps():
    # leader $100k: 2x BTC long, 0.5x ETH short -> same leverage on our $10k
    tg = copytrade.targets(100_000, {"BTC": (200_000, 5, 1), "ETH": (-50_000, 3, 1)}, 10_000)
    assert tg["BTC"] == pytest.approx(10_000)            # 2x capped at 1x equity per coin
    assert tg["ETH"] == pytest.approx(-5_000)
    # 6x gross across coins (each 1x after the per-coin cap) -> scaled to 3x, mix preserved
    pos = {c: (100_000, 10, 1) for c in "ABCDEF"}
    tg = copytrade.targets(100_000, pos, 10_000)
    assert sum(abs(v) for v in tg.values()) == pytest.approx(30_000)
    assert len(set(round(v, 6) for v in tg.values())) == 1


def test_targets_empty_when_leader_flat_or_drained():
    assert copytrade.targets(100_000, {}, 10_000) == {}
    assert copytrade.targets(500, {"BTC": (1_000, 2, 1)}, 10_000) == {}


def test_leader_book_parses_clearinghouse_state(monkeypatch):
    st = {"marginSummary": {"accountValue": "250000.5"},
          "assetPositions": [
              {"type": "oneWay", "position": {"coin": "BTC", "szi": "-1.5", "positionValue": "90000",
                                              "leverage": {"type": "cross", "value": 5}, "entryPx": "61000"}},
              {"type": "oneWay", "position": {"coin": "HYPE", "szi": "1000", "positionValue": "30000",
                                              "leverage": {"type": "isolated", "value": 3}, "entryPx": "29"}},
              {"type": "oneWay", "position": {"coin": "DOGE", "szi": "0", "positionValue": "0"}}]}
    monkeypatch.setattr(copytrade.hl, "info", lambda body, weight=20: st)
    av, book = copytrade.leader_book("0xabc")
    assert av == pytest.approx(250000.5)
    assert book == {"BTC": (-90000.0, 5.0, 61000.0), "HYPE": (30000.0, 3.0, 29.0)}


def test_log_leader_writes_rows(tmp_path):
    copytrade.log_leader(str(tmp_path), "2026-11-28T00:00:00", "0xabc", 1000.0, {"BTC": (-500.0, 2.0, 60000.0)})
    copytrade.log_leader(str(tmp_path), "2026-11-28T00:05:00", "0xabc", 1000.0, {})
    rows = (tmp_path / "leader_book.csv").read_text().strip().splitlines()
    assert rows[0].startswith("time,leader") and len(rows) == 3 and ",BTC,-500.0," in rows[1]


def _ctx(tmp_path):
    import logging
    from datetime import datetime
    from types import SimpleNamespace
    from core.paper import Book
    book = Book("t", str(tmp_path), 10_000)
    return SimpleNamespace(book=book, now=datetime(2026, 11, 28, 20, 0), log=logging.getLogger("t"))


def test_disaster_check_migrates_broker_stop_and_fires_on_mid(tmp_path):
    ctx = _ctx(tmp_path)
    old = ctx.book.open("BTC", 1, 0.1, 100.0, ctx.now, stop=75.0, tag="copy")          # pre-fix position
    new = ctx.book.open("ETH", -1, 1.0, 100.0, ctx.now, tag="copy", meta={"disaster_px": 125.0})
    other = ctx.book.open("SOL", 1, 1.0, 100.0, ctx.now, stop=75.0, tag="other")
    copytrade.disaster_check(ctx, {"BTC": 80.0, "ETH": 120.0, "SOL": 50.0})
    assert old.stop is None and old.meta["disaster_px"] == 75.0 and old.id in ctx.book.positions
    assert new.id in ctx.book.positions                                                   # short, not crossed
    assert other.stop == 75.0                                                             # non-copy untouched
    copytrade.disaster_check(ctx, {"BTC": 74.0, "ETH": 126.0})
    assert old.id not in ctx.book.positions and new.id not in ctx.book.positions          # both crossed
