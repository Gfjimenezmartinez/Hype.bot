from datetime import datetime

import pandas as pd
import pytest

from core import paper
from core.paper import Book, PERP_TAKER, SLIPPAGE

NOW = datetime(2026, 11, 25, 12, 0, 0)


@pytest.fixture
def book(tmp_path, monkeypatch):
    monkeypatch.setattr(paper.hl, "mids", lambda: {"BTC": 100.0, "@1": 100.0})
    return Book("t", str(tmp_path), 10_000)


def bars(rows):
    idx = pd.date_range("2026-11-25 12:00", periods=len(rows), freq="5min")
    return pd.DataFrame(rows, columns=["o", "h", "l", "c"], index=idx)


def test_entry_costs_and_risk(book):
    p = book.open("BTC", 1, 10, 100.0, NOW, stop=95.0)
    assert p.entry_px == pytest.approx(100 * (1 + SLIPPAGE))
    assert book.cash == pytest.approx(10_000 - 10 * p.entry_px * PERP_TAKER)
    assert p.risk_usd == pytest.approx(10 * (p.entry_px - 95.0))


def test_stop_fills_at_stop_minus_slippage(book):
    p = book.open("BTC", 1, 10, 100.0, NOW, stop=95.0, target=110.0)
    book._walk_bars(p, bars([[100, 101, 94, 96]]), NOW)
    assert not book.positions
    row = pd.read_csv(book.trades_path).iloc[0]
    assert row.exit_reason == "stop"
    assert row.exit_px == pytest.approx(95 * (1 - SLIPPAGE))
    assert row.r_multiple < -1      # a full stop costs a bit more than 1R after fees


def test_gap_through_stop_fills_at_open(book):
    p = book.open("BTC", 1, 10, 100.0, NOW, stop=95.0)
    book._walk_bars(p, bars([[90, 91, 88, 89]]), NOW)
    row = pd.read_csv(book.trades_path).iloc[0]
    assert row.exit_reason == "stop gap" and row.exit_px == pytest.approx(90 * (1 - SLIPPAGE))


def test_bar_touching_both_counts_as_stop(book):
    p = book.open("BTC", -1, 10, 100.0, NOW, stop=105.0, target=90.0)
    book._walk_bars(p, bars([[100, 106, 89, 100]]), NOW)
    assert pd.read_csv(book.trades_path).iloc[0].exit_reason == "stop"


def test_target_and_mfe(book):
    p = book.open("BTC", 1, 10, 100.0, NOW, stop=95.0, target=110.0)
    book._walk_bars(p, bars([[100, 104, 99, 103], [103, 111, 102, 110]]), NOW)
    row = pd.read_csv(book.trades_path).iloc[0]
    assert row.exit_reason == "target" and row.r_multiple > 1.9


def test_funding_sign(book, monkeypatch):
    long_ = book.open("BTC", 1, 10, 100.0, NOW)
    short = book.open("BTC", -1, 10, 100.0, NOW)
    t = long_.last_funding_ms + 3_600_000
    monkeypatch.setattr(paper.hl, "funding_history", lambda coin, start: [(t, 0.0001)])
    book.accrue_funding(NOW)
    assert long_.funding == pytest.approx(-0.1) and short.funding == pytest.approx(0.1)
    book.accrue_funding(NOW)                     # the same hour is never booked twice
    assert long_.funding == pytest.approx(-0.1)


def test_group_legs_close_together(book):
    book.open("@1", 1, 1, 100.0, NOW, kind="spot", group="g")
    perp = book.open("BTC", -1, 1, 100.0, NOW, group="g", stop=140.0)
    book.close(perp, NOW, "test")
    assert not book.positions
    assert len(pd.read_csv(book.trades_path)) == 2


def test_state_round_trip(book, tmp_path):
    book.open("BTC", 1, 2, 100.0, NOW, stop=90.0)
    book.strategy_state["x"] = 1
    book.save()
    b2 = Book("t", str(tmp_path), 10_000)
    assert len(b2.positions) == 1 and b2.strategy_state["x"] == 1 and b2.cash == pytest.approx(book.cash)


def test_stop_never_loosens(book):
    p = book.open("BTC", 1, 1, 100.0, NOW, stop=95.0)
    book.set_stop(p, 97.0)
    book.set_stop(p, 90.0)
    assert p.stop == 97.0
