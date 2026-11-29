"""firm/feed.py (added 2026-11-29): bot books -> firm targets, hedge scaled by exposure."""
import pytest

from firm import feed, allocator


def state(positions, cash=10_000.0):
    return {"cash": cash, "positions": positions}


def pos(coin, side, qty, px):
    return {"coin": coin, "side": side, "qty": qty, "entry_px": px, "stop": None}


def test_flat_book_gets_no_hedge():
    t, eq = feed.bot_targets(state([]), {"BTC": 60_000.0}, beta=-0.6, gross_avg=0.5)
    assert t == {} and eq == 10_000


def test_targets_are_signed_marks_and_hedge_scales_with_exposure():
    prices = {"BTC": 60_000.0, "SOL": 110.0}
    st = state([pos("SOL", -1, 10.0, 100.0)])                     # short $1,100 at the mark, -$100 open loss
    t, eq = feed.bot_targets(st, prices, beta=-0.6, gross_avg=0.2)
    assert eq == pytest.approx(9_900)
    assert t["SOL"]["notional"] == pytest.approx(-1_100)
    scale = (1_100 / 9_900) / 0.2
    assert t["BTC"]["notional"] == pytest.approx(0.6 * 9_900 * scale)   # short-alt bot (beta < 0) -> long BTC
    assert feed.bot_targets(st, prices, beta=-0.6)[0].keys() == {"SOL"}   # unknown average -> no hedge


def test_allocator_scales_published_books_by_alpha_weight():
    books = {"bA": {"equity": 10_000, "targets": {"ETH": {"notional": 2_000, "ref_px": 1.0}}}}
    net, _, _ = allocator.allocate(books, {"bA": 0.25}, 10_000)
    assert net["ETH"] == pytest.approx(500)
