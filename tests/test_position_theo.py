"""
position_theo.py (2026-11-04): close-now value from walking the L2 book,
stop/TP classification, driftless TP-first probability. Read-only.
"""
import math

import position_theo as pt


def _book(bid=99.0, ask=101.0, depth=1.0):
    return {"levels": [[{"px": str(bid - i), "sz": str(depth)} for i in range(5)],
                       [{"px": str(ask + i), "sz": str(depth)} for i in range(5)]]}


def _pos(side="LONG", sz=1.0, entry=90.0):
    s = 1 if side == "LONG" else -1
    return {"szi": s * sz, "entry_px": entry, "side": side, "unrealized_pnl": s * sz * (100 - entry),
            "liquidation_px": 50.0 if side == "LONG" else 150.0}


def test_walk_book_averages_across_levels():
    px, full = pt.walk_book(_book()["levels"][0], 2.0)
    assert full and px == (99 + 98) / 2


def test_walk_book_flags_thin_book():
    _, full = pt.walk_book(_book()["levels"][0], 50.0)
    assert not full


def test_close_now_value_below_mark_for_long():
    row = pt.theo_row("X", _pos(sz=2.0), _book(), [])
    assert row["upnl_exit"] < row["upnl_mark"] and row["exit_cost"] > 0


def test_short_buys_the_asks():
    row = pt.theo_row("X", _pos("SHORT", entry=110.0), _book(), [])
    assert math.isclose(row["upnl_exit"], (110 - 101) - pt.TAKER_FEE * 101)


def test_stop_and_tp_classified_for_long():
    orders = [{"coin": "X", "side": "A", "reduceOnly": True, "isTrigger": True, "triggerPx": "95",
               "limitPx": "94", "sz": "1", "orderType": "Stop Market"},
              {"coin": "X", "side": "A", "reduceOnly": True, "isTrigger": False, "limitPx": "110",
               "sz": "0.5", "orderType": "Limit"},
              {"coin": "Y", "side": "A", "reduceOnly": True, "isTrigger": True, "triggerPx": "97",
               "limitPx": "97", "sz": "1", "orderType": "Stop Market"}]
    row = pt.theo_row("X", _pos(), _book(), orders)
    assert row["sl_px"] == 95 and row["tp_px"] == 110 and row["uncovered_sz"] == 0.5
    assert 0 < row["p_tp_first"] < 1


def test_p_target_first_matches_log_distance():
    p = pt.p_target_first(100, 90, 110)
    assert math.isclose(p, (math.log(100) - math.log(90)) / (math.log(110) - math.log(90)))
    assert math.isclose(pt.p_target_first(100, 110, 90), 1 - p)   # short: tp below, sl above
    assert pt.p_target_first(100, None, 110) is None


def test_bad_book_is_skipped_not_raised():
    def boom(c):
        raise RuntimeError("api down")
    df = pt.theo_table({"X": _pos()}, [], book_fn=boom)
    assert df.empty
