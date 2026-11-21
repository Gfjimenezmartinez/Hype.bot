"""
Regression tests for 2026-07-31's win-rate/P&L stats fixes:

1. `closed=True` alone isn't proof of a real, P&L-bearing trade -- a row
   corrected to closed=True for a bookkeeping reason (e.g. "this coin
   actually belongs to a sibling profile") has no realized_pnl, and
   NaN > 0 silently counted it as a losing trade, inflating both the
   trade count and the win-rate denominator. Both
   30_live_executor.py::compute_track_record_breakdown() and
   29_live_accuracy_check.py::summarize_live_performance() now require a
   real realized_pnl value, not just closed=True.

2. The automated/manual origin split used to be binary (bot_entry vs
   adopted), which meant a position genuinely opened by a SIBLING profile
   sharing the same account (e.g. aggressive opening a coin main later saw
   as "adopted") got bucketed as "manual" even though it was 100%
   automated -- just not by this profile's own decision-making. Confirmed
   real: aggressive's own log had 3 closed trades (ETH, ADA, TAO) that
   were actually main's positions, misclassified this way. Fixed with a
   third `origin="adopted_sibling"` bucket.
"""
import importlib

import pandas as pd
import pytest

live_executor = importlib.import_module("30_live_executor")
accuracy_check = importlib.import_module("29_live_accuracy_check")


def _row(coin, origin, closed, realized_pnl, mode="LIVE", status="PLACED"):
    return {"mode": mode, "coin": coin, "ticker": coin, "status": status,
            "origin": origin, "closed": closed, "realized_pnl": realized_pnl}


def test_compute_track_record_breakdown_excludes_closed_rows_with_no_pnl():
    log_df = pd.DataFrame([
        _row("BTC", "bot_entry", True, 10.0),
        _row("AAVE", "adopted", True, None),   # bookkeeping correction, not a real trade
    ])
    breakdown = live_executor.compute_track_record_breakdown(log_df)
    assert breakdown["combined"]["n_trades"] == 1
    assert breakdown["combined"]["total_pnl"] == pytest.approx(10.0)


def test_compute_track_record_breakdown_three_way_origin_split():
    log_df = pd.DataFrame([
        _row("BTC", "bot_entry", True, 10.0),
        _row("ETH", "bot_entry", True, -5.0),
        _row("ADA", "adopted_sibling", True, 2.49),
        _row("XYZ", "adopted", True, -1.0),
    ])
    breakdown = live_executor.compute_track_record_breakdown(log_df)
    assert breakdown["combined"]["n_trades"] == 4
    assert breakdown["by_origin"]["automated (this bot)"]["n_trades"] == 2
    assert breakdown["by_origin"]["automated (sibling profile)"]["n_trades"] == 1
    assert breakdown["by_origin"]["automated (sibling profile)"]["total_pnl"] == pytest.approx(2.49)
    assert breakdown["by_origin"]["manual/unknown"]["n_trades"] == 1


def test_all_bot_summary_counts_main_book_and_executed_alt_packages():
    log_df = pd.DataFrame([
        _row(f"CORE{i}", "bot_entry", True, pnl)
        for i, pnl in enumerate([1.0, -0.5, 0.25, -0.25, 0.5, -0.5, 1.0, -0.5, 0.75])
    ])
    breakdown = live_executor.compute_track_record_breakdown(log_df)
    alt_summary = {"n_trades": 1, "n_wins": 0, "total_pnl": -1.627074}

    summary = live_executor._all_bot_realized_summary(breakdown, alt_summary)

    assert summary["n_trades"] == 10
    assert summary["n_wins"] == 5
    assert summary["total_pnl"] == pytest.approx(0.122926)


def test_compute_track_record_breakdown_none_when_nothing_closed():
    log_df = pd.DataFrame([_row("BTC", "bot_entry", False, None, status="SL_ONLY")])
    assert live_executor.compute_track_record_breakdown(log_df) is None


def test_compute_track_record_breakdown_none_on_empty_log():
    assert live_executor.compute_track_record_breakdown(pd.DataFrame()) is None


def test_summarize_live_performance_excludes_closed_rows_with_no_pnl():
    log_df = pd.DataFrame([
        _row("BTC", "bot_entry", True, 10.0),
        _row("AAVE", "adopted", True, None),
    ])
    summary, closed, open_pos, unprotected, errors = accuracy_check.summarize_live_performance(log_df)
    assert summary["n_closed"] == 1
    assert summary["total_pnl"] == pytest.approx(10.0)
