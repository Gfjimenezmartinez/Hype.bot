"""
factor_library.efficiency_ratio + 30_live_executor's shadow-only ER logger
(2026-10-05). The logger must never raise and never touch an order -- it
runs right after a real entry already succeeded.
"""
import importlib

import numpy as np
import pandas as pd
import pytest

import factor_library

live_executor = importlib.import_module("30_live_executor")


def test_straight_line_is_one():
    assert factor_library.efficiency_ratio(pd.Series(np.arange(1.0, 12.0)), 10) == pytest.approx(1.0)


def test_pure_chop_is_zero():
    # up/down alternating, ends where it started
    assert factor_library.efficiency_ratio(pd.Series([1, 2] * 5 + [1.0]), 10) == pytest.approx(0.0)


def test_partial_trend():
    # path 1->3->2->4: net 3, path 2+1+2=5
    assert factor_library.efficiency_ratio(pd.Series([1.0, 3, 2, 4]), 3) == pytest.approx(0.6)


def test_uses_only_last_n_changes():
    s = pd.Series([100.0, 1, 50] + list(np.arange(10.0, 21.0)))
    assert factor_library.efficiency_ratio(s, 10) == pytest.approx(1.0)


@pytest.mark.parametrize("closes,n", [(pd.Series([1.0, 2.0]), 5), (None, 3),
                                      (pd.Series([5.0] * 6), 5), (pd.Series([1.0, np.nan, 3.0]), 2)])
def test_degenerate_returns_none(closes, n):
    assert factor_library.efficiency_ratio(closes, n) is None


def _bars(closes):
    return pd.DataFrame({"close": closes})


def test_shadow_logger_labels_chop_as_would_block(tmp_path, monkeypatch):
    path = tmp_path / "er.csv"
    monkeypatch.setattr(live_executor, "EFFICIENCY_RATIO_SHADOW_LOG_PATH", str(path))
    chop = [1.0, 2.0] * 25 + [9.9]   # last bar = still forming, must be dropped
    monkeypatch.setattr(live_executor, "fetch_intraday", lambda *a, **kw: _bars(chop))
    live_executor._log_shadow_efficiency_ratio("X", "X", "LONG", "meanrevert", 1.0, 0.6)
    row = pd.read_csv(path).iloc[0]
    assert row["er_1h_10"] == pytest.approx(0.0)
    assert row["er_label_1h_10"] == "low" and bool(row["would_block"])


def test_shadow_logger_trend_alignment_sign(tmp_path, monkeypatch):
    path = tmp_path / "er.csv"
    monkeypatch.setattr(live_executor, "EFFICIENCY_RATIO_SHADOW_LOG_PATH", str(path))
    monkeypatch.setattr(live_executor, "fetch_intraday",
                        lambda *a, **kw: _bars(list(np.arange(1.0, 50.0))))
    live_executor._log_shadow_efficiency_ratio("X", "X", "SHORT", "momentum", 1.0, 0.7)
    row = pd.read_csv(path).iloc[0]
    assert row["er_label_1h_10"] == "high" and not bool(row["would_block"])
    assert row["aligned_1h_10"] == -1   # prior move UP, trade SHORT -> against


def test_shadow_logger_never_raises_on_fetch_failure(tmp_path, monkeypatch):
    monkeypatch.setattr(live_executor, "EFFICIENCY_RATIO_SHADOW_LOG_PATH", str(tmp_path / "er.csv"))

    def boom(*a, **kw):
        raise RuntimeError("network down")
    monkeypatch.setattr(live_executor, "fetch_intraday", boom)
    live_executor._log_shadow_efficiency_ratio("X", "X", "LONG", "meanrevert", 1.0, 0.6)
    row = pd.read_csv(tmp_path / "er.csv").iloc[0]
    assert pd.isna(row["er_1h_10"]) and not bool(row["would_block"])
