"""68_short_squeeze.py + its alt_executor/report wiring (2026-10-27).
No network: candles/funding are synthetic, the broker is test_alt_executor's fake."""
import importlib

import numpy as np
import pandas as pd
import pytest

import alt_executor as ax
from tests.test_alt_executor import FakeBroker

sq = importlib.import_module("68_short_squeeze")
report = importlib.import_module("alt_strategy_report")

LIQUID = {"dayNtlVlm": "5e7", "funding": "-0.0002", "openInterest": "1000"}


def _bars(n=26, hi=110.0, lo=100.0, last=105.0, start="2026-10-27"):
    idx = pd.date_range(start, periods=n, freq="h")
    h = np.full(n, (hi + lo) / 2 + 1)
    l = np.full(n, (hi + lo) / 2 - 1)
    h[3], l[5] = hi, lo
    c = np.full(n, last)
    return pd.DataFrame({"o": c, "h": h, "l": l, "c": c}, index=idx)


def _sig(**kw):
    return {**sq.evaluate("SOL", _bars(), -0.0003, 0.95, ctx=LIQUID), **kw}


# ── signal logic ────────────────────────────────────────────────────────

def test_crowding_ranks_most_negative_highest():
    p = sq.crowding({"A": -0.001, "B": 0.0001, "C": -0.0001, "D": 0.0002})
    assert p["A"] == 1.0 and p["D"] == 0.25


def test_signal_box_stop_and_target():
    s = _sig()
    assert s["direction"] == "LONG" and s["box_hi"] == 110.0 and s["sl"] == 105.0
    assert s["tp_long"] == pytest.approx(120.0)
    assert s["crowd_pctile"] == 0.95 and s["funding_now"] == -0.0002


@pytest.mark.parametrize("f24,pct,ctx,last", [
    (0.0001, 0.95, LIQUID, 105.0),                 # funding positive -> nobody crowded short
    (-0.0003, 0.80, LIQUID, 105.0),                # negative but not top-15%
    (-0.0003, 0.95, {"dayNtlVlm": "1e6"}, 105.0),  # under the $3M liquidity floor
    (-0.0003, 0.95, LIQUID, 111.0),                # already broke out -- don't chase
])
def test_no_signal(f24, pct, ctx, last):
    assert sq.evaluate("SOL", _bars(last=last), f24, pct, ctx=ctx) is None


def test_crowding_source_switch_ranks_the_chosen_series(monkeypatch):
    """Funding pins at the +0.00125%/h baseline for small premiums, so the
    two sources can disagree; CROWDING_SOURCE picks which one is ranked and
    both are logged either way (10/28 BCH check)."""
    coins = ["BCH", "BTC", "ETH", "SOL", "XRP", "DOGE"]       # 2nd place = 5/6 < 0.85
    fund = {"BCH": 1.25e-5, "BTC": 1.25e-5, "ETH": 1.25e-5, "SOL": -3e-5, "XRP": 1.25e-5, "DOGE": 1.25e-5}
    prem = {"BCH": -9e-4, "BTC": -1e-4, "ETH": -1.2e-4, "SOL": -2e-4, "XRP": -1.5e-4, "DOGE": -2e-4}
    idx = pd.date_range("2026-10-25", periods=72, freq="h")

    def hist(coin, hours=72, field="fundingRate", **k):
        return pd.Series((prem if field == "premium" else fund)[coin], index=idx)
    monkeypatch.setattr(sq.data, "funding_history", hist)
    monkeypatch.setattr(sq.data, "perp_ctx", lambda: {c: LIQUID for c in coins})
    monkeypatch.setattr(sq.data, "candles", lambda *a, **k: _bars())
    monkeypatch.setattr(sq, "_read_oi_log", lambda: (_ for _ in ()).throw(OSError()))

    monkeypatch.setattr(sq, "CROWDING_SOURCE", "funding")
    (s,) = sq.scan(coins)
    assert s["key"] == "SOL" and s["crowding_source"] == "funding"
    assert s["premium_24h"] == pytest.approx(-2e-4)
    monkeypatch.setattr(sq, "CROWDING_SOURCE", "premium")
    (s,) = sq.scan(coins)
    assert s["key"] == "BCH" and s["funding_24h"] == pytest.approx(1.25e-5)


def test_oi_changes_from_snapshot_log():
    t = pd.Timestamp("2026-10-27 12:00")
    log = pd.DataFrame({"timestamp": [t - pd.Timedelta(hours=4), t - pd.Timedelta(hours=1), t],
                        "coin": ["SOL"] * 3, "open_interest": [100.0, 110.0, 121.0]})
    oi = sq.oi_changes("SOL", log)
    assert oi["oi_chg_1h"] == pytest.approx(0.10) and oi["oi_chg_4h"] == pytest.approx(0.21)
    assert oi["oi_chg_24h"] is None
    assert sq.oi_changes("BTC", log) == {"oi_chg_1h": None, "oi_chg_4h": None, "oi_chg_24h": None}


# ── live execution ──────────────────────────────────────────────────────

def test_sized_like_the_vbo_long_side_and_refuses_outside_box():
    legs, _ = ax.plan_package(_sig(), 1000, 0, {"SOL": 106.0})
    assert len(legs) == 1 and legs[0]["is_buy"] and legs[0]["trigger"] == 110.0
    assert legs[0]["notional"] == pytest.approx(5 / (5 / 110))
    for px in (110.5, 104.0):
        legs, why = ax.plan_package(_sig(), 1000, 0, {"SOL": px})
        assert legs is None and "box" in why


def _live(monkeypatch):
    # live entries are OFF since 2026-11-12; the lifecycle tests below exercise
    # the code path that would run if it were ever re-enabled.
    monkeypatch.setitem(ax.LIVE_ENABLED, "short_squeeze", True)


def test_live_entries_off_places_nothing():
    b = FakeBroker({"SOL": 106.0})
    assert ax.open_from_signals(b, [_sig()], live=True, busy_coins=set()) == []
    assert not any(c[0] == "stop_entry" for c in b.calls)


def test_arms_one_buy_stop_no_children(monkeypatch):
    _live(monkeypatch)
    b = FakeBroker({"SOL": 106.0})
    p = ax.open_from_signals(b, [_sig()], live=True, busy_coins=set())[0]
    entries = [c for c in b.calls if c[0] == "stop_entry"]
    assert p["status"] == "ARMED" and len(entries) == 1 and entries[0][2] is True and entries[0][4] == 110.0
    assert not any(c[0] in ("stop", "tp") for c in b.calls)


def test_dry_run_places_nothing(monkeypatch):
    _live(monkeypatch)
    b = FakeBroker({"SOL": 106.0})
    assert ax.open_from_signals(b, [_sig()], live=False, busy_coins=set()) == []
    assert not any(c[0] == "stop_entry" for c in b.calls)


def test_skips_coin_held_by_main_book(monkeypatch):
    _live(monkeypatch)
    b = FakeBroker({"SOL": 106.0})
    assert ax.open_from_signals(b, [_sig()], live=True, busy_coins={"SOL"}) == []


def test_fill_gets_sl_tp_then_time_stop(monkeypatch):
    _live(monkeypatch)
    b = FakeBroker({"SOL": 106.0})
    ax.open_from_signals(b, [_sig()], live=True, busy_coins=set())
    b.positions["SOL"] = {"szi": 2.0}
    ax.manage(b, live=True)
    p = ax.load_state()["packages"][0]
    assert p["status"] == "FILLED" and p["protected"]
    assert ("stop", "SOL", False, 2.0, 105.0) in b.calls and ("tp", "SOL", False, 2.0, 120.0) in b.calls
    st = ax.load_state()
    st["packages"][0]["filled_at"] -= 49 * 3600
    ax.save_state(st)
    ax.manage(b, live=True)
    p = ax.load_state()["packages"][0]
    assert p["status"] == "CLOSED" and p["close_reason"] == "48h time stop"


def test_expires_untriggered_after_entry_window(monkeypatch):
    _live(monkeypatch)
    b = FakeBroker({"SOL": 106.0})
    ax.open_from_signals(b, [_sig()], live=True, busy_coins=set())
    st = ax.load_state()
    st["packages"][0]["opened_at"] -= (sq.ENTRY_VALID_H + 0.1) * 3600
    ax.save_state(st)
    ax.manage(b, live=True)
    assert ax.load_state()["packages"][0]["close_reason"] == "never triggered"


# ── grading ─────────────────────────────────────────────────────────────

def _grade_with(monkeypatch, after, funding=0.0):
    sig = _sig(bar_time="2026-10-27 00:00")
    hist = pd.concat([_bars(start="2026-10-25 23:00"), after])
    monkeypatch.setattr(report.data, "candles", lambda *a, **k: hist)
    monkeypatch.setattr(report.data, "funding_history",
                        lambda *a, **k: pd.Series(funding, index=hist.index))
    return report.grade_short_squeeze(sig, sig)


def test_grader_tp_and_funding_received(monkeypatch):
    idx = pd.date_range("2026-10-27 01:00", periods=60, freq="h")
    after = pd.DataFrame({"o": 106.0, "h": 107.0, "l": 106.0, "c": 106.5}, index=idx)
    after.iloc[1, after.columns.get_loc("h")] = 111.0       # triggers at 110
    after.iloc[3, after.columns.get_loc("h")] = 121.0       # TP 120
    ret, outcome = _grade_with(monkeypatch, after)
    assert outcome == "TP" and ret == pytest.approx((120 / 110 - 1 - 2 * report.FILL) * 100)
    ret2, _ = _grade_with(monkeypatch, after, funding=-0.0001)   # shorts paying the long
    assert ret2 > ret


def test_grader_never_triggered(monkeypatch):
    idx = pd.date_range("2026-10-27 01:00", periods=60, freq="h")
    after = pd.DataFrame({"o": 106.0, "h": 107.0, "l": 106.0, "c": 106.5}, index=idx)
    assert _grade_with(monkeypatch, after) == (0.0, "never_triggered")


def test_router_registers_the_scanner():
    import ast
    src = open(importlib.import_module("67_alt_strategy_router").__file__, encoding="utf-8").read()
    assert '("short_squeeze", "68_short_squeeze")' in src
    # live entries off 2026-11-12 (0/20 shadow wins); still scanned + graded in shadow
    assert not ax.LIVE_ENABLED["short_squeeze"] and "short_squeeze" in report.GRADERS
    ast.parse(src)
