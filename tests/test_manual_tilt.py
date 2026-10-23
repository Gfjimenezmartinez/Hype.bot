"""check_manual_tilt (2026-10-23): alert-only guards for manual trading,
modeled on the ZEC 10/21 sequence. Fake broker, no network."""
import importlib
import types

import pytest

le = importlib.import_module("30_live_executor")

T0 = 1_792_000_000_000 - 1_792_000_000_000 % 86_400_000 + 13 * 3_600_000   # 13:00 UTC on some day
MIN = 60_000


def _fill(coin, d, t, oid, px=1300.0, sz=1.0, pnl=0.0, fee=0.5):
    return {"coin": coin, "dir": d, "time": t, "oid": oid, "px": str(px), "sz": str(sz),
            "closedPnl": str(pnl), "fee": str(fee)}


class FakeBroker:
    account_address = "0xabc"

    def __init__(self, fills, kinds, equity=1000.0):
        self._fills, self._equity = fills, equity
        hist = [{"order": {"oid": oid, "orderType": ot, "tif": tif}} for oid, (ot, tif) in kinds.items()]
        self.info = types.SimpleNamespace(
            user_fills_by_time=lambda addr, start, end=None: [f for f in fills if start <= f["time"] <= (end or 1e18)],
            historical_orders=lambda addr: hist)

    def get_equity(self):
        return self._equity


MANUAL, STOP, BOT = ("Market", "FrontendMarket"), ("Stop Market", "None"), ("Limit", "Gtc")


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    monkeypatch.setattr(le, "_tilt_seen", set())
    monkeypatch.setattr(le, "_tilt_order_cache", {"ts": 0.0, "kinds": {}})
    sent = []
    monkeypatch.setattr(le, "send_alert", sent.append)
    return sent


def test_manual_reentry_after_stop_alerts_once(_fresh, capsys):
    fills = [_fill("ZEC", "Close Short", T0, 1, pnl=-30),          # stop fires (in two pieces)
             _fill("ZEC", "Close Short", T0 + 1000, 2, pnl=-10),
             _fill("ZEC", "Open Short", T0 + 47_000, 3, sz=6.7)]    # re-short 47s later
    b = FakeBroker(fills, {1: STOP, 2: STOP, 3: MANUAL})
    le.check_manual_tilt(b, {}, live=True, now_ms=T0 + 2 * MIN)
    le.check_manual_tilt(b, {}, live=True, now_ms=T0 + 4 * MIN)    # next pass: no repeat
    out = capsys.readouterr().out
    assert out.count("manual re-entry") == 1
    assert "47s after" in out
    assert sum("re-entry" in m for m in _fresh) == 1


def test_bot_reentry_and_late_manual_reentry_do_not_alert(_fresh):
    fills = [_fill("ZEC", "Close Short", T0, 1),
             _fill("ZEC", "Open Short", T0 + MIN, 2),                       # bot's own limit entry
             _fill("ZEC", "Open Short", T0 + (le.TILT_REENTRY_MINUTES + 1) * MIN, 3)]   # manual, too late
    b = FakeBroker(fills, {1: STOP, 2: BOT, 3: MANUAL})
    le.check_manual_tilt(b, {}, live=True, now_ms=T0 + 40 * MIN)
    assert not any("re-entry" in m for m in _fresh)


def test_manual_close_is_not_a_stop(_fresh):
    fills = [_fill("ZEC", "Close Short", T0, 1), _fill("ZEC", "Open Short", T0 + MIN, 2)]
    b = FakeBroker(fills, {1: MANUAL, 2: MANUAL})                   # user closed by hand, then reopened
    le.check_manual_tilt(b, {}, live=True, now_ms=T0 + 5 * MIN)
    assert not any("re-entry" in m for m in _fresh)


def test_gross_above_3x_equity_alerts(_fresh):
    b = FakeBroker([], {}, equity=800.0)
    pos = {"ZEC": {"position_value": -6900.0}, "ETH": {"position_value": 300.0}}
    le.check_manual_tilt(b, pos, live=True, now_ms=T0)
    assert any("9.0x equity" in m and "ZEC $6,900" in m for m in _fresh)
    _fresh.clear()
    le.check_manual_tilt(b, {"ZEC": {"position_value": 2000.0}}, live=True, now_ms=T0 + 3_600_000)
    assert not _fresh                                                # 2.5x -- fine


def test_daily_loss_steps_alert_once_each(_fresh):
    fills = [_fill("ZEC", "Close Short", T0, 1, pnl=-55, fee=0)]
    b = FakeBroker(fills, {1: MANUAL}, equity=1000.0)
    le.check_manual_tilt(b, {}, live=True, now_ms=T0 + MIN)
    assert sum("past the 5% line" in m for m in _fresh) == 1
    fills.append(_fill("ZEC", "Close Short", T0 + 2 * MIN, 2, pnl=-60, fee=0))
    le.check_manual_tilt(b, {}, live=True, now_ms=T0 + 3 * MIN)
    assert sum("past the 5% line" in m for m in _fresh) == 1        # not repeated
    assert sum("past the 10% line" in m for m in _fresh) == 1


def test_yesterdays_losses_do_not_count(_fresh):
    fills = [_fill("ZEC", "Close Short", T0 - 14 * 3_600_000, 1, pnl=-500, fee=0)]   # previous UTC day
    b = FakeBroker(fills, {1: MANUAL})
    le.check_manual_tilt(b, {}, live=True, now_ms=T0)
    assert not any("line" in m for m in _fresh)


def test_dry_run_prints_but_never_sends(_fresh, capsys):
    b = FakeBroker([], {}, equity=100.0)
    le.check_manual_tilt(b, {"ZEC": {"position_value": 1000.0}}, live=False, now_ms=T0)
    assert "[tilt]" in capsys.readouterr().out and not _fresh


def test_never_raises(_fresh, capsys):
    b = FakeBroker([], {})
    b.info.user_fills_by_time = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("429"))
    le.check_manual_tilt(b, {}, live=True, now_ms=T0)
    assert "check skipped" in capsys.readouterr().out
