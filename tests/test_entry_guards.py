"""2026-11-21 guards: one trade per daily signal, price-squeeze, chop ER,
daily_breakout intraday reclaim, and the momentum profit lock."""
import importlib

import numpy as np
import pandas as pd
import pytest

import entry_guards as g
import majors_breakout as mb

REAL_RECENT_SPIKE = g.recent_spike
REAL_CHOP = g.check_chop_er


# ---------- one trade per daily signal ----------
def _log(rows):
    base = dict(origin="bot_entry", signal_type="daily_breakout", direction="SHORT", coin="ETH",
                closed=True, realized_pnl=4.2)
    return pd.DataFrame([{**base, **r} for r in rows])


def test_second_daily_breakout_same_day_is_blocked():
    log = _log([{"timestamp": "2026-11-21T01:19:00"}])
    blocked, why = g.check_daily_signal_once("ETH", "SHORT", "daily_breakout", log,
                                             as_of=pd.Timestamp("2026-11-21 05:43"))
    assert blocked and "one trade per daily signal" in why


def test_yesterdays_trade_or_other_direction_or_unfilled_does_not_block():
    now = pd.Timestamp("2026-11-21 05:43")
    assert not g.check_daily_signal_once("ETH", "SHORT", "daily_breakout",
                                         _log([{"timestamp": "2026-11-20T22:00:00"}]), as_of=now)[0]
    assert not g.check_daily_signal_once("ETH", "SHORT", "daily_breakout",
                                         _log([{"timestamp": "2026-11-21T01:19:00", "direction": "LONG"}]), as_of=now)[0]
    assert not g.check_daily_signal_once("ETH", "SHORT", "daily_breakout",
                                         _log([{"timestamp": "2026-11-21T01:19:00", "realized_pnl": np.nan,
                                                "closed": False}]), as_of=now)[0]
    assert not g.check_daily_signal_once("ETH", "SHORT", "ma_cross",
                                         _log([{"timestamp": "2026-11-21T01:19:00"}]), as_of=now)[0]


# ---------- price squeeze ----------
def _hourly(spike_at=None, drop_before=True, n=800, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.date_range(end="2026-11-21 08:00", periods=n, freq="h")
    r = rng.normal(0, 0.004, n)
    if spike_at is not None:
        k = idx.get_loc(pd.Timestamp(spike_at))
        if drop_before:
            r[k - 24:k] = -0.003           # ~-7% over the prior 24h
        r[k] = 0.05
    c = 100 * np.exp(np.cumsum(r))
    return pd.DataFrame({"close": c, "high": c * 1.001, "low": c * 0.999}, index=idx)


@pytest.fixture
def real_spike(monkeypatch):
    monkeypatch.setattr(g, "recent_spike", REAL_RECENT_SPIKE)


def test_spike_after_drop_blocks_short_not_long(monkeypatch, real_spike):
    monkeypatch.setattr(g, "fetch_intraday", lambda *a, **k: _hourly("2026-11-21 06:00"))
    now = pd.Timestamp("2026-11-21 08:48")
    blocked, why = g.check_spike_squeeze("ETH", "SHORT", as_of=now)
    assert blocked and "price squeeze" in why
    assert not g.check_spike_squeeze("ETH", "LONG", as_of=now)[0]


def test_spike_without_prior_drop_or_too_old_does_not_block(monkeypatch, real_spike):
    monkeypatch.setattr(g, "fetch_intraday", lambda *a, **k: _hourly("2026-11-21 06:00", drop_before=False))
    assert not g.check_spike_squeeze("ETH", "SHORT", as_of=pd.Timestamp("2026-11-21 08:48"))[0]
    monkeypatch.setattr(g, "fetch_intraday", lambda *a, **k: _hourly("2026-11-20 20:00"))
    assert not g.check_spike_squeeze("ETH", "SHORT", as_of=pd.Timestamp("2026-11-21 08:48"))[0]


def test_squeeze_guard_fails_open(monkeypatch, real_spike):
    def boom(*a, **k):
        raise RuntimeError("network")
    monkeypatch.setattr(g, "fetch_intraday", boom)
    assert g.check_spike_squeeze("ETH", "SHORT") == (False, "")


# ---------- chop ER ----------
def test_chop_blocks_and_trend_passes(monkeypatch):
    monkeypatch.setattr(g, "check_chop_er", REAL_CHOP)
    idx = pd.date_range(end="2026-11-21 08:00", periods=40, freq="h")
    chop = pd.DataFrame({"close": 100 + np.tile([1.0, -1.0], 20)}, index=idx)
    trend = pd.DataFrame({"close": 100 + np.arange(40.0)}, index=idx)
    monkeypatch.setattr(g, "fetch_intraday", lambda *a, **k: chop)
    assert g.check_chop_er("ETH")[0]
    monkeypatch.setattr(g, "fetch_intraday", lambda *a, **k: trend)
    assert not g.check_chop_er("ETH")[0]


# ---------- daily_breakout intraday reclaim ----------
def _daily(today_close, today_low, today_high=None):
    """120 quiet days, then a -7.7% high-volume breakdown day, then today's forming bar."""
    rng = np.random.default_rng(1)
    n = 120
    c = 1750 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    c[-1] = c[-2] * (1 - 0.077)
    vol = np.full(n, 1000.0); vol[-1] = 5000
    df = pd.DataFrame({"close": c, "high": c * 1.005, "low": c * 0.995, "volume": vol})
    y = float(c[-1])
    today = {"close": today_close * y, "high": (today_high or max(today_close, 1.0)) * y,
             "low": today_low * y, "volume": 800.0}
    return pd.concat([df, pd.DataFrame([today])], ignore_index=True)


def test_reclaim_blocks_reentry_after_v_reversal():
    # extended -5.3% below yesterday's close, then came all the way back (107% retraced)
    assert mb._compute_daily_breakout("ETH", _daily(1.004, 0.947, 1.005)) is None


def test_small_extension_or_shallow_retrace_still_signals():
    assert mb._compute_daily_breakout("ETH", _daily(1.002, 0.997, 1.004)) is not None   # tiny extension
    assert mb._compute_daily_breakout("ETH", _daily(0.962, 0.947, 1.001)) is not None   # 28% retraced


# ---------- momentum profit lock ----------
class _Broker:
    def __init__(self):
        self.calls = []

    def stop_loss(self, coin, is_buy, sz, px):
        self.calls.append(("SL", coin, is_buy, sz, round(px, 6)))
        return {"status": "ok", "response": {"data": {"statuses": [{"resting": {"oid": 999}}]}}}

    def cancel_order(self, coin, oid):
        self.calls.append(("CANCEL", coin, oid))
        return {"status": "ok"}

    def __getattr__(self, name):
        return lambda *a, **k: None


def _manage(r, tmp_path, monkeypatch, *, sl, peak, cur, szi, tp1_resting, sl_orig=np.nan):
    monkeypatch.setattr(r, "LOG_PATH", str(tmp_path / "log.csv"))
    monkeypatch.setattr(r, "send_alert", lambda *a, **k: None)
    e = 0.073972
    row = {c: np.nan for c in r.LOG_COLS}
    row.update(timestamp="2026-11-21T00:17:38", mode="LIVE", ticker="USELESS", coin="USELESS",
               direction="SHORT", leverage=2.9, entry_price=e, size=1210, sl1=sl, tp1=0.0709, tp2=0.0684,
               tp1_sz=605, tp2_sz=605, status="PLACED", closed=False, sl_oid=111, tp1_oid=222, tp2_oid=333,
               peak_price=peak, strategy="momentum", origin="bot_entry", signal_type="daily_breakout",
               sl_orig=sl_orig)
    pd.DataFrame([row]).to_csv(r.LOG_PATH, index=False)
    b = _Broker()
    pos = {"USELESS": {"side": "SHORT", "szi": szi, "entry_px": e, "unrealized_pnl": (e - cur) * abs(szi),
                       "margin_used": abs(szi) * e / 2.9, "position_value": abs(szi) * cur}}
    orders = [{"coin": "USELESS", "oid": 333}] + ([{"coin": "USELESS", "oid": 222}] if tp1_resting else [])
    r.manage_open_positions(b, {"momentum": {}},
                            {"momentum": (r.MOMENTUM_RATCHET_TRIGGER_PRICE_PCT, r.MOMENTUM_RATCHET_LOCK_FRACTION,
                                          r.MOMENTUM_RATCHET_MIN_STEP_PCT)},
                            open_positions=pos, open_orders=orders, live=True, squeeze_pctile_by_coin={})
    return b, pd.read_csv(r.LOG_PATH).iloc[0]


def test_momentum_profit_lock(tmp_path, monkeypatch):
    r = importlib.import_module("30_live_executor")
    e, s0 = 0.073972, 0.0776706
    risk = s0 - e
    # under 1R, TP1 resting: nothing moves, entry-time stop is recorded
    b, out = _manage(r, tmp_path, monkeypatch, sl=s0, peak=e, cur=e - 0.5 * risk, szi=-1210, tp1_resting=True)
    assert b.calls == [] and out.sl_orig == pytest.approx(s0)
    # up 1.2R: stop locks 50% of the peak move
    b, out = _manage(r, tmp_path, monkeypatch, sl=s0, peak=e, cur=e - 1.2 * risk, szi=-1210,
                     tp1_resting=True, sl_orig=s0)
    assert b.calls[0][0] == "SL" and b.calls[0][4] == pytest.approx(e - 0.5 * 1.2 * risk, rel=1e-4)
    # TP1 filled, stop already at breakeven: runner trails at 50% of the peak
    b, out = _manage(r, tmp_path, monkeypatch, sl=e, peak=0.069755, cur=0.0705, szi=-605, tp1_resting=False)
    assert b.calls[0][4] == pytest.approx(e - 0.5 * (e - 0.069755), rel=1e-4)
    assert "runner trails" in out.detail
