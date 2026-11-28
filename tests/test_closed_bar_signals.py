"""2026-11-26: signals judged on closed bars only; one meanrevert entry per
daily signal; the one-per-signal guard sees shadow entries in a shadow run."""
import importlib

import numpy as np
import pandas as pd

import data_loader as dl
import entry_guards as g


def _daily(last_open, n=200, seed=0):
    idx = pd.date_range(end=last_open, periods=n, freq="D")
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.02, n)))
    df = pd.DataFrame({"open": close, "high": close * 1.01, "low": close * 0.99, "close": close,
                       "volume": 1.0}, index=idx)
    df["log_return"] = np.log(df["close"]).diff()
    return df.dropna()


def test_drop_forming_bar_only_drops_todays_bar():
    today = pd.Timestamp.now(tz="UTC").tz_localize(None).normalize()
    live = _daily(today)
    assert len(dl.drop_forming_bar(live)) == len(live) - 1
    hist = _daily(today - pd.Timedelta(days=30))
    assert len(dl.drop_forming_bar(hist)) == len(hist)
    h1 = pd.DataFrame({"close": [1.0, 2.0]},
                      index=[pd.Timestamp.now(tz="UTC").tz_localize(None).floor("h") - pd.Timedelta(hours=1),
                             pd.Timestamp.now(tz="UTC").tz_localize(None).floor("h")])
    assert len(dl.drop_forming_bar(h1, "1h")) == 1
    assert dl.drop_forming_bar(None) is None


def test_planner_signals_ignore_the_forming_bar():
    tp = importlib.import_module("17_trade_planner")
    today = pd.Timestamp.now(tz="UTC").tz_localize(None).normalize()
    base = _daily(today - pd.Timedelta(days=1), n=400)
    spiked = pd.concat([base, base.iloc[[-1]].set_axis([today])])
    spiked.loc[today, ["close", "high", "low", "open"]] = base["close"].iloc[-1] * 0.6   # -40% partial day
    spiked["log_return"] = np.log(spiked["close"]).diff()
    with tp.override_flags(ML_AVAILABLE=False, WALKFORWARD_MODEL_SELECTION=False):
        a = tp.generate_plan("TEST", base)
        b = tp.generate_plan("TEST", spiked)
    assert a["regime"] == b["regime"]
    assert np.isclose(a["fc_total"], b["fc_total"])
    assert b["price"] == spiked["close"].iloc[-1]        # entry anchor is still the latest price


def _log(rows):
    base = dict(origin="bot_entry", direction="SHORT", coin="XLM", strategy="meanrevert",
                signal_type=np.nan, closed=True, realized_pnl=-3.0, status="FILLED")
    return pd.DataFrame([{**base, **r} for r in rows])


def test_meanrevert_one_entry_per_day():
    now = pd.Timestamp("2026-11-26 15:00")
    log = _log([{"timestamp": "2026-11-26T03:44:00"}])
    assert g.check_daily_signal_once("XLM", "SHORT", None, log, as_of=now, strategy="meanrevert")[0]
    assert not g.check_daily_signal_once("XLM", "LONG", None, log, as_of=now, strategy="meanrevert")[0]
    old = _log([{"timestamp": "2026-11-25T03:44:00"}])
    assert not g.check_daily_signal_once("XLM", "SHORT", None, old, as_of=now, strategy="meanrevert")[0]
    # without strategy= the old daily_breakout-only behaviour is unchanged
    assert not g.check_daily_signal_once("XLM", "SHORT", None, log, as_of=now)[0]


def test_shadow_entries_count_only_in_shadow_runs():
    now = pd.Timestamp("2026-11-26 08:01")
    log = pd.DataFrame([dict(origin="bot_entry", direction="LONG", coin="VVV", strategy="momentum",
                             signal_type="daily_breakout", closed=False, realized_pnl=np.nan,
                             status="SHADOW", timestamp="2026-11-26T00:44:03")])
    assert g.check_daily_signal_once("VVV", "LONG", "daily_breakout", log, as_of=now, include_shadow=True)[0]
    assert not g.check_daily_signal_once("VVV", "LONG", "daily_breakout", log, as_of=now)[0]


# 2026-11-27: the other live daily-data readers judge closed bars too.

def _extreme_last_week(end, n=420, jump=0.25, seed=3):
    """Calm daily path whose last 7 CLOSED days carry a +25% move."""
    rng = np.random.default_rng(seed)
    r = rng.normal(0, 0.01, n)
    r[-7:] = jump / 7
    idx = pd.date_range(end=end, periods=n, freq="D")
    df = pd.DataFrame({"close": 100 * np.exp(np.cumsum(r))}, index=idx)
    df["log_return"] = np.log(df["close"]).diff()
    return df


def test_weekly_gate_does_not_depend_on_the_weekday(monkeypatch):
    le = importlib.import_module("30_live_executor")
    monkeypatch.setattr(dl, "SYMBOLS", {"BTC": "BTC/USDC:USDC"})
    monkeypatch.setattr(dl, "COMMON_SYMBOLS", {})
    for k in range(7):                                    # same setup ending on each weekday
        df = _extreme_last_week(pd.Timestamp("2026-06-01") + pd.Timedelta(days=k))
        monkeypatch.setattr(dl, "fetch_ohlcv", lambda symbol, period_days=400, _d=df: _d)
        assert le._weekly_fade_confirmed("BTC", "high") is True, df.index[-1].day_name()


def test_weekly_gate_ignores_the_forming_bar(monkeypatch):
    le = importlib.import_module("30_live_executor")
    monkeypatch.setattr(dl, "SYMBOLS", {"BTC": "BTC/USDC:USDC"})
    monkeypatch.setattr(dl, "COMMON_SYMBOLS", {})
    today = pd.Timestamp.now(tz="UTC").tz_localize(None).normalize()
    closed = _extreme_last_week(today - pd.Timedelta(days=1))
    crash = pd.concat([closed, closed.iloc[[-1]].set_axis([today])])
    crash.loc[today, "close"] = closed["close"].iloc[-1] * 0.5           # partial-day -50%
    for df in (closed, crash):
        monkeypatch.setattr(dl, "fetch_ohlcv", lambda symbol, period_days=400, _d=df: _d)
        assert le._weekly_fade_confirmed("BTC", "high") is True


def test_ml_intraday_prediction_drops_forming_bar(monkeypatch):
    m25 = importlib.import_module("25_ml_forecast_signal")
    now_h = pd.Timestamp.now(tz="UTC").tz_localize(None).floor("h")
    df = pd.DataFrame({"close": np.arange(1.0, 301.0)}, index=pd.date_range(end=now_h, periods=300, freq="h"))
    seen = {}
    monkeypatch.setattr(m25, "get_cached_best_timeframe", lambda s: "1h")
    monkeypatch.setattr(m25, "fetch_intraday", lambda *a, **k: df)
    monkeypatch.setattr(m25, "fetch_funding_history", lambda s: None)
    monkeypatch.setattr(m25, "get_ml_signal", lambda d: (seen.__setitem__("d", d), {})[1])
    monkeypatch.setattr(m25, "MIN_ROWS", 10)
    m25.get_best_ml_signal("BTC/USDC:USDC")
    assert seen["d"].index[-1] == now_h - pd.Timedelta(hours=1)
