"""b20 -- Short the first daily close below a swing-low support, bear regime only (BTC, ETH).

From the parent's support_break_scenarios.py study (2026-11-24, Bitstamp daily
since 2011): rule A "short the first close below support" on BTC+ETH in bear
regimes: n=83, win 53%, +2.5% avg net of 0.10% cost, +0.45R, profit factor
1.96 (BTC +0.37R n=43, ETH +0.54R n=40). Rules copied unchanged:

  Regime  close < 200-day average AND >= 40% below the all-time closing high.
  Level   swing low = a daily low that is the lowest of the 11 bars centred
          on it (5 each side), formed 10-180 days ago, with no close below
          it since it formed.
  Event   the last closed day closed below such a level and the day before
          closed at/above it (the highest level broken counts); at most one
          event per coin per 5 days.
  Trade   SHORT at the next price (= that close). Stop = level x 1.02,
          target = entry x 0.90, 30-day time stop.
  Size    1% equity risk x optimal control, 1 position per coin.
The all-time high comes from Hyperliquid's daily history (BTC/ETH tops of
Oct/Aug 2025 are inside it).
"""
import numpy as np
import pandas as pd

CONFIG = {"start_equity": 10_000, "cycle": "1d", "cycle_offset_s": 420,
          "coins": ["BTC", "ETH"], "history_d": 1500, "pivot_w": 5, "min_age_d": 10, "max_age_d": 180,
          "ma_d": 200, "bear_dd": -0.40, "stop_above_level": 1.02, "target_pct": 0.10, "hold_d": 30,
          "event_gap_d": 5, "risk_pct": 0.01}


def bear(close, ma_d=200, dd=-0.40):
    """Pure: is the LAST bar in the study's bear regime?"""
    c = pd.Series(np.asarray(close, float))
    if len(c) < ma_d:
        return False
    return bool(c.iloc[-1] < c.rolling(ma_d).mean().iloc[-1] and c.iloc[-1] / c.cummax().iloc[-1] - 1 <= dd)


def broken_level(low, close, cfg):
    """Pure: the highest unbroken swing low the LAST close just broke, else None.
    low/close: arrays of closed daily bars, oldest first."""
    lo, cl = np.asarray(low, float), np.asarray(close, float)
    w, i = cfg["pivot_w"], len(cl) - 1
    if i < cfg["max_age_d"] + 2 * w + 2:
        return None
    s = pd.Series(lo)
    is_piv = (s == s.rolling(2 * w + 1, center=True).min()).values
    hits = []
    for j in range(i - cfg["max_age_d"], i - cfg["min_age_d"] + 1):
        if not is_piv[j]:
            continue
        v = lo[j]
        if cl[j + 1:i].min() >= v and cl[i] < v <= cl[i - 1]:
            hits.append(v)
    return max(hits) if hits else None


def on_cycle(ctx):
    cfg, book = ctx.cfg, ctx.book
    last = ctx.state.setdefault("last_event", {})
    prices = ctx.hl.mids()
    for coin in cfg["coins"]:
        df = ctx.candles(coin, "1d", cfg["history_d"])
        if len(df) < cfg["ma_d"] + 10:
            continue
        day = df.index[-1]
        if not bear(df["c"].values, cfg["ma_d"], cfg["bear_dd"]):
            continue
        lv = broken_level(df["l"].values, df["c"].values, cfg)
        if lv is None:
            continue
        prev = last.get(coin)
        if prev and (day - pd.Timestamp(prev)).days < cfg["event_gap_d"]:
            continue
        last[coin] = str(day.date())
        px = prices.get(coin)
        if not px:
            continue
        stop, target = lv * cfg["stop_above_level"], px * (1 - cfg["target_pct"])
        if stop <= px:
            ctx.log.info("skip %s: already back above the stop (px %.6g, stop %.6g)", coin, px, stop)
            continue
        m, s = ctx.emit(coin, -1, px, stop, cfg["risk_pct"], target=target, time_stop_h=24 * cfg["hold_d"],
                        tag="support_break", meta={"level": round(lv, 6), "close": float(df["c"].iloc[-1])},
                        main=not book.holds(coin))
        ctx.log.info("SIGNAL SHORT %s close %.6g broke support %.6g; px=%.6g stop=%.6g target=%.6g main=%s shadow=%s",
                     coin, df["c"].iloc[-1], lv, px, stop, target, bool(m), bool(s))
