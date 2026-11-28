"""
Entry/position guards added 2026-11-21 after the Nov 21 UTC session
(ETH/USELESS daily_breakout shorts: +$5.93 on the first entries, -$14.98
on three re-entries into the 06:30 UTC V-squeeze).

All functions return (blocked: bool, reason: str) and fail OPEN (never
block on their own errors), same contract as risk_guards.py.

1. check_daily_signal_once  -- a daily_breakout signal judges YESTERDAY's
   closed bar, so it stays "on" all day and re-fired every time the 2h
   cooldown ran out. Clean-epoch record: first entries 3/3 +$11.19,
   re-entries within 24h 1/4 -$13.24. One trade per coin/direction/signal
   per UTC day.
2. check_spike_squeeze      -- price-action squeeze guard (the existing
   squeeze guard only reads FUNDING crowding). Pure candle backtest, 20
   traded perps, ~200 days of 1h bars: after a 1h up-move above the coin's
   own trailing-30d 99th percentile that follows a >=3% 24h drop, price
   kept rising +0.55% over 4h / +0.84% over 8h (n=288, up 62%, day-
   clustered t=2.4 at 8h, positive in both halves). No edge without the
   prior drop, so the guard requires it. Blocks new SHORTs for 8h after
   such a spike; also used to close a LOSING open short.
3. check_chop_er            -- promotes the 2026-10-05 shadow ER filter to
   live. Clean epoch: entries it flagged lost -$7.21 over 11 trades
   (-0.20R avg) vs -0.05R for the rest. Leaning, not proven -- re-check
   once ~30 flagged entries exist.
"""
import numpy as np
import pandas as pd

import factor_library
from data_loader import fetch_intraday

SPIKE_QUANTILE = 0.99          # 1h return above the coin's own trailing quantile...
SPIKE_LOOKBACK_BARS = 720      # ...over the last 30 days of 1h bars
SPIKE_PRIOR_DROP = -0.03       # ...that follows at least a 3% drop over the prior 24h
SPIKE_BLOCK_HOURS = 8          # continuation measured over 4-8h, fades by 24h
ER_LIVE_MIN = 0.2              # same threshold as the shadow log's "chop" bucket
ER_WINDOW = 10                 # 1h bars


def _utc_now():
    return pd.Timestamp.now(tz="UTC").tz_localize(None)


def check_daily_signal_once(coin, direction, signal_type, log_df, as_of=None,
                            strategy=None, include_shadow=False):
    """Block a daily_breakout entry if this coin already had a FILLED
    daily_breakout trade in the same direction since today's UTC midnight
    (= the same daily signal bar). Unfilled/cancelled brackets don't count.

    strategy="meanrevert" (2026-11-26): same rule for meanrevert entries,
    whose signals are judged on yesterday's closed daily bar since that date
    (17_trade_planner.generate_plan) and so also stay on all day.
    include_shadow (2026-11-26): also count status SHADOW rows (a --shadow
    run's would-be entries never get realized_pnl in this log, so the guard
    never fired there -- VVV daily_breakout LONG 11/26 re-entered at 08:01
    after the 00:44 entry stopped out at -1.05R). Pass True only from a
    shadow run, so paper entries never block real ones."""
    try:
        if log_df is None or log_df.empty:
            return False, ""
        meanrevert = strategy == "meanrevert"
        if not meanrevert and signal_type != "daily_breakout":
            return False, ""
        now = as_of if as_of is not None else _utc_now()
        day_start = now.normalize()
        df = log_df
        need = {"coin", "direction", "timestamp"} | ({"strategy"} if meanrevert else {"signal_type"})
        if not need <= set(df.columns):
            return False, ""
        origin = df["origin"].fillna("bot_entry") if "origin" in df.columns else "bot_entry"
        ts = pd.to_datetime(df["timestamp"], format="mixed", errors="coerce")
        filled = pd.Series(False, index=df.index)
        if "realized_pnl" in df.columns:
            filled |= df["realized_pnl"].notna()
        if "closed" in df.columns:
            filled &= df["closed"].fillna(False).astype(bool)
        if include_shadow and "status" in df.columns:
            filled |= df["status"] == "SHADOW"
        same_signal = (df["strategy"] == "meanrevert") if meanrevert else (df["signal_type"] == "daily_breakout")
        m = ((df["coin"] == coin) & (df["direction"] == direction)
             & same_signal & (origin == "bot_entry")
             & (ts >= day_start) & filled)
        if m.any():
            first = ts[m].min()
            label = "meanrevert" if meanrevert else "daily_breakout"
            return True, (f"already traded today's {direction} {label} on {coin} "
                          f"(opened {first:%H:%M} UTC) -- one trade per daily signal")
        return False, ""
    except Exception:
        return False, ""


def _spike_events(df_1h):
    """Boolean Series: bar is the first bar of a qualifying up-spike."""
    c = df_1h["close"]
    r = np.log(c / c.shift(1))
    thr = r.rolling(SPIKE_LOOKBACK_BARS, min_periods=300).quantile(SPIKE_QUANTILE).shift(1)
    prior24 = np.log(c.shift(1) / c.shift(25))
    ev = (r > thr) & (prior24 < SPIKE_PRIOR_DROP)
    return ev, r, thr


def recent_spike(coin, within_hours, as_of=None):
    """(bar_time, return, threshold) of the latest qualifying up-spike within
    the last `within_hours` (the still-forming bar counts), else None."""
    try:
        df = fetch_intraday(f"{coin}/USDC:USDC", interval="1h",
                            limit=SPIKE_LOOKBACK_BARS + 60, use_cache=False)
        if df is None or len(df) < 330:
            return None
        ev, r, thr = _spike_events(df)
        now = as_of if as_of is not None else _utc_now()
        recent = ev[(ev.index >= now.floor("h") - pd.Timedelta(hours=within_hours)) & (ev.index <= now)]
        if not recent.any():
            return None
        t = recent[recent].index[-1]
        return t, float(r.loc[t]), float(thr.loc[t])
    except Exception:
        return None


def check_spike_squeeze(coin, direction, as_of=None):
    """Block a SHORT if a qualifying 1h up-spike happened within the last
    SPIKE_BLOCK_HOURS. LONGs pass untouched (the mirror case was not tested)."""
    if direction != "SHORT":
        return False, ""
    hit = recent_spike(coin, SPIKE_BLOCK_HOURS, as_of)
    if hit is None:
        return False, ""
    t, ret, thr = hit
    return True, (f"price squeeze: 1h move {ret:+.1%} at {t:%m-%d %H:00} UTC beat {coin}'s own 30d q99 "
                  f"({thr:+.1%}) right after a >=3% 24h drop; no new shorts for {SPIKE_BLOCK_HOURS}h "
                  f"(continuation study: +0.84%/8h)")


def check_chop_er(coin, direction=None):
    """Block an entry when the 1h/10-bar Kaufman efficiency ratio is below
    ER_LIVE_MIN (chop). Uses closed bars only."""
    try:
        df = fetch_intraday(f"{coin}/USDC:USDC", interval="1h", limit=40, use_cache=False)
        if df is None or len(df) < ER_WINDOW + 2:
            return False, ""
        er = factor_library.efficiency_ratio(df["close"].iloc[:-1], ER_WINDOW)
        if er is not None and er < ER_LIVE_MIN:
            return True, f"chop: 1h ER {er:.2f} < {ER_LIVE_MIN} (efficiency-ratio filter, live since 2026-11-21)"
        return False, ""
    except Exception:
        return False, ""
