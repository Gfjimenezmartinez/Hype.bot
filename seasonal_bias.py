"""
================================================================
Seasonal Bias — Aug/Sep Weakness Dampener (BTC/ETH LONGs only)
================================================================
User's claim (2026-08-18): "September is always bad for crypto," alts
included, extending back into late August. Backtested against real
Binance daily closes 2018-2026 (Hyperliquid's own cache only goes back
~1-2 years -- nowhere near enough history to say anything about calendar
seasonality, so this pulls from Binance spot instead, independent of
data_loader's Hyperliquid exchange object).

Calendar-month pass first (Aug vs. all-other-months Welch t-test: BTC
p=0.04, ETH p=0.01 -- real, if thin-sample), then a sub-window pass to
find WHERE inside Aug/Sep the weakness actually concentrates (does the
folk Aug1-20 lull -> Aug21-Sep10 selling -> Sep11-25 capitulation
staging hold up?) -- partially. Aug 1-20 tested ~neutral both years
(BTC win 56%, ETH win 44%), so it's excluded from the active window.
Aug21-Sep25 (the merged window actually used below) is the real edge,
checked per-year rather than by calendar-month boundary (2018-2025,
current partial year excluded):

  BTC Aug21-Sep25: -0.5%, -16.9%, -7.3%, -12.6%, -12.6%, +0.7%, +3.3%,
    -3.1%  ->  n=8, down 6/8 (75%), mean -6.1%
  ETH Aug21-Sep25: -21.9%, -9.3%, -9.3%, -9.4%, -20.0%, -4.8%, -1.9%,
    -8.3%  ->  n=8, down 8/8 (100%) -- every single year, mean -10.6%
  Split-half check (2018-21 vs 2022-25) so this isn't one lucky/unlucky
  year driving it: BTC 0% win first half / 50% second half (still net
  negative both), ETH 0% win BOTH halves. Consistent across the full
  sample, not concentrated in one outlier year.

So the active window below is Aug 21 - Sep 25, not the full folk
Aug1-Sep30 range -- Aug 1-20 didn't show a real edge on this data and
dampening it would just be matching the narrative instead of the
numbers.

Scope is deliberately BTC/ETH only. SOL/AVAX/LINK/XRP/BNB showed NO
consistent Aug/Sep downside over the same period -- several had
POSITIVE means and higher Sep win rates than BTC/ETH (SOL 83%, XRP
63%, AVAX 60%). Applying this suite-wide the way the alt-amplification
folk claim suggests would be fitting a story that this data contradicts.

Deliberately LONG-side only, not a SHORT boost: the down-skew evidence
supports leaning against new BTC/ETH longs, not fabricating a case for
sizing up shorts off the same thin sample -- that would be a second,
unvalidated bet stacked on the first.

This is a SOFT dampener (raise the bar / trim size), never a hard block
-- n=8-9 non-independent years across very different regimes (2018 bear,
2021 bull, 2022 bear, 2023-25 bull) is real signal but too thin to hard-
code a "don't trade" rule on, and 48_momentum_executor.py already has
open scar tissue from over-tight single-signal gating (see its
EXPLOSION_SCORE_MIN comment on the 65->72->65 walkback). Consumers wire
this into their OWN score threshold / conviction, nothing here places
orders or touches --live directly.
================================================================
"""

import os
from datetime import datetime

import numpy as np
import pandas as pd
import ccxt

import clock
from data_loader import CACHE_DIR, get_or_refresh_cache

_HISTORY_CACHE_PATH = os.path.join(CACHE_DIR, "seasonal_bias_history.json")
_HISTORY_TTL_HOURS = 20.0   # ~daily refresh; only need closed daily bars

# Independent of data_loader's Hyperliquid `ex` -- Hyperliquid perps don't
# have the multi-year history this needs. Binance spot is only used here,
# for this one historical read, never for live signals/execution.
_BINANCE_SYMBOLS = {"BTC": "BTC/USDT", "ETH": "ETH/USDT"}
SCOPE = frozenset(_BINANCE_SYMBOLS)

# Active caution window: Aug 21 - Sep 25 (see module docstring for why
# not the full Aug1-Sep30 folk range). (month, day) tuples compare
# correctly here since the window doesn't wrap year-end.
_WINDOW_START = (8, 21)
_WINDOW_END = (9, 25)

# Magnitudes -- soft, not a block. +8 pts raises effective LONG floor
# from 65 -> 73 on Script 27's 0-100 scale; 0.85x trims conviction/
# leverage on any BTC/ETH long that still clears it.
LONG_SCORE_BUMP = 8.0
LONG_CONVICTION_MULT = 0.85


def _fetch_binance_daily_closes(symbol: str) -> pd.Series:
    ex = ccxt.binance()
    since_ms = ex.parse8601("2018-01-01T00:00:00Z")
    rows = []
    while True:
        batch = ex.fetch_ohlcv(symbol, timeframe="1d", since=since_ms, limit=1000)
        if not batch:
            break
        rows += batch
        since_ms = batch[-1][0] + 86_400_000
        if len(batch) < 1000:
            break
    closes = pd.Series(
        [r[4] for r in rows],
        index=pd.to_datetime([r[0] for r in rows], unit="ms"),
    )
    return closes


def _compute_stats(ticker: str) -> dict:
    """
    Recomputed at most once per _HISTORY_TTL_HOURS (see get_or_refresh_cache).
    Returns plain-JSON-able dict so it round-trips through the cache file.

    Backtests the EXACT active window (_WINDOW_START..._WINDOW_END) per
    calendar year, not a calendar-month proxy -- this is what the module
    docstring's per-year numbers came from, so the live log line matches
    the number that was actually validated, not an approximation of it.
    """
    closes = _fetch_binance_daily_closes(_BINANCE_SYMBOLS[ticker])
    years = sorted(set(closes.index.year))
    current_year = pd.Timestamp.now().year  # naive-ok: year-granularity, a few hours' offset never changes the year except right at the Dec31/Jan1 boundary
    rets = []
    for y in years:
        if y == current_year:
            continue  # exclude partial/in-progress year
        start = f"{y}-{_WINDOW_START[0]:02d}-{_WINDOW_START[1]:02d}"
        end = f"{y}-{_WINDOW_END[0]:02d}-{_WINDOW_END[1]:02d}"
        seg = closes[(closes.index >= start) & (closes.index <= end)]
        if len(seg) < 2:
            continue
        rets.append(seg.iloc[-1] / seg.iloc[0] - 1)

    rets = np.array(rets)
    if len(rets) == 0:
        window_stats = {"n": 0, "mean": 0.0, "win_rate": 0.5}
    else:
        window_stats = {"n": int(len(rets)), "mean": float(rets.mean()),
                         "win_rate": float((rets > 0).mean())}

    return {"as_of": closes.index[-1].isoformat(), "window": window_stats}


def _get_stats(ticker: str) -> dict:
    return get_or_refresh_cache(
        _HISTORY_CACHE_PATH, _HISTORY_TTL_HOURS,
        lambda: _compute_stats(ticker), key=ticker,
    )


def _in_window(as_of: datetime) -> bool:
    md = (as_of.month, as_of.day)
    return _WINDOW_START <= md <= _WINDOW_END


def get_dampener(ticker: str, as_of: datetime = None) -> dict:
    """
    Returns {"active": bool, "score_bump": float, "conviction_mult": float,
    "reason": str}. `score_bump`/`conviction_mult` are 0.0/1.0 (no-op) when
    inactive, so callers can ALWAYS apply them unconditionally instead of
    branching on "active" -- branch on it only if you want the log line.
    """
    # 2026-09-16: was datetime.now() -- naive LOCAL time, same bug class already
    # fixed in macro_events.py's own get_event_risk() (identical as_of-default
    # shape) and risk_guards.py. See clock.py's own docstring.
    as_of = as_of or clock.utc_now_naive()
    if ticker not in SCOPE or not _in_window(as_of):
        return {"active": False, "score_bump": 0.0, "conviction_mult": 1.0, "reason": ""}

    try:
        w = _get_stats(ticker)["window"]
        reason = (f"seasonal caution ({ticker}, Aug21-Sep25): backtest shows "
                  f"down {round(w['n'] * (1 - w['win_rate']))}/{w['n']} years, "
                  f"mean {w['mean']:+.1%} -- "
                  f"LONG score floor +{LONG_SCORE_BUMP:.0f}, conviction x{LONG_CONVICTION_MULT:.2f}")
    except Exception as e:
        # Network hiccup fetching Binance history shouldn't ever block a
        # live cycle -- fall back to the dampener still applying (the
        # window itself is a plain date check, no network needed) just
        # without the numbers in the log line.
        reason = (f"seasonal caution ({ticker}, Aug21-Sep25) -- stats fetch failed "
                  f"({e}), applying window-only dampener")

    return {"active": True, "score_bump": LONG_SCORE_BUMP,
            "conviction_mult": LONG_CONVICTION_MULT, "reason": reason}
