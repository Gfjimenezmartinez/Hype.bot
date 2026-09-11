"""
================================================================
Daily Structure — Major Support/Resistance (the "bigger picture")
================================================================
2026-08-19: the momentum entry logic in 30_live_executor.py and
48_momentum_executor.py (both copies of generate_momentum_signals(),
see that function's own docstring) only ever look at 4h ("swing") and
15m ("day") bars -- max lookback ~33 days. Neither timeframe has any
concept of where price sits relative to the LARGER daily chart, so
both were happy to fire a fresh EXPLOSIVE/LONG right into a level that
was obvious overhead resistance on the daily, or a fresh EXHAUSTION/
SHORT right into a level that was obvious underlying support -- exactly
backwards ("shorting the bottom, longing the top"), and exactly the
setup that gets run over by a squeeze off that level (SOL/XRP/UNI
2026-08-19).

This module adds the missing daily-timeframe read: pull the actual
daily candles (data_loader.fetch_ohlcv, already 12h-cached, up to
365d) and find the nearest major swing-high/swing-low levels above/
below current price over a real multi-month window -- ~3x further
back than "swing"'s own 33-day lookback, hence "bigger picture."

Level-finding is a simple, well-understood fractal pivot method (a bar
is a swing high if its high is the max within a +/-PIVOT_WINDOW_DAYS
window, swing low likewise) followed by clustering nearby pivots
within CLUSTER_PCT of each other into one level -- deliberately NOT a
fancier ML/clustering approach: the point here is "is there an obvious
shelf a chart-reading human would draw a line on," not a new alpha
signal, and a simple method is easier to sanity-check against an
actual chart than a black-box one.

This module only READS daily OHLCV and returns levels -- it doesn't
gate/veto anything itself. Callers (generate_momentum_signals() in
both executors) decide what to do with DAILY_LEVEL_PROXIMITY_PCT.
================================================================
"""

import numpy as np
import pandas as pd

from data_loader import fetch_ohlcv, COMMON_SYMBOLS

# ~1 quarter of daily bars -- long enough to be "the bigger picture"
# relative to swing's 33-day/4h lookback (about 3x further back), short
# enough that levels are still contextually relevant to where price
# trades NOW rather than a stale multi-year high nobody's watching.
DEFAULT_LOOKBACK_DAYS = 90

# A bar counts as a swing high/low if it's the extreme within this many
# days on EITHER side (an 11-day window at the default 5) -- standard
# fractal-pivot parameter, not fitted to anything.
PIVOT_WINDOW_DAYS = 5

# Pivots within this fraction of each other's price get merged into one
# level (crypto alts wick around a shelf, rarely touch it to the tick).
CLUSTER_PCT = 0.02

# How close price needs to be to a level before callers should treat it
# as "at the level" for entry-gating purposes (not enforced here, just
# the shared default so both executors agree on what "near" means).
DEFAULT_PROXIMITY_PCT = 0.025


def _find_pivots(df: "pd.DataFrame", lookback_days: int, window_days: int):
    d = df.tail(lookback_days)
    win = window_days * 2 + 1
    if len(d) < win:
        return pd.Series(dtype=float), pd.Series(dtype=float)
    is_high = d["high"] == d["high"].rolling(win, center=True).max()
    is_low = d["low"] == d["low"].rolling(win, center=True).min()
    return d["high"][is_high].dropna(), d["low"][is_low].dropna()


def _cluster_levels(pivots: "pd.Series", cluster_pct: float) -> list:
    """Greedy 1D clustering on sorted pivot prices. Returns [(level,
    touches)] -- touches is just cluster size, a level pivoted several
    times over the window is the more "real" one, but this doesn't
    filter on it (a single recent swing high is still a legitimate
    level, just weaker; callers get `touches` to weigh that if they
    want to)."""
    if len(pivots) == 0:
        return []
    vals = sorted(float(v) for v in pivots.values)
    clusters = [[vals[0]]]
    for v in vals[1:]:
        center = float(np.mean(clusters[-1]))
        if abs(v - center) / center <= cluster_pct:
            clusters[-1].append(v)
        else:
            clusters.append([v])
    return [(float(np.mean(c)), len(c)) for c in clusters]


def get_daily_structure(ticker: str, price: float = None, symbol: str = None,
                         lookback_days: int = DEFAULT_LOOKBACK_DAYS) -> dict:
    """
    Returns:
        {"resistance": float|None, "resistance_dist_pct": float|None,
         "resistance_touches": int, "support": float|None,
         "support_dist_pct": float|None, "support_touches": int,
         "lookback_days": int}
    dist_pct is always >= 0 (fraction, not %) -- (resistance-price)/price
    for resistance, (price-support)/price for support -- so callers don't
    need to worry about sign. None when no pivot exists on that side
    within `lookback_days` (e.g. price is above every recent high, or the
    symbol has too little history).
    """
    empty = {"resistance": None, "resistance_dist_pct": None, "resistance_touches": 0,
             "support": None, "support_dist_pct": None, "support_touches": 0,
             "lookback_days": lookback_days}

    symbol = symbol or COMMON_SYMBOLS.get(ticker, f"{ticker}/USDC:USDC")
    try:
        df = fetch_ohlcv(symbol)
    except Exception:
        return empty
    if df is None or len(df) < PIVOT_WINDOW_DAYS * 2 + 10:
        return empty

    price = price if price is not None else float(df["close"].iloc[-1])
    pivot_highs, pivot_lows = _find_pivots(df, lookback_days, PIVOT_WINDOW_DAYS)
    res_levels = [(lvl, n) for lvl, n in _cluster_levels(pivot_highs, CLUSTER_PCT) if lvl > price]
    sup_levels = [(lvl, n) for lvl, n in _cluster_levels(pivot_lows, CLUSTER_PCT) if lvl < price]

    resistance, res_touches = min(res_levels, key=lambda x: x[0]) if res_levels else (None, 0)
    support, sup_touches = max(sup_levels, key=lambda x: x[0]) if sup_levels else (None, 0)

    return {
        "resistance": resistance,
        "resistance_dist_pct": (resistance - price) / price if resistance else None,
        "resistance_touches": res_touches,
        "support": support,
        "support_dist_pct": (price - support) / price if support else None,
        "support_touches": sup_touches,
        "lookback_days": lookback_days,
    }
