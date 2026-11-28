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

from data_loader import fetch_ohlcv, COMMON_SYMBOLS, drop_forming_bar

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
    # pivots from CLOSED days (2026-11-27): a forming bar's partial high/low
    # could confirm a pivot that the finished bar would cancel
    pivot_highs, pivot_lows = _find_pivots(drop_forming_bar(df), lookback_days, PIVOT_WINDOW_DAYS)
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


def check_breakout_confirmation(ticker: str, level: float, side: str, symbol: str = None) -> dict:
    """
    2026-09-11, user observation confirmed real: a SHORT/LONG can look
    "decisively" broken against a faded level intraday and still just be a
    fake breakout -- a bull trap (price wicks above resistance, traps
    fresh longs/panics existing shorts, then reverses back under it) or the
    mirror bear trap at support. Reacting to every intraday poke past a
    level would close good positions on noise; this answers the sharper
    question "did the level ACTUALLY break" the way a chart-reading human
    would judge it -- by the last FULLY CLOSED daily candle, not the
    still-forming one.

    side: "above" (level was resistance, check if price broke UP through
    it) or "below" (level was support, check if price broke DOWN through
    it). Returns {"confirmed": bool, "last_daily_close": float|None,
    "reason": str}. confirmed=True only if the last COMPLETED daily
    candle's CLOSE is beyond `level` in that direction -- an intraday move
    that hasn't survived a full daily close doesn't count yet.

    Deliberately narrow: this only answers "did the daily candle confirm
    it," it doesn't decide what to do with an unconfirmed break -- see
    manage_open_positions()'s structure-breach guard for the tiered logic
    that uses this (a mild breach waits for confirmation; a severe enough
    intraday move acts as its own evidence regardless, so a genuinely fast
    disaster still isn't ignored just because today's daily bar hasn't
    closed yet).
    """
    symbol = symbol or COMMON_SYMBOLS.get(ticker, f"{ticker}/USDC:USDC")
    try:
        df = fetch_ohlcv(symbol)
    except Exception:
        return {"confirmed": False, "last_daily_close": None, "reason": "daily OHLCV fetch failed"}
    if df is None or len(df) < 2:
        return {"confirmed": False, "last_daily_close": None, "reason": "insufficient daily history"}

    # fetch_ohlcv's last row is TODAY's still-forming candle (ccxt daily
    # bars include the in-progress one) -- the row before it is the last
    # FULLY CLOSED day, the one a "did it actually break" judgment should
    # be based on.
    last_daily_close = float(df.iloc[-2]["close"])
    confirmed = last_daily_close > level if side == "above" else last_daily_close < level
    return {"confirmed": confirmed, "last_daily_close": last_daily_close,
            "reason": f"last completed daily close ${last_daily_close:,.6g} "
                      f"{'confirms' if confirmed else 'does NOT confirm'} the break of ${level:,.6g}"}


# ============================================================
# Density-distribution compression zones (2026-09-14)
# ============================================================
# Complementary to the pivot-based resistance/support above, not a
# replacement -- that method finds swing HIGHS/LOWS (a bar that was
# briefly the extreme); this finds where price spent the most actual
# TIME, regardless of whether any single bar there was ever a pivot.
# Built after a real user observation held up under checking: on
# 2026-08-18, price (ETH and BTC both) was sitting inside the SINGLE
# densest price zone of the entire trailing 90 days -- a real
# compression signature -- and broke violently upward the very next day
# (ETH +17.6%, BTC +8.7% day-over-day) while live trades were shorting
# that exact level as if it were a ceiling. Point-in-time checked (only
# data through Aug 18 itself, not hindsight) -- see tests/
# test_daily_structure.py's own validation against 5 real historical
# dates for the fuller check before this was trusted as a real signal.
#
# `timeframe="daily"` (default): last `lookback_days` DAILY bars -- day-
# level zones, for intraday/swing entries. `timeframe="weekly"`:
# resamples the full fetched history to WEEKLY bars first -- the
# "bigger picture" zones for swing/position-level entries, same
# daily-vs-swing distinction 30_live_executor.py's own momentum
# screener already draws between its "day" and "swing" scans.
# `timeframe="monthly"` (2026-09-14): same idea one step further out --
# resamples to MONTHLY bars over as much history as the exchange has,
# for the widest, position-level picture.
DENSITY_N_BINS = 80   # price-axis resolution for the histogram
DENSITY_MIN_PROMINENCE_PCT = 0.30   # a zone must clear this fraction of the single
                                      # densest bin anywhere to count as a real shelf,
                                      # not just histogram noise
DENSITY_COMPRESSION_FRACTION_OF_MAX = 0.70   # price's OWN bin must reach at least this
                                          # fraction of the single densest bin's density
                                          # to flag "currently compressed". BUG FIXED
                                          # while writing this function's own tests
                                          # (2026-09-14): an earlier version compared
                                          # price's bin against a PERCENTILE over every
                                          # bin, most of which are empty (0 density) --
                                          # any real (nonzero) zone then always looked
                                          # like a "high percentile" purely because so
                                          # many OTHER bins were literally never
                                          # visited, not because price's own zone was
                                          # genuinely busy. Comparing against the max
                                          # bin's density directly avoids that -- price
                                          # has to be near the SINGLE busiest zone in
                                          # absolute terms, not just above a lot of
                                          # never-traded empty space. Calibrated against
                                          # the real Aug 18 case: ETH's own bin reached
                                          # ~83% of that day's max, BTC's reached 100%
                                          # (was literally the densest bin) -- comfortably
                                          # above this 70% bar either way.


def _time_weighted_density(df: "pd.DataFrame", n_bins: int = DENSITY_N_BINS):
    """Spreads 1 unit of 'time' (one day, one week -- whatever `df`'s own
    bar size is) uniformly across every price bin that bar's [low, high]
    range overlaps, for every bar in `df`. A bin's total is literally "how
    many bars actually traded through this price zone" -- the more time
    spent, the more real the level. Returns (bin_centers, density, edges),
    all length n_bins (edges is n_bins+1)."""
    lo, hi = float(df["low"].min()), float(df["high"].max())
    edges = np.linspace(lo, hi, n_bins + 1)
    density = np.zeros(n_bins)
    if hi <= lo:
        return (edges[:-1] + edges[1:]) / 2, density, edges
    for _, row in df.iterrows():
        blo, bhi = row["low"], row["high"]
        if bhi <= blo:
            continue
        lo_idx = max(0, min(int(np.searchsorted(edges, blo, side="right")) - 1, n_bins - 1))
        hi_idx = max(0, min(int(np.searchsorted(edges, bhi, side="right")) - 1, n_bins - 1))
        span = hi_idx - lo_idx + 1
        density[lo_idx:hi_idx + 1] += 1.0 / span
    centers = (edges[:-1] + edges[1:]) / 2
    return centers, density, edges


def _find_density_peaks(centers, density, current_price: float,
                        min_prominence_pct: float = DENSITY_MIN_PROMINENCE_PCT):
    """Local-maxima peak detection over the density histogram -- a bin
    must be denser than (or equal to) both neighbors AND clear
    min_prominence_pct of the single densest bin anywhere. Returns
    (resistance_zones, support_zones), each a list of (price, density)
    sorted nearest-to-current-price first."""
    density = np.asarray(density, dtype=float)
    max_d = density.max() if len(density) else 0.0
    if max_d <= 0:
        return [], []
    threshold = max_d * min_prominence_pct
    peaks = []
    for i in range(1, len(density) - 1):
        if density[i] >= density[i - 1] and density[i] >= density[i + 1] and density[i] >= threshold:
            peaks.append((float(centers[i]), float(density[i])))
    resistance = sorted([p for p in peaks if p[0] > current_price], key=lambda x: x[0])
    support = sorted([p for p in peaks if p[0] < current_price], key=lambda x: -x[0])
    return resistance, support


def get_density_zones(ticker: str, symbol: str = None, price: float = None,
                      timeframe: str = "daily", lookback_days: int = DEFAULT_LOOKBACK_DAYS,
                      n_bins: int = DENSITY_N_BINS,
                      min_prominence_pct: float = DENSITY_MIN_PROMINENCE_PCT,
                      compression_fraction_of_max: float = DENSITY_COMPRESSION_FRACTION_OF_MAX) -> dict:
    """
    Returns:
      {"current_price": float, "resistance_zones": [(price, density), ...],
       "support_zones": [(price, density), ...], "densest_zone_price": float|None,
       "densest_zone_density": float|None, "price_zone_density": float,
       "price_zone_fraction_of_max": float, "compressed": bool, "timeframe": str,
       "n_bars": int}

    `compressed`=True when the bin containing `price` itself reaches at
    least `compression_fraction_of_max` (default 70%) of the SINGLE
    densest bin's density anywhere in the window -- i.e. price is
    currently sitting at or very near the busiest price zone of the whole
    lookback, a real compression/coiled-range signature. Deliberately
    compared against the max bin directly, not a percentile over every
    bin (see DENSITY_COMPRESSION_FRACTION_OF_MAX's own comment for the
    real bug that distinction fixed). This is a RISK FLAG for counter-
    trend entries (fading a level as if it were a wall), not a standalone
    directional signal by itself -- see this section's own module-level
    comment for the real incident (2026-08-18/19) and tests/
    test_daily_structure.py for the validation against 5 separate
    historical dates before this was ever trusted. Empty dict on any
    fetch failure/insufficient history (same fail-open contract as
    get_daily_structure() above).
    """
    empty = {"current_price": price, "resistance_zones": [], "support_zones": [],
             "densest_zone_price": None, "densest_zone_density": None,
             "price_zone_density": 0.0, "price_zone_fraction_of_max": 0.0,
             "compressed": False, "timeframe": timeframe, "n_bars": 0}

    symbol = symbol or COMMON_SYMBOLS.get(ticker, f"{ticker}/USDC:USDC")
    # Monthly (2026-09-14, added alongside weekly for the same "bigger
    # picture" reasoning -- fetches as much history as the exchange
    # actually has (fetch_ohlcv caps out gracefully on a young listing,
    # same fail-open contract as every other call here) rather than a
    # fixed window, since a meaningful monthly profile needs a real
    # multi-year span, not just 90 days' worth of ~3 bars.
    fetch_days = {"weekly": max(lookback_days, 365), "monthly": max(lookback_days, 730)}.get(timeframe, lookback_days)
    try:
        df = fetch_ohlcv(symbol, period_days=fetch_days)
    except Exception:
        return empty
    if df is None or len(df) < 10:
        return empty

    if timeframe == "weekly":
        bars = df.resample("W").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
    elif timeframe == "monthly":
        bars = df.resample("ME").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
    else:
        bars = df.tail(lookback_days)
    min_bars = 3 if timeframe == "monthly" else 5   # monthly needs a lower bar -- even a
                                                       # young-ish listing's handful of real
                                                       # months is still meaningfully "the
                                                       # bigger picture" relative to daily/weekly
    if len(bars) < min_bars:
        return empty

    current_price = price if price is not None else float(df["close"].iloc[-1])
    centers, density, edges = _time_weighted_density(bars, n_bins=n_bins)
    resistance, support = _find_density_peaks(centers, density, current_price, min_prominence_pct)

    max_d = float(density.max()) if len(density) else 0.0
    densest_idx = int(np.argmax(density)) if len(density) else None
    densest_price = float(centers[densest_idx]) if densest_idx is not None and max_d > 0 else None

    price_bin_idx = max(0, min(int(np.searchsorted(edges, current_price, side="right")) - 1, n_bins - 1))
    price_zone_density = float(density[price_bin_idx]) if len(density) else 0.0
    price_zone_fraction_of_max = (price_zone_density / max_d) if max_d > 0 else 0.0
    compressed = price_zone_fraction_of_max >= compression_fraction_of_max and price_zone_density > 0

    return {"current_price": current_price, "resistance_zones": resistance, "support_zones": support,
            "densest_zone_price": densest_price, "densest_zone_density": max_d if max_d > 0 else None,
            "price_zone_density": price_zone_density, "price_zone_fraction_of_max": price_zone_fraction_of_max,
            "compressed": compressed, "timeframe": timeframe, "n_bars": len(bars)}
