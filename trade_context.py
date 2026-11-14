"""
Trade context at entry -- support/resistance + quantile placement, 2026-11-14.
SHADOW ONLY: 30_live_executor logs this for every new main-book entry
(shadow_trade_context_log.csv). It never places, cancels, sizes or vetoes
an order. Grade it with trade_context_report.py before any of it gates
anything.

Why: on 2026-11-14 eight of the 19 coins we trade sat at their 90-day lows
with no support underneath, and four had just broken their nearest pivot
support. A long there has no floor; a target past the nearest resistance
has to clear it first; a stop inside a normal day's dip gets hit by noise.
This module measures exactly those three things for a planned trade.

Levels (all from data BEFORE the entry, so a backfill is honest):
  pivot   -- daily swing highs/lows over 365 days, 2% clusters
             (daily_structure._find_pivots/_cluster_levels; the live
             structure-fade signal uses the same rule over 90 days)
  density -- daily time-weighted price-density peaks, last 90 days
             (daily_structure._time_weighted_density/_find_density_peaks)
  key     -- hand-picked key_levels.json levels, while the file is valid
Bands:
  1d  -- 17_trade_planner.quantile_levels() (fitted distribution, last 60
         daily returns). 2026-11-14 walk-forward check over 19 coins x 694
         days: best calibrated next-day band of three tried (6.2% / 6.3%
         beyond q05 / q95, 21.6% outside q10-q90; targets 5 / 5 / 20) and
         ~19% narrower than the full-history band.
  1w  -- empirical quantiles of the 7-day returns of the last 365 days. Same
         walk-forward check, 993 test weeks: 4.4% / 4.8% beyond q05 / q95 and
         16.0% outside q10-q90, vs full history's 4.2% / 2.7% / 12.7% (too
         wide). The fitted model is one-bar-ahead only, so it isn't used here.
  1d noise -- how often a past day's low (high, for a short) went at least
         the stop distance beyond the prior close.

Flags (LONG shown; SHORT mirrors it):
  barrier_room_R      distance to the nearest resistance above entry, in R (caution < 0.25R)
  tp1_past_barrier    TP1 sits beyond that resistance
  no_floor            no support of any kind below entry in 365 days
  stop_beyond_floor   the stop sits below the nearest support (placed under it)
  stop_hit_prob_1d    share of past days whose dip reached the stop distance
  stop_inside_1d_noise  stop_hit_prob_1d > 25%
  tp1_beyond_1d_q95 / tp1_beyond_1w_q95   target further than a 1-in-20 move
  would_caution = barrier_room_R < 0.25 or stop_inside_1d_noise or tp1_beyond_1w_q95
  flags         = the reasons above in words, plus no_floor (logged, not a caution yet)
"""
import contextlib
import importlib
import io
import json
import os

import numpy as np
import pandas as pd

SUITE_DIR = os.path.dirname(os.path.abspath(__file__))
KEY_LEVELS_PATH = os.path.join(SUITE_DIR, "key_levels.json")

PIVOT_LOOKBACK_DAYS = 365
DENSITY_LOOKBACK_DAYS = 90
FIT_LOOKBACK = 60                  # 17_trade_planner.quantile_levels default
HISTORY_DAYS = 730                 # daily bars fetched: enough for 1w quantiles + 365d pivots
NOISE_LOOKBACK_DAYS = 365
WEEK_BAND_DAYS = 365               # 1w band from the last year of 7-day returns -- best calibrated
                                   # of three checked 2026-11-14 (see quantile_ladder.HORIZON_WINDOW_BARS)
# Cutoffs set 2026-11-14 after the first version (1R / 10%) flagged all 37
# backfilled trades: levels are dense enough that some level sits inside 1R
# of nearly every entry, and the bot's 1.5x-vol stops are inside a 1-in-10
# daily dip by design. These are judgment calls, NOT fitted to those trades --
# the report also splits every continuous measure at its median.
STOP_NOISE_PROB = 0.25             # stop reached by >1 day in 4 = "inside noise"
BARRIER_MIN_ROOM_R = 0.25          # a level this close means the trade must break it right away
BANDS = (0.05, 0.10, 0.50, 0.90, 0.95)


def _quiet(fn, *a, **k):
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*a, **k)


def _ds():
    return _quiet(importlib.import_module, "daily_structure")


def _planner():
    return _quiet(importlib.import_module, "17_trade_planner")


def _daily_bars(coin, as_of=None):
    """Daily OHLC for `coin`, only bars that CLOSED before `as_of` (None = now)."""
    dl = _quiet(importlib.import_module, "data_loader")
    sym = dl.SYMBOLS.get(coin) or dl.COMMON_SYMBOLS.get(coin) or f"{coin.upper()}/USDC:USDC"
    df = _quiet(dl.fetch_ohlcv, sym, period_days=HISTORY_DAYS)
    if df is None or df.empty:
        return None
    if as_of is not None:
        cutoff = pd.Timestamp(as_of).tz_localize(None).normalize() if pd.Timestamp(as_of).tzinfo else \
            pd.Timestamp(as_of).normalize()
        df = df[df.index < cutoff]
    return df if len(df) >= 30 else None


def _key_levels(coin, as_of):
    try:
        with open(KEY_LEVELS_PATH, encoding="utf-8") as f:
            kj = json.load(f)
    except Exception:
        return []
    day = (pd.Timestamp(as_of) if as_of is not None else pd.Timestamp.utcnow().tz_localize(None)).strftime("%Y-%m-%d")
    if not (kj.get("as_of", "") <= day <= kj.get("valid_until", "")):
        return []
    c = kj.get("coins", {}).get(coin.upper()) or {}
    return [float(x) for x in c.get("supports", []) + c.get("resistances", [])]


def levels(df, coin, price, as_of=None):
    """[(price, source)] of every support/resistance level known before the entry."""
    ds = _ds()
    out = []
    highs, lows = ds._find_pivots(df, PIVOT_LOOKBACK_DAYS, ds.PIVOT_WINDOW_DAYS)
    out += [(lvl, "pivot") for lvl, _ in ds._cluster_levels(pd.concat([highs, lows]), ds.CLUSTER_PCT)]
    bars = df.tail(DENSITY_LOOKBACK_DAYS)
    if len(bars) >= 5:
        centers, density, _ = ds._time_weighted_density(bars)
        res, sup = ds._find_density_peaks(centers, density, price)
        out += [(p, "density") for p, _ in res + sup]
    out += [(p, "key") for p in _key_levels(coin, as_of)]
    return out


def bands(df):
    """1d fitted bands, 1w empirical bands (as log returns) and 1d excursions."""
    close = df["close"].astype(float)
    r1 = np.log(close).diff().dropna()
    one_d = {}
    try:
        lv = _quiet(_planner().quantile_levels, r1, 1.0, lookback=FIT_LOOKBACK, quantiles=list(BANDS))
        one_d = {q: float(np.log(v)) for q, v in lv.items()}
    except Exception:
        pass
    r7 = np.log(close / close.shift(7)).dropna().tail(WEEK_BAND_DAYS)
    one_w = {q: float(np.quantile(r7.values, q)) for q in BANDS} if len(r7) >= 30 else {}
    prev = close.shift(1)
    tail = df.tail(NOISE_LOOKBACK_DAYS)
    dip = np.log(tail["low"].astype(float) / prev.reindex(tail.index)).dropna()
    spike = np.log(tail["high"].astype(float) / prev.reindex(tail.index)).dropna()
    return one_d, one_w, dip, spike


def _num(x):
    try:
        v = float(x)
        return None if v != v else v
    except (TypeError, ValueError):
        return None


def entry_context(coin, direction, entry, sl, tp1, tp2=None, as_of=None, df=None):
    """Context row for a planned/just-placed trade. None when data is missing.
    Never raises on data problems (returns None); callers still wrap it."""
    entry, sl, tp1 = _num(entry), _num(sl), _num(tp1)
    if not entry or not sl or direction not in ("LONG", "SHORT"):
        return None
    df = df if df is not None else _daily_bars(coin, as_of)
    if df is None:
        return None
    long_ = direction == "LONG"
    sign = 1 if long_ else -1
    risk = abs(entry - sl)
    lv = levels(df, coin, entry, as_of)
    ahead = sorted((l for l in lv if sign * (l[0] - entry) > 0), key=lambda l: sign * (l[0] - entry))
    behind = sorted((l for l in lv if sign * (l[0] - entry) < 0), key=lambda l: sign * (entry - l[0]))
    barrier, floor = (ahead[0] if ahead else None), (behind[0] if behind else None)
    one_d, one_w, dip, spike = bands(df)

    stop_move = np.log(sl / entry)                       # negative for a long
    adverse = dip if long_ else spike
    stop_hit_prob = float((sign * adverse <= sign * stop_move).mean()) if len(adverse) else None
    tp_move = np.log(tp1 / entry) if tp1 else None

    def beyond(b, q_long, q_short):
        if tp_move is None or not b:
            return None
        return bool(tp_move > b[q_long]) if long_ else bool(tp_move < b[q_short])

    room_R = abs(barrier[0] - entry) / risk if barrier and risk else None
    row = {
        "coin": coin, "direction": direction, "entry": entry, "sl": sl, "tp1": tp1, "tp2": _num(tp2),
        "risk_pct": round(100 * risk / entry, 3),
        "barrier": barrier[0] if barrier else None, "barrier_source": barrier[1] if barrier else "",
        "barrier_dist_pct": round(100 * abs(barrier[0] - entry) / entry, 3) if barrier else None,
        "barrier_room_R": round(room_R, 3) if room_R is not None else None,
        "tp1_past_barrier": bool(sign * (tp1 - barrier[0]) > 0) if barrier and tp1 else False,
        "floor": floor[0] if floor else None, "floor_source": floor[1] if floor else "",
        "floor_dist_pct": round(100 * abs(entry - floor[0]) / entry, 3) if floor else None,
        "no_floor": floor is None,
        "stop_beyond_floor": bool(sign * (floor[0] - sl) > 0) if floor else False,
        "stop_hit_prob_1d": round(stop_hit_prob, 4) if stop_hit_prob is not None else None,
        "stop_inside_1d_noise": bool(stop_hit_prob is not None and stop_hit_prob > STOP_NOISE_PROB),
        "tp1_move_pct": round(100 * (np.exp(tp_move) - 1), 3) if tp_move is not None else None,
        "tp1_beyond_1d_q95": beyond(one_d, 0.95, 0.05),
        "tp1_beyond_1w_q95": beyond(one_w, 0.95, 0.05),
        **{f"band_1d_q{int(q * 100):02d}": round(entry * np.exp(v), 8) for q, v in one_d.items()},
        **{f"band_1w_q{int(q * 100):02d}": round(entry * np.exp(v), 8) for q, v in one_w.items()},
        "data_through": df.index[-1].strftime("%Y-%m-%d"),
    }
    row["would_caution"] = bool((room_R is not None and room_R < BARRIER_MIN_ROOM_R)
                                or row["stop_inside_1d_noise"] or row["tp1_beyond_1w_q95"])
    row["flags"] = "; ".join(r for r, on in (
        (f"{'resistance' if long_ else 'support'} {room_R:.2f}R away" if room_R is not None else "", room_R is not None and room_R < BARRIER_MIN_ROOM_R),
        (f"stop inside 1d noise ({100 * (stop_hit_prob or 0):.0f}% of days)", row["stop_inside_1d_noise"]),
        ("TP1 beyond the 1-week q95", bool(row["tp1_beyond_1w_q95"])),
        ("no support below in 365d" if long_ else "no resistance above in 365d", row["no_floor"]),
    ) if on)
    return row
