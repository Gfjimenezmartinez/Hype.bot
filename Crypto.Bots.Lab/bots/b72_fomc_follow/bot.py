"""b72 -- FOMC first-move FOLLOW on BTC and ETH (macro-event bot; forward test, 2026-11-29).

Rule (research/macro/macro_events_study.py; fixed before the results):
  A        14:00 New York on a scheduled FOMC decision day (statement 14:00, press
           conference 14:30). Dates: fomc_dates.csv (federalreserve.gov calendar; 2027 is
           tentative until each preceding meeting confirms it -- re-check before each one).
  Entry    at A+2h (16:00 NY), on BTC and on ETH separately: take the side of the coin's
           move from A to A+2h (statement + press conference digested).
  Exit     6h after entry (time stop). Stop 4% from entry: wider than any of the 78
           historical BTC/ETH paths (worst adverse move within the 6h: 3.35%), so it is a
           disaster stop, not part of the rule. No target.
  Size     1% equity risk at that stop (25% notional per coin).

Evidence (Binance 1h, 39 scheduled meetings 2022-01 -> 2026-10; net of 0.13% round trip):
  +0.50% per meeting (BTC+ETH average), 54% hit, vs -0.24% for the same rule at 16:00 NY on
  ordinary Wednesdays; bootstrap p 0.002, BH q 0.025 across 12 macro tests (NFP / CPI / FOMC x 4
  rules) -- the only one of the 12 that passed. Positive for BTC (+0.36%) and ETH (+0.64%) and
  in both halves, and every neighbouring setting is positive too (first move 1-3h, hold 3-24h:
  +0.21 to +0.75%). AGAINST it: it is fading -- by year +1.49, +0.34, +1.10, +0.06, -0.65%
  (2026, 7 meetings) -- and without the 3 best meetings the mean is +0.23%. ~8 trades a year.

Kill rule (written now): after 12 live meetings, retire if the mean net return per meeting is
  <= 0. Its state also logs every live meeting's PRE / DAY / FOLLOW6 / FOLLOW24 returns, so the
  other three rules get an out-of-sample record too.
"""
import os

import numpy as np
import pandas as pd

TAG = "fomc_follow"
NY = "America/New_York"
HERE = os.path.dirname(os.path.abspath(__file__))
CONFIG = {"start_equity": 10_000, "cycle": "1h", "cycle_offset_s": 60, "coins": ["BTC", "ETH"],
          "decision_hour_ny": 14, "first_move_h": 2, "hold_h": 6, "stop_pct": 0.04, "risk_pct": 0.01,
          "late_h": 1}


def decision_times(path=os.path.join(HERE, "fomc_dates.csv")):
    """UTC (naive) timestamps of 14:00 NY on each decision day."""
    d = pd.read_csv(path)["decision_date"]
    return [pd.Timestamp(x).replace(hour=CONFIG["decision_hour_ny"]).tz_localize(NY).tz_convert("UTC").tz_localize(None)
            for x in d]


def first_move_side(p_a, p_a2):
    """+1 / -1 follow the A -> A+2h move; 0 if flat."""
    return int(np.sign(p_a2 / p_a - 1))


def bar_open(h1, t):
    row = h1[h1.index == t]
    return None if row.empty else float(row["o"].iloc[0])


def bar_close_before(h1, t):
    """Close of the bar ENDING at t (the price at t from closed bars)."""
    row = h1[h1.index == t - pd.Timedelta(hours=1)]
    return None if row.empty else float(row["c"].iloc[0])


def rule_returns(h1, A):
    """The four study rules for one meeting (gross, per coin), or None if bars are missing."""
    h = pd.Timedelta(hours=1)
    pts = {k: bar_open(h1, A + n * h) for k, n in (("pre", -24), ("a", 0), ("a2", 2), ("a8", 8), ("a24", 24), ("a26", 26))}
    if any(v is None for v in pts.values()):
        return None
    s = first_move_side(pts["a"], pts["a2"])
    return {"PRE": pts["a"] / pts["pre"] - 1, "DAY": pts["a24"] / pts["a"] - 1,
            "FOLLOW6": s * (pts["a8"] / pts["a2"] - 1), "FOLLOW24": s * (pts["a26"] / pts["a2"] - 1)}


def on_cycle(ctx):
    cfg, st = ctx.cfg, ctx.state
    now = pd.Timestamp(ctx.now).tz_localize(None) if pd.Timestamp(ctx.now).tzinfo else pd.Timestamp(ctx.now)
    done, obs = st.setdefault("done", {}), st.setdefault("obs", {})
    prices = None
    for A in decision_times():
        key = A.isoformat()
        entry_t = A + pd.Timedelta(hours=cfg["first_move_h"])
        # 1) trade at A+2h (within late_h)
        if entry_t <= now < entry_t + pd.Timedelta(hours=cfg["late_h"]) and key not in done:
            done[key] = {}
            prices = prices or ctx.hl.mids()
            for coin in cfg["coins"]:
                h1 = ctx.candles(coin, "1h", 30)
                p_a, p_a2, px = bar_open(h1, A), bar_close_before(h1, entry_t), prices.get(coin)
                if p_a is None or p_a2 is None or not px:
                    ctx.log.warning("FOMC %s %s: missing bars, no trade", key, coin)
                    continue
                side = first_move_side(p_a, p_a2)
                done[key][coin] = {"first_move": round(p_a2 / p_a - 1, 5), "side": side}
                if side == 0:
                    continue
                stop = px * (1 - side * cfg["stop_pct"])
                m, s = ctx.emit(coin, side, px, stop, cfg["risk_pct"], time_stop_h=cfg["hold_h"], tag=TAG,
                                main=not ctx.book.holds(coin),
                                meta={"fomc": key, "first_move": round(p_a2 / p_a - 1, 5)})
                ctx.log.info("SIGNAL %s %s FOMC %s first move %+.2f%% px=%.6g stop=%.6g main=%s shadow=%s",
                             "LONG" if side > 0 else "SHORT", coin, key, 100 * (p_a2 / p_a - 1), px, stop, bool(m), bool(s))
        # 2) out-of-sample log of all four rules once A+26h has closed
        if now >= A + pd.Timedelta(hours=27) and key not in obs and now < A + pd.Timedelta(days=5):
            rec = {}
            for coin in cfg["coins"]:
                r = rule_returns(ctx.candles(coin, "1h", 24 * 6), A)
                if r is not None:
                    rec[coin] = {k: round(v, 5) for k, v in r.items()}
            if rec:
                obs[key] = rec
                ctx.log.info("FOMC %s rule log: %s", key, rec)
