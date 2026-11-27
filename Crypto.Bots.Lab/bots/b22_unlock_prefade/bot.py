"""b22 -- Fade the week before a big token unlock, BTC-hedged (portfolio, hourly).

From the parent's token_unlocks.py event study (2026-10-22, 2,869 cliff
unlocks on 55 Hyperliquid coins, returns BTC-relative and net of each coin's
own drift): in the 7 days BEFORE an unlock of >= 2% of supply the coin lagged
by -2.1% (2-5%, t=-1.9) and -3.7% (>= 5%, t=-2.3), holding in both halves;
nothing after the unlock. The parent only shadow-logs it ("don't be long into
the week before a >= 2% cliff"); this bot trades the drift.

  Calendar  the parent's token_unlock_calendar.csv (DefiLlama emissions mapped
            to HL perps), read-only. Cliffs with pct_supply >= 2.
  Package   from 7 days before the unlock date until that day's daily close:
            SHORT the coin and LONG BTC, equal notional (the study measured
            the move against BTC). BTC legs of overlapping packages net.
  Size      15% of equity per leg, at most 5 packages; 25% disaster stop per leg.
A package that is missed (bot down, coin not listed) is skipped, never chased.
Judge it on daily equity.
"""
import os

import pandas as pd

CALENDAR = os.path.join(os.path.expanduser("~"), "OneDrive", "Desktop", "Crypto.Quant.AI.Bot.Auto",
                        "token_unlock_calendar.csv")
CONFIG = {"start_equity": 10_000, "cycle": "1h", "cycle_offset_s": 240, "shadow": False, "score_by": "equity",
          "min_pct_supply": 2.0, "days_before": 7, "leg_pct": 0.15, "max_packages": 5, "hedge": "BTC",
          "band": 0.35, "disaster_stop": 0.25}


def active_cliffs(cal, now, cfg):
    """Pure: {coin: unlock_date} for cliffs whose window [date - days_before, date + 1 day) contains now.
    The window ends at the unlock day's daily close (00:00 UTC the next day)."""
    out = {}
    for r in cal.itertuples():
        if r.pct_supply < cfg["min_pct_supply"] or r.coin == cfg["hedge"]:
            continue
        d = pd.Timestamp(r.date).normalize()
        if d - pd.Timedelta(days=cfg["days_before"]) <= now < d + pd.Timedelta(days=1):
            out[r.coin] = min(out.get(r.coin, d), d)
    return out


def targets(cliffs, equity, cfg):
    """Pure: signed notionals -- short each cliff coin, long the hedge for the sum."""
    coins = sorted(cliffs, key=cliffs.get)[:cfg["max_packages"]]
    leg = cfg["leg_pct"] * equity
    out = {c: -leg for c in coins}
    if coins:
        out[cfg["hedge"]] = leg * len(coins)
    return out


def on_cycle(ctx):
    cfg = ctx.cfg
    try:
        cal = pd.read_csv(CALENDAR, usecols=["coin", "date", "pct_supply"])
    except Exception as e:
        ctx.log.warning("unlock calendar unreadable (%s); holding current book", e)
        return
    listed = set(ctx.hl.mids())
    cliffs = {c: d for c, d in active_cliffs(cal, pd.Timestamp(ctx.now), cfg).items() if c in listed}
    started = ctx.state.setdefault("started", {})          # coin|date -> first cycle seen in window
    for c, d in cliffs.items():
        started.setdefault(f"{c}|{d.date()}", str(ctx.now))
    # only enter on the window's first day; a package first seen later was missed
    keep = {c: d for c, d in cliffs.items()
            if (pd.Timestamp(started[f"{c}|{d.date()}"]) - (d - pd.Timedelta(days=cfg["days_before"]))).days < 1
            or ctx.book.holds(c)}
    tg = targets(keep, ctx.book.equity(), cfg)
    if tg:
        ctx.log.info("unlock fade: short %s vs long %s", {c: str(keep[c].date()) for c in keep}, cfg["hedge"])
    ctx.portfolio.rebalance(ctx, tg, band=cfg["band"], stop_pct=cfg["disaster_stop"], tag="unlock_prefade",
                            meta={c: {"unlock_date": str(keep[c].date())} for c in keep})
