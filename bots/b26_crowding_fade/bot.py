"""b26 -- Positioning-crowding fade (edge #1d, docs/EDGE_RESEARCH_PLAN.md). Untested before launch.

Not b18 (which infers crowding from funding): this reads crowding DIRECTLY from the census
of who holds what. Thesis: when the visible book suddenly tilts far to one side AND that
side is the more leveraged one, it is fragile -- it unwinds against the crowd.

  Data     census_latest.json, hourly. Per coin the bot keeps its own history of
           imbalance = (tracked long - short) / (long + short) (one value per hour, 168h).
  Signal   z = (imbalance - mean) / std over that history (>= 48 hours needed, so the bot
           is idle for its first two days). Fresh |z| >= 2.5, AND the crowded side's
           notional-weighted leverage >= the other side's -> fade the crowd.
  Trade    stop 3 x ATR(14, 1h) = 1R; 24h time stop; 1% risk x control; max 5 open.
  Filter   coverage >= 10% and >= $2M tracked (logged per signal for later slicing).
"""
import numpy as np

CONFIG = {"start_equity": 10_000, "cycle": "1h", "cycle_offset_s": 420, "min_coverage": 0.10,
          "min_tracked": 2_000_000, "hist_h": 168, "min_hist": 48, "z_entry": 2.5, "atr_n": 14,
          "atr_mult": 3.0, "hold_h": 24, "risk_pct": 0.01, "max_open": 5, "max_age_s": 900}


def imbalance(row):
    L, S = row.get("tracked_long") or 0, row.get("tracked_short") or 0
    return (L - S) / (L + S) if L + S > 0 else None


def fade_side(hist, now_val, lev_long, lev_short, cfg):
    """Pure: -1 fade longs / +1 fade shorts / 0, and the z-score."""
    h = np.asarray(hist, float)
    if len(h) < cfg["min_hist"] or now_val is None:
        return 0, None
    sd = float(h.std(ddof=1))
    if not sd > 0:
        return 0, None
    z = (now_val - float(h.mean())) / sd
    if z >= cfg["z_entry"] and (lev_long or 0) >= (lev_short or 0):
        return -1, z
    if z <= -cfg["z_entry"] and (lev_short or 0) >= (lev_long or 0):
        return 1, z
    return 0, z


def on_cycle(ctx):
    from core import census_feed
    cfg, book = ctx.cfg, ctx.book
    ts, coins = census_feed.latest(cfg["max_age_s"])
    if not coins:
        ctx.log.warning("census stale or missing -- skipping")
        return
    hist = ctx.state.setdefault("imb_hist", {})
    prev = ctx.state.setdefault("prev_side", {})
    prices = ctx.hl.mids()
    for coin, row in coins.items():
        tracked = (row.get("tracked_long") or 0) + (row.get("tracked_short") or 0)
        val = imbalance(row)
        if val is None or (row.get("coverage") or 0) < cfg["min_coverage"] or tracked < cfg["min_tracked"]:
            continue
        h = hist.setdefault(coin, [])
        side, z = fade_side(h, val, row.get("lev_long"), row.get("lev_short"), cfg)
        h.append(round(val, 5))
        del h[:-cfg["hist_h"]]
        fresh = side != 0 and prev.get(coin, 0) != side
        prev[coin] = side
        px = prices.get(coin)
        if not fresh or not px:
            continue
        main_ok = len(book.positions) < cfg["max_open"] and not book.holds(coin)
        if not main_ok and (ctx.shadow is None or ctx.shadow.holds(coin)):
            continue
        df = ctx.candles(coin, "1h", cfg["atr_n"] + 20)
        if len(df) < cfg["atr_n"] + 2:
            continue
        a = float(ctx.ind.atr(df, cfg["atr_n"]).iloc[-1])
        if not a > 0:
            continue
        stop = px - side * cfg["atr_mult"] * a
        m, s = ctx.emit(coin, side, px, stop, cfg["risk_pct"], time_stop_h=cfg["hold_h"], tag="crowding_fade",
                        main=main_ok, meta={"imbalance": round(val, 4), "imb_z": round(z, 2),
                                            "lev_long": row.get("lev_long"), "lev_short": row.get("lev_short"),
                                            "coverage": row.get("coverage"), "census_ts": ts})
        ctx.log.info("SIGNAL %s %s imbalance %.2f z=%.1f lev L/S %s/%s px=%.6g stop=%.6g main=%s shadow=%s",
                     "LONG" if side > 0 else "SHORT", coin, val, z, row.get("lev_long"), row.get("lev_short"),
                     px, stop, bool(m), bool(s))
