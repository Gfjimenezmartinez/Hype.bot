"""b27 -- Follow the smart money's position CHANGES (edge #1e, docs/EDGE_RESEARCH_PLAN.md).
Untested before launch.

'Smart' = leaderboard accounts with >= $250k, profitable all-time AND this month
(collectors/census.py). Their LEVEL of net position is dominated by hedgers (spot-long,
perp-short basis books: at launch the smart set was net -$190M BTC), so the bot follows
only a sudden CHANGE in it -- someone informed adding or cutting size.

  Data     census_latest.json, hourly; the bot keeps each coin's smart net notional history.
  Signal   flow = (smart_net now - 1h ago) / tracked notional; z vs the coin's own
           history of hourly flows (>= 48 needed). Fresh |z| >= 2.5 with >= 5 smart
           accounts in the coin -> trade WITH the flow.
  Trade    stop 3 x ATR(14, 1h) = 1R; 24h time stop; 1% risk x control; max 5 open.
"""
import numpy as np

CONFIG = {"start_equity": 10_000, "cycle": "1h", "cycle_offset_s": 480, "min_coverage": 0.10,
          "min_tracked": 2_000_000, "min_smart_n": 5, "hist_h": 168, "min_hist": 48, "z_entry": 2.5,
          "atr_n": 14, "atr_mult": 3.0, "hold_h": 24, "risk_pct": 0.01, "max_open": 5, "max_age_s": 900}


def flow_side(flows, flow_now, cfg):
    f = np.asarray(flows, float)
    if len(f) < cfg["min_hist"] or flow_now is None:
        return 0, None
    sd = float(f.std(ddof=1))
    if not sd > 0:
        return 0, None
    z = (flow_now - float(f.mean())) / sd
    return (1 if z >= cfg["z_entry"] else -1 if z <= -cfg["z_entry"] else 0), z


def on_cycle(ctx):
    from core import census_feed
    cfg, book = ctx.cfg, ctx.book
    ts, coins = census_feed.latest(cfg["max_age_s"])
    if not coins:
        ctx.log.warning("census stale or missing -- skipping")
        return
    last = ctx.state.setdefault("last_smart", {})
    flows = ctx.state.setdefault("flow_hist", {})
    prev = ctx.state.setdefault("prev_side", {})
    prices = ctx.hl.mids()
    for coin, row in coins.items():
        tracked = (row.get("tracked_long") or 0) + (row.get("tracked_short") or 0)
        net = row.get("smart_net")
        if net is None or tracked < cfg["min_tracked"] or (row.get("coverage") or 0) < cfg["min_coverage"]:
            continue
        before = last.get(coin)
        last[coin] = net
        if before is None:
            continue
        flow = (net - before) / tracked
        h = flows.setdefault(coin, [])
        side, z = flow_side(h, flow, cfg)
        h.append(round(flow, 6))
        del h[:-cfg["hist_h"]]
        if (row.get("smart_n") or 0) < cfg["min_smart_n"]:
            side = 0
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
        m, s = ctx.emit(coin, side, px, stop, cfg["risk_pct"], time_stop_h=cfg["hold_h"], tag="smart_follow",
                        main=main_ok, meta={"smart_flow": round(flow, 5), "flow_z": round(z, 2),
                                            "smart_net": net, "smart_n": row.get("smart_n"),
                                            "coverage": row.get("coverage"), "census_ts": ts})
        ctx.log.info("SIGNAL %s %s smart flow %+.2f%% of tracked (z=%.1f, n=%s) px=%.6g stop=%.6g main=%s shadow=%s",
                     "LONG" if side > 0 else "SHORT", coin, flow * 100, z, row.get("smart_n"), px, stop,
                     bool(m), bool(s))
