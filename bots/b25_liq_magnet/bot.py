"""b25 -- Liquidation magnet (edge #1a, docs/EDGE_RESEARCH_PLAN.md). Untested before launch:
this bot IS the forward test; research/edge/positioning_study.py is the offline one.

Hyperliquid shows every position's liquidation price (collectors/census.py). Thesis: a
large, lopsided cluster of liquidations close to price gets hunted -- whoever pushes price
into it is paid by the forced orders -- so price is pulled toward the heavier side.

  Data     census_latest.json (5-min census; skipped if older than 15 min). Coins with
           coverage >= MIN_COVERAGE of OI and >= $2M tracked notional only.
  Signal   up = short liquidations within 2% ABOVE mark, dn = long liquidations within
           2% BELOW. LONG if up >= 3 x dn and up >= 2% of tracked notional (mirror for SHORT).
           Fresh signals only (the side must change for the coin to fire again).
  Trade    target = the far edge of the densest liquidation bin on that side (inside 2%),
           so the price must run through the cluster; stop at the same distance on the
           other side (1R = the target distance, min 0.4%); 4h time stop.
  Size     1% risk x optimal control; max 5 open (main); shadow takes every signal.
Coverage is logged with every signal so results can later be split by how much of the
book the census actually saw.
"""
CONFIG = {"start_equity": 10_000, "cycle": "15m", "cycle_offset_s": 150, "min_coverage": 0.10,
          "min_tracked": 2_000_000, "near_pct": 2.0, "ratio": 3.0, "min_share": 0.02, "min_stop": 0.004,
          "hold_h": 4, "risk_pct": 0.01, "max_open": 5, "max_age_s": 900}


def magnet(row, cfg, bin_w):
    """Pure: (side, target_dist) or (0, None). target_dist is a positive fraction of mark."""
    tracked = (row.get("tracked_long") or 0) + (row.get("tracked_short") or 0)
    if (row.get("coverage") or 0) < cfg["min_coverage"] or tracked < cfg["min_tracked"]:
        return 0, None
    up, dn = row.get("liqS_2") or 0, row.get("liqL_2") or 0
    side = 1 if (up >= cfg["ratio"] * dn and up >= cfg["min_share"] * tracked) else \
        -1 if (dn >= cfg["ratio"] * up and dn >= cfg["min_share"] * tracked) else 0
    if not side:
        return 0, None
    lim = cfg["near_pct"] / 100 / bin_w
    bins = {int(k[1:]): v for k, v in (row.get("liq_bins") or {}).items()
            if k[0] == ("S" if side > 0 else "L")}
    near = {k: v for k, v in bins.items() if (0 <= k < lim if side > 0 else -lim <= k < 0)}
    if not near:
        return 0, None
    k = max(near, key=near.get)
    far_edge = (k + 1) * bin_w if side > 0 else -k * bin_w          # run THROUGH the cluster
    return side, far_edge


def on_cycle(ctx):
    from core import census_feed
    cfg, book = ctx.cfg, ctx.book
    ts, coins = census_feed.latest(cfg["max_age_s"])
    if not coins:
        ctx.log.warning("census stale or missing -- skipping")
        return
    bin_w = census_feed.bin_width()
    prev = ctx.state.setdefault("prev_side", {})
    prices = ctx.hl.mids()
    for coin, row in coins.items():
        side, dist = magnet(row, cfg, bin_w)
        fresh = side != 0 and prev.get(coin, 0) != side
        prev[coin] = side
        px = prices.get(coin)
        if not fresh or not px:
            continue
        main_ok = len(book.positions) < cfg["max_open"] and not book.holds(coin)
        if not main_ok and (ctx.shadow is None or ctx.shadow.holds(coin)):
            continue
        d = max(dist, cfg["min_stop"])
        target, stop = px * (1 + side * d), px * (1 - side * d)
        tracked = row["tracked_long"] + row["tracked_short"]
        m, s = ctx.emit(coin, side, px, stop, cfg["risk_pct"], target=target, time_stop_h=cfg["hold_h"],
                        tag="liq_magnet", main=main_ok,
                        meta={"liq_up2": row.get("liqS_2"), "liq_dn2": row.get("liqL_2"), "tracked": tracked,
                              "coverage": row.get("coverage"), "target_pct": round(d * 100, 3),
                              "census_ts": ts})
        ctx.log.info("SIGNAL %s %s liq up=%.0f dn=%.0f (cov %.0f%%) px=%.6g tgt=%.6g stop=%.6g main=%s shadow=%s",
                     "LONG" if side > 0 else "SHORT", coin, row.get("liqS_2") or 0, row.get("liqL_2") or 0,
                     100 * (row.get("coverage") or 0), px, target, stop, bool(m), bool(s))
