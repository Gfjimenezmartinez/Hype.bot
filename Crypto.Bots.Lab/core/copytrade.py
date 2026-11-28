"""Mirror one Hyperliquid account's perp book (b34-b43, added 2026-11-28).

Hyperliquid is on-chain: any address's open positions are public through the
info API (clearinghouseState). A copy bot reads its leader's book every cycle
and holds the same positions at the same leverage, scaled to its own equity:

  target_notional[coin] = leader_signed_notional[coin] / leader_account_value * our_equity

then the lab's caps apply -- at most 1x equity per coin (risk.MAX_NOTIONAL_PCT)
and 3x gross (risk.MAX_GROSS_PCT); a leader running more leverage than that is
scaled down proportionally across the whole book, so the MIX of positions stays
the leader's. core.portfolio.rebalance does the trading (band, ML signal rows);
disaster_check() closes a position 25% against us, on the live mid each cycle. The copy is late by up to one cycle, pays taker fees, and
can't see orders the leader hasn't filled yet -- that lag cost is part of what
these bots measure.

Every cycle also appends the leader's book to <data_dir>/leader_book.csv
(time, account value, signed notional and leverage per coin) -- the raw
record of the leader's decisions, for an imitation model later.
"""
import csv
import os

from . import hl, risk

LEADER_COLS = ["time", "leader", "account_value", "coin", "signed_notional", "leverage", "entry_px"]


def leader_book(address):
    """(account_value, {coin: (signed_notional, leverage, entry_px)}). Raises on API failure."""
    st = hl.info({"type": "clearinghouseState", "user": address}, weight=2)
    av = float(st["marginSummary"]["accountValue"])
    book = {}
    for ap in st.get("assetPositions", []):
        p = ap.get("position", ap)
        szi = float(p.get("szi") or 0)
        if szi == 0:
            continue
        ntl = abs(float(p.get("positionValue") or 0))
        lev = (p.get("leverage") or {}).get("value")
        book[p["coin"]] = (ntl if szi > 0 else -ntl, None if lev is None else float(lev),
                           float(p.get("entryPx") or 0) or None)
    return av, book


def targets(leader_av, leader_pos, our_equity, max_coin=risk.MAX_NOTIONAL_PCT, max_gross=risk.MAX_GROSS_PCT):
    """Pure: {coin: our signed $ target}. Empty when the leader is flat or (near) empty."""
    if not leader_av or leader_av < 1_000:
        return {}
    cap = max_coin * our_equity
    tg = {c: max(-cap, min(cap, v[0] / leader_av * our_equity)) for c, v in leader_pos.items()}
    gross = sum(abs(v) for v in tg.values())
    if gross > max_gross * our_equity:
        k = max_gross * our_equity / gross
        tg = {c: v * k for c, v in tg.items()}
    return tg


def log_leader(data_dir, now_iso, address, av, pos):
    path = os.path.join(data_dir, "leader_book.csv")
    os.makedirs(data_dir, exist_ok=True)
    new = not os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(LEADER_COLS)
        if not pos:
            w.writerow([now_iso, address, round(av, 2), "", 0, "", ""])
        for c, (ntl, lev, epx) in sorted(pos.items()):
            w.writerow([now_iso, address, round(av, 2), c, round(ntl, 2), lev, epx])


def disaster_check(ctx, prices):
    """Close any copy position whose live mid has crossed its disaster level.

    The disaster stop (CONFIG disaster_stop, 25%) is checked here, against the mid, every
    cycle -- not by the broker. The broker bar-checks a stop that far from price once an
    hour with one candle request per position; across ~320 copy positions that was ~6,500
    weight/hour, a third of the lab's API budget (found 2026-11-28). A 25% move is never
    missed by a 5-minute mid check; the fill is the mid at the check (plus slippage), which
    is at or beyond the level, so this is no kinder than a bar-checked stop.
    Positions opened before this change carry a broker stop: it moves into meta here."""
    for p in list(ctx.book.open_positions(tag="copy")):
        if p.stop is not None:
            p.meta["disaster_px"], p.stop = p.stop, None
        lvl, px = p.meta.get("disaster_px"), prices.get(p.coin)
        if lvl and px and (px - lvl) * p.side <= 0:
            ctx.book.close(p, ctx.now, "disaster stop", ref_px=px)
            ctx.log.info("DISASTER STOP %s %s at %.6g (level %.6g)", p.direction, p.coin, px, lvl)


def run_cycle(ctx):
    """Shared on_cycle for every copy bot: CONFIG needs leader, band, disaster_stop."""
    from .paper import iso
    cfg = ctx.cfg
    prices = hl.mids()
    disaster_check(ctx, prices)                    # first, so it runs even if the leader call fails
    av, pos = leader_book(cfg["leader"])           # raises -> cycle retried next tick
    log_leader(ctx.bot.data_dir, iso(ctx.now), cfg["leader"], av, pos)
    tg = targets(av, pos, ctx.book.equity())
    lev = sum(abs(v[0]) for v in pos.values()) / av if av > 0 else 0.0
    ctx.state["leader_last"] = {"time": iso(ctx.now), "account_value": round(av, 2), "n_pos": len(pos),
                                "gross_lev": round(lev, 2)}
    ctx.log.info("leader %s: equity $%.0f, %d positions, %.2fx gross -> %d targets",
                 cfg["leader"][:10], av, len(pos), lev, len(tg))
    stop = cfg["disaster_stop"]
    ctx.portfolio.rebalance(ctx, tg, band=cfg["band"], stop_pct=None, tag="copy",
                            meta={c: {"leader_ntl": round(pos[c][0], 2), "leader_lev": pos[c][1],
                                      "leader_av": round(av, 2), "leader_gross": round(lev, 2),
                                      "disaster_px": prices[c] * (1 - (1 if v > 0 else -1) * stop)}
                                  for c, v in tg.items() if prices.get(c)})
