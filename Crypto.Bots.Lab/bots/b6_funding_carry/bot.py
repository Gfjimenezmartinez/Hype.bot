"""b6 -- Delta-neutral funding carry (long spot + short perp), hourly.

The parent's script 63 rule, which was shadow-logged but never traded
because no two-leg executor existed. Its 11/4 study found it roughly break-
even after the 0.31% round trip, with 42-60% perp run-ups during holds --
the only strategy here whose return is NOT a price bet, so it diversifies the
others even if its edge is thin.

  Pairs   perps with a liquid USDC spot twin (>= $1M/day; Hyperliquid's
          bridged tokens carry a U prefix: UBTC, UETH, USOL...).
  Entry   current funding AND its 24h mean >= 15% APY, and the 24h mean
          repays the round trip within 168h. Buy spot, short the same number
          of coins on the perp, 25% of equity per leg, max 3 packages.
  Exit    24h mean funding falls below the ~11% APY baseline, or 14 days held,
          or the perp rallies 40% (liquidation guard on the short leg; the
          spot leg is closed with it -- legs never stay half open).

Score it per PACKAGE (both legs together), in dollars and on daily equity.
"""
import uuid

CONFIG = {"start_equity": 10_000, "cycle": "1h", "cycle_offset_s": 150, "score_by": "group", "shadow": False,
          "min_apy": 0.15, "exit_apy": 0.11, "min_spot_vlm": 1_000_000, "max_breakeven_h": 168,
          "round_trip": 2 * (0.0007 + 0.00045 + 2 * 0.0002), "leg_pct": 0.25, "max_packages": 3,
          "max_hold_h": 336, "perp_guard": 0.40}
H_PER_YEAR = 24 * 365


def spot_twins(perps, spots, min_vlm):
    """{perp name: spot market dict} for perps with a liquid USDC spot twin."""
    out = {}
    for m in spots:
        if m["quote"] != "USDC" or not m["mid"] or m["day_vlm"] < min_vlm:
            continue
        base = m["base"][1:] if m["base"].startswith("U") and m["base"][1:] in perps else m["base"]
        if base in perps and (base not in out or m["day_vlm"] > out[base]["day_vlm"]):
            out[base] = m
    return out


def qualifies(rate_now, rates_24h, cfg):
    """Pure entry rule on hourly funding rates."""
    if not rates_24h:
        return False
    avg = sum(rates_24h) / len(rates_24h)
    if rate_now * H_PER_YEAR < cfg["min_apy"] or avg * H_PER_YEAR < cfg["min_apy"]:
        return False
    return cfg["round_trip"] / avg <= cfg["max_breakeven_h"]


def _avg_24h(ctx, coin):
    start = ctx.hl.now_ms() - 24 * 3_600_000
    return [r for _, r in ctx.hl.funding_history(coin, start)][-24:]


def on_cycle(ctx):
    cfg, book = ctx.cfg, ctx.book
    perps = ctx.hl.perp_ctx()
    prices = ctx.hl.mids()
    groups = {}
    for p in book.open_positions():
        groups.setdefault(p.group, []).append(p)
    for gid, legs in groups.items():
        perp_leg = next((p for p in legs if p.kind == "perp"), None)
        if perp_leg is None:
            for p in legs:
                book.close(p, ctx.now, "orphan leg")
            continue
        rates = _avg_24h(ctx, perp_leg.coin)
        apy = sum(rates) / len(rates) * H_PER_YEAR if rates else 0.0
        reason = ("funding faded" if apy < cfg["exit_apy"] else
                  "max hold" if perp_leg.hours_open(ctx.now) >= cfg["max_hold_h"] else None)
        if reason:
            book.close(perp_leg, ctx.now, reason)      # closes the spot leg too (same group)
            ctx.log.info("EXIT carry %s: %s (24h APY %.1f%%)", perp_leg.coin, reason, 100 * apy)
    if len({p.group for p in book.open_positions()}) >= cfg["max_packages"] or ctx.main_halted():
        return
    twins = spot_twins(perps, ctx.hl.spot_markets(), cfg["min_spot_vlm"])
    cands = sorted(twins, key=lambda c: -perps[c]["funding"])
    for coin in cands:
        if len({p.group for p in book.open_positions()}) >= cfg["max_packages"]:
            break
        if book.holds(coin) or perps[coin]["funding"] * H_PER_YEAR < cfg["min_apy"]:
            continue
        rates = _avg_24h(ctx, coin)
        if not qualifies(perps[coin]["funding"], rates, cfg):
            continue
        spot = twins[coin]
        perp_px, spot_px = prices.get(coin), prices.get(spot["pair_id"]) or spot["mid"]
        if not (perp_px and spot_px):
            continue
        qty = book.equity(prices) * cfg["leg_pct"] / perp_px
        gid = uuid.uuid4().hex[:8]
        apy24 = sum(rates) / len(rates) * H_PER_YEAR
        meta = {"apy_now": round(perps[coin]["funding"] * H_PER_YEAR, 4), "apy_24h": round(apy24, 4),
                "spot": spot["pair_id"], "basis": round(perp_px / spot_px - 1, 5)}
        book.open(spot["pair_id"], 1, qty, spot_px, ctx.now, kind="spot", group=gid, tag="carry_spot", meta=meta)
        perp = book.open(coin, -1, qty, perp_px, ctx.now, kind="perp", group=gid, tag="carry_perp",
                         stop=perp_px * (1 + cfg["perp_guard"]), meta=meta)
        ctx.record_signal(coin, -1, perp_px, perp.stop, None, "carry", None, main_p=perp)   # labelled by package
        ctx.log.info("OPEN carry %s: spot %s + perp short, qty=%.6g, APY now %.1f%% / 24h %.1f%%",
                     coin, spot["pair_id"], qty, 100 * meta["apy_now"], 100 * apy24)
