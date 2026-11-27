"""Turn a bot's MAIN book into a target-position batch for the firm's bus.

Target = what the bot holds now, as signed $ notional at the bot's own equity,
with its reference price and current stop -- the "target positions" decision
in docs/QUANT_FIRM_OUTLINE.md. Netting across bots happens in the firm.

SWITCHED OFF (user, 2026-11-25: let the bots run on their own for data
first). PUBLISH_ENABLED must be set to True deliberately, and nothing calls
publish() from the runner yet; book_targets() is pure and tested.
"""
PUBLISH_ENABLED = False


def book_targets(book, prices):
    """{coin: {"notional", "ref_px", "stop"}}; several positions on one coin are summed."""
    out = {}
    for p in book.open_positions():
        if p.kind != "perp":
            continue        # spot legs (b6) need a spot-aware executor; not supported yet
        px = prices.get(p.coin, p.entry_px)
        t = out.setdefault(p.coin, {"notional": 0.0, "ref_px": px, "stop": p.stop})
        t["notional"] += p.side * p.qty * px
        if p.stop is not None and t["stop"] is not None:
            # keep the tighter stop for the coin (closest to price on the position's side)
            t["stop"] = max(t["stop"], p.stop) if p.side > 0 else min(t["stop"], p.stop)
    return out


def publish(bus, bot_name, book, prices, ttl_s=3 * 3600):
    if not PUBLISH_ENABLED:
        return None
    return bus.publish_targets(bot_name, book_targets(book, prices), book.equity(prices), ttl_s=ttl_s)
