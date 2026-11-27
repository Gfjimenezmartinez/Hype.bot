"""Allocator ("portfolio manager"): how much of each bot the firm runs.

It never chooses coins or directions. Each bot's targets are in dollars at the
bot's OWN equity; the allocator rescales them to the firm:

    firm_notional[coin] = sum_b  w_b * firm_equity * (bot_notional_b[coin] / bot_equity_b)

then nets across bots (b2 long ETH + b5 short ETH -> one net ETH position).

Weights: only PROMOTED bots get capital (README promotion rules). Stage 1 is
equal weight among them; stage 2 (later) is risk parity shrunk toward equal.
"""


def equal_weights(promoted):
    return {b: 1.0 / len(promoted) for b in promoted} if promoted else {}


def allocate(bot_books, weights, firm_equity):
    """bot_books: Bus.latest_targets() output. Returns (net {coin: $},
    contributions {coin: {bot: $}}, reference prices {coin: px})."""
    net, contrib, ref = {}, {}, {}
    for bot, book in bot_books.items():
        w = weights.get(bot, 0.0)
        eq = book.get("equity") or 0.0
        if w <= 0 or eq <= 0:
            continue
        for coin, t in book["targets"].items():
            dollars = w * firm_equity * t["notional"] / eq
            net[coin] = net.get(coin, 0.0) + dollars
            contrib.setdefault(coin, {})[bot] = dollars
            ref[coin] = t["ref_px"]
    return net, contrib, ref
