"""Paper execution for the firm: ONE netted account (user: one main wallet for
now, sub-accounts per bot later).

Each pass trades only the DIFFERENCE between the risk-checked net target and
the current net position per coin, skipping changes smaller than the larger of
Hyperliquid's $10 minimum and a `band` fraction of the target (so tiny drifts
don't churn fees). Fills use the same cost model as the bots' paper books
(mid +- 0.02% slippage, 0.045% taker).

Attribution: every bot also has a VIRTUAL ledger -- its share of the firm,
marked at the bot's own reference prices with no costs. Firm P&L minus the
sum of virtual P&L = implementation shortfall (fees, slippage, netting
savings). That separates "the strategy is bad" from "execution is bad".

Live trading is NOT built: there is no order placement code here at all.
"""
import json
import os

from core.paper import PERP_TAKER, SLIPPAGE

MIN_ORDER_USD = 10.0


class NetLedger:
    """Signed net position per coin with average-price accounting."""

    def __init__(self, equity):
        self.start_equity, self.realized, self.fees = float(equity), 0.0, 0.0
        self.pos = {}                      # coin -> [qty, avg_px]

    def trade(self, coin, dqty, px):
        q, avg = self.pos.get(coin, [0.0, 0.0])
        fee = abs(dqty) * px * PERP_TAKER
        self.fees += fee
        if q == 0 or q * dqty > 0:                         # open or add
            nq = q + dqty
            self.pos[coin] = [nq, (q * avg + dqty * px) / nq]
        else:                                              # reduce, close or flip
            closed = min(abs(dqty), abs(q)) * (1 if q > 0 else -1)
            self.realized += closed * (px - avg)
            nq = q + dqty
            if abs(nq) < 1e-12:
                self.pos.pop(coin, None)
            elif nq * q > 0:
                self.pos[coin] = [nq, avg]
            else:
                self.pos[coin] = [nq, px]                  # flipped: new avg at the fill
        return fee

    def notional(self, prices):
        return {c: q * prices.get(c, a) for c, (q, a) in self.pos.items()}

    def equity(self, prices):
        unreal = sum(q * (prices.get(c, a) - a) for c, (q, a) in self.pos.items())
        return self.start_equity + self.realized - self.fees + unreal

    def to_dict(self):
        return {"start_equity": self.start_equity, "realized": self.realized, "fees": self.fees, "pos": self.pos}

    @classmethod
    def from_dict(cls, d):
        n = cls(d["start_equity"])
        n.realized, n.fees, n.pos = d["realized"], d["fees"], {k: list(v) for k, v in d["pos"].items()}
        return n


def rebalance(ledger, targets, prices, band=0.05, on_fill=None):
    """Trade the ledger toward {coin: signed $}. Returns the list of fills."""
    fills = []
    cur = ledger.notional(prices)
    for coin in sorted(set(targets) | set(cur)):
        px = prices.get(coin)
        if not px:
            continue
        tgt, now = targets.get(coin, 0.0), cur.get(coin, 0.0)
        delta = tgt - now
        if abs(delta) < max(MIN_ORDER_USD, band * abs(tgt)) and not (tgt == 0 and now != 0):
            continue
        side = 1 if delta > 0 else -1
        fill = px * (1 + side * SLIPPAGE)
        dqty = delta / px
        if tgt == 0:
            dqty = -ledger.pos.get(coin, [0.0])[0]          # close exactly, no dust
        fee = ledger.trade(coin, dqty, fill)
        fills.append({"coin": coin, "qty": dqty, "px": fill, "fee": fee})
        if on_fill:
            on_fill(coin, dqty, fill, fee)
    return fills


class Attribution:
    """Per-bot virtual ledgers marked at the bots' own prices, no costs."""

    def __init__(self):
        self.books = {}                    # bot -> {coin: [qty, last_px]}
        self.pnl = {}

    def update(self, contributions, prices):
        """contributions: {coin: {bot: $ at the firm}} after this pass."""
        for bot, book in self.books.items():           # mark to market first
            for coin, (q, last) in book.items():
                px = prices.get(coin, last)
                self.pnl[bot] = self.pnl.get(bot, 0.0) + q * (px - last)
                book[coin][1] = px
        new = {}
        for coin, by_bot in contributions.items():
            for bot, dollars in by_bot.items():
                px = prices.get(coin)
                if px:
                    new.setdefault(bot, {})[coin] = [dollars / px, px]
        self.books = new
        for bot in new:
            self.pnl.setdefault(bot, 0.0)
        return dict(self.pnl)

    def to_dict(self):
        return {"books": self.books, "pnl": self.pnl}

    @classmethod
    def from_dict(cls, d):
        a = cls()
        a.books, a.pnl = d["books"], d["pnl"]
        return a


def save_state(path, **parts):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump({k: v.to_dict() if hasattr(v, "to_dict") else v for k, v in parts.items()}, f, indent=1)
    os.replace(tmp, path)
