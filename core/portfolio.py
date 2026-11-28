"""Rebalance a bot's main book to a set of signed notional targets.

Used by the portfolio bots (continuous positions rather than discrete trades).
A target is {coin: signed $ notional}. For each coin:
  * no target / sign flip  -> close the position;
  * size off by more than `band` (relative) -> close and reopen at the new size
    (the paper book has no partial fills; the band keeps turnover low);
  * new coin -> open, with a disaster stop `stop_pct` away (None: no broker stop; the
    bot checks its own, e.g. core/copytrade.disaster_check).
Opens respect the circuit breaker and the lab's gross cap, and are logged for
the bot's ML via ctx.record_signal.
"""
from . import risk


def rebalance(ctx, targets, band=0.3, stop_pct=0.25, tag="", meta=None, min_notional=10.0):
    book, prices = ctx.book, ctx.hl.mids()
    meta = meta or {}
    held = {p.coin: p for p in book.open_positions()}
    for coin, p in held.items():
        tgt = targets.get(coin, 0.0)
        cur = p.side * p.qty * prices.get(coin, p.entry_px)
        if tgt == 0 or (tgt > 0) != (cur > 0):
            book.close(p, ctx.now, "rebalance: exit", ref_px=prices.get(coin))
        elif abs(abs(tgt) - abs(cur)) / abs(cur) > band:
            book.close(p, ctx.now, "rebalance: resize", ref_px=prices.get(coin))
    if ctx.main_halted():
        return
    eq = book.equity(prices)
    for coin, tgt in sorted(targets.items(), key=lambda kv: -abs(kv[1])):
        if book.holds(coin) or abs(tgt) < min_notional:
            continue
        px = prices.get(coin)
        if not px:
            continue
        room = risk.MAX_GROSS_PCT * eq - ctx.gross_exposure()
        notional = min(abs(tgt), max(0.0, room), risk.MAX_NOTIONAL_PCT * eq)
        if notional < min_notional:
            continue
        side = 1 if tgt > 0 else -1
        stop = None if stop_pct is None else px * (1 - side * stop_pct)   # None: the bot checks its own
        p = book.open(coin, side, notional / px, px, ctx.now, stop=stop, tag=tag,
                      meta={k: v for k, v in meta.get(coin, {}).items()})
        ctx.record_signal(coin, side, px, p.stop, None, tag, None, main_p=p)
        ctx.log.info("OPEN %s %s notional=%.0f (target %.0f)", p.direction, coin, notional, tgt)
