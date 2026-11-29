"""b49 -- b1's Donchian rules with BOTH 2026-11-28 changes: calm entries only (b45) AND one
add-on to clear winners (b44). b1, b44 and b45 are its controls, so each change and the
combination can be read off the live records.

  Entry/stop/exit/size  exactly b1, except a new entry is skipped when ATR(20)/price > 0.060.
  Add-on  once, at the daily cycle on day 10 of a position, if its open R >= +1.5: one more
          position of the same quantity, stop at the original entry; channel exit closes both.
  Evidence: research/replay/pyramid.py, pyramid_robust.py (Binance 2022-2026); replayed as a
  bot before launch (docs/EDGE_RESEARCH_PLAN.md).
"""
from core import risk as risk_mod

CONFIG = {"start_equity": 10_000, "cycle": "1d", "cycle_offset_s": 300,
          "universe": ["BTC", "ETH", "SOL", "XRP", "BNB", "DOGE", "ADA", "AVAX", "LINK", "LTC", "BCH", "SUI",
                       "HYPE", "TRX", "DOT", "NEAR", "AAVE", "UNI"],
          "entry_n": 20, "exit_n": 10, "atr_n": 20, "atr_mult": 2.0, "risk_pct": 0.01, "max_open": 6,
          "add_day": 10, "add_r": 1.5, "max_atr_pct": 0.060}


def signal(df, entry_n=20):
    """+1 / -1 / 0 from closed daily bars (h/l/c)."""
    if len(df) < entry_n + 2:
        return 0
    c = df["c"].iloc[-1]
    prior = df.iloc[-entry_n - 1:-1]
    if c > prior["h"].max():
        return 1
    if c < prior["l"].min():
        return -1
    return 0


def exit_level(df, side, exit_n=10):
    """Trailing channel level from the prior exit_n days (excluding the last bar)."""
    prior = df.iloc[-exit_n - 1:-1]
    return float(prior["l"].min()) if side > 0 else float(prior["h"].max())


def n_parents(bk):
    """Open positions excluding add-ons (add-ons never take a max_open slot)."""
    return sum(1 for p in bk.positions.values() if p.tag != "pyramid")


def maybe_add(ctx, bk, coin, close, px):
    """One add-on per parent at day >= add_day if open R >= add_r (see module docstring)."""
    cfg = ctx.cfg
    pos = bk.open_positions(coin=coin)
    added = {p.meta.get("parent") for p in pos if p.tag == "pyramid"}
    for p in pos:
        if p.tag == "pyramid" or p.id in added or not px:
            continue
        risk = abs(p.entry_px - p.init_stop) if p.init_stop else 0
        age_h = p.hours_open(ctx.now)
        if risk <= 0 or not (24 * cfg["add_day"] <= age_h < 24 * (cfg["add_day"] + 1)):
            continue                      # ONE check, on the day-add_day cycle (as replay-tested)
        r_open = p.side * (close - p.entry_px) / risk
        if r_open < cfg["add_r"]:
            continue
        qty = p.qty
        if bk is ctx.book:
            if ctx.main_halted():
                continue
            room = risk_mod.MAX_GROSS_PCT * bk.equity() - ctx.gross_exposure()
            qty = min(qty, max(0.0, room) / px)
            if qty * px < 10:
                ctx.log.info("ADD skipped [%s] %s: no gross room", bk.bot, coin)
                continue
        a = bk.open(coin, p.side, qty, px, ctx.now, stop=p.entry_px, tag="pyramid",
                    meta={"parent": p.id, "open_r": round(r_open, 3), "day": round(p.hours_open(ctx.now) / 24, 1)})
        if a:
            bk.set_stop(a, p.stop)        # never looser than the parent's ratcheted channel stop
            ctx.log.info("ADD [%s] %s %s qty=%.6g at %.6g (parent %s open R %+.2f, stop %.6g)",
                         bk.bot, p.direction, coin, qty, px, p.id, r_open, a.stop)


def on_cycle(ctx):
    cfg, book = ctx.cfg, ctx.book
    live = set(ctx.hl.perp_ctx())
    prices = ctx.hl.mids()
    for coin in cfg["universe"]:
        if coin not in live:
            continue
        df = ctx.candles(coin, "1d", 80)
        if len(df) < cfg["entry_n"] + 2:
            continue
        close = float(df["c"].iloc[-1])
        held = {}
        for bk in ctx.books():
            held[bk.bot] = bool(bk.open_positions(coin=coin))
            for p in bk.open_positions(coin=coin):
                lvl = exit_level(df, p.side, cfg["exit_n"])
                if (close - lvl) * p.side < 0:
                    bk.close(p, ctx.now, "channel exit", ref_px=prices.get(coin))
                    ctx.log.info("EXIT [%s] %s %s channel %.6g", bk.bot, p.direction, coin, lvl)
                else:
                    bk.set_stop(p, lvl)
            maybe_add(ctx, bk, coin, close, prices.get(coin))
        main_ok = not held[book.bot] and n_parents(book) < cfg["max_open"]
        shadow_ok = ctx.shadow is not None and not held[ctx.shadow.bot]
        if not (main_ok or shadow_ok):
            continue
        side = signal(df, cfg["entry_n"])
        if not side:
            continue
        px = prices.get(coin)
        a = float(ctx.ind.atr(df, cfg["atr_n"]).iloc[-1])
        if not (px and a > 0):
            continue
        if a / px > cfg["max_atr_pct"]:
            ctx.log.info("SKIP %s %s: ATR %.1f%% > %.1f%% (too volatile)", "LONG" if side > 0 else "SHORT",
                         coin, a / px * 100, cfg["max_atr_pct"] * 100)
            continue
        stop = px - side * cfg["atr_mult"] * a
        m, s = ctx.emit(coin, side, px, stop, cfg["risk_pct"], tag="donchian", main=main_ok, shadow=shadow_ok,
                        meta={"atr_pct": a / px, "breakout_pct": close / exit_level(df, -side, cfg["entry_n"]) - 1})
        ctx.log.info("SIGNAL %s %s px=%.6g stop=%.6g main=%s shadow=%s", "LONG" if side > 0 else "SHORT",
                     coin, px, stop, bool(m), bool(s))
