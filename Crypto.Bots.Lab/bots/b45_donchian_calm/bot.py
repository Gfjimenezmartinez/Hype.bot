"""b45 -- b1's Donchian trend rules, unchanged, but only CALM entries.

Test of the 2026-11-28 replay finding (research/replay/pyramid_robust.py, 4.8 years, 967 b1
trades): entries on calm coins made the money -- ATR% quintiles 1-2 +219R, quintiles 3-5
-65R; with a causal split at the running median ATR% (0.060), calm +189R (t 2.4) vs wild
-35R (t -0.3). Caveat: most of the calm gain came from the 2023-24 bull run.

  Entry/stop/exit/size  exactly b1, except a new entry is skipped when ATR(20)/price
          > MAX_ATR_PCT (0.060 = median ATR% of b1's replayed entries, fixed, not refit).
          Applies to longs and shorts (shorts kept: they are b1's bear-market hedge).
  Compare against b1 (the control): the difference is the skipped volatile entries alone.
"""
CONFIG = {"start_equity": 10_000, "cycle": "1d", "cycle_offset_s": 300,
          "universe": ["BTC", "ETH", "SOL", "XRP", "BNB", "DOGE", "ADA", "AVAX", "LINK", "LTC", "BCH", "SUI",
                       "HYPE", "TRX", "DOT", "NEAR", "AAVE", "UNI"],
          "entry_n": 20, "exit_n": 10, "atr_n": 20, "atr_mult": 2.0, "risk_pct": 0.01, "max_open": 6,
          "max_atr_pct": 0.060}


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
        main_ok = not held[book.bot] and len(book.positions) < cfg["max_open"]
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
