"""b73 -- QUIET-RANGE BREAKOUT on 4h bars, both directions (forward test, 2026-11-29).

The firm's alpha book leans short (b21, b20, b44); nothing in it is built to earn in a sharp
move either way. This bot buys/sells the break of a range that formed while the coin was
unusually quiet FOR THAT COIN -- the closest a perp-only book gets to a long straddle.

Rule (research/volbreak/vol_breakout.py; fixed before the results), on closed 4h bars:
  quiet     realised vol of the last 30 bars (5 days) in the bottom 10% of that statistic over
            the coin's previous 1,080 bars (180 days), on the bar BEFORE the breakout
  breakout  close above the prior 30 bars' highest high -> LONG; below the lowest low -> SHORT
  stop      the other side of the 30-bar range, clipped to 1-15% (1R)
  manage    stop to entry once the trade is +1R; time stop 30 bars (120h); no target
  universe  40 most liquid Hyperliquid perps; one position per coin; 1% risk x control
  main      at most MAX_OPEN; when more fire at once, the quietest first. Shadow takes all.
b45 (b1 with calm entries) is related but different: daily bars, an ABSOLUTE ATR% cap, 18 coins.

Evidence (net of 0.13% round trip):
  Binance 2022+  1,473 trades +0.113R (t 1.69) vs every breakout (control) +0.044R;
                 BTC-hedged alpha +0.046R (t 1.39); halves +0.045 / +0.181R -- the gain over
                 the control is all in the 2nd half.
  Hyperliquid    79 trades +0.835R (t 1.48), control +0.140R; hedged alpha +0.36R (t 2.33).
  Convexity      trades entered before BTC moved > 10% within 5 days: +1.23R (130 trades);
                 all other trades ~0 (+0.005R). It pays in crashes and squeezes.
Kill rule (written now): after 60 closed trades, retire unless mean R > 0 and it beats the
  control computed live from the same bars (logged in signals meta: quiet rank on every breakout).
"""
import numpy as np

TAG = "quiet_breakout"
CONFIG = {"start_equity": 10_000, "cycle": "4h", "cycle_offset_s": 120, "top_n": 40, "min_day_vlm": 3_000_000,
          "n_range": 30, "n_vol": 30, "n_hist": 1080, "quiet_pct": 0.10, "stop_band": (0.01, 0.15),
          "hold_bars": 30, "bar_h": 4, "risk_pct": 0.01, "max_open": 6}


def quiet_rank(c, n_vol, n_hist, at=-2):
    """Percentile of the n_vol-bar realised vol at bar `at` within the n_hist values before it."""
    r = np.diff(np.log(np.asarray(c, float)))
    if len(r) < n_vol + n_hist // 2 + abs(at):
        return None
    rv = np.array([r[i - n_vol:i].std(ddof=1) for i in range(n_vol, len(r) + 1)])   # rv[k] ends at bar k+n_vol
    end = len(rv) + at + 1                     # rv index for bar `at` of c
    cur = rv[end - 1]
    hist = rv[max(0, end - n_hist):end - 1]            # the n_hist-bar window's other n_hist-1 values
    if len(hist) < n_hist // 2 - 1:                    # (as the study's rolling(n_hist).apply)
        return None
    return float((hist < cur).mean())


def breakout(df, n_range):
    """(side, range_high, range_low) from the last closed bar vs the prior n_range bars."""
    if len(df) < n_range + 2:
        return 0, None, None
    prior = df.iloc[-n_range - 1:-1]
    hi, lo, c = float(prior["h"].max()), float(prior["l"].min()), float(df["c"].iloc[-1])
    return (1 if c > hi else -1 if c < lo else 0), hi, lo


def plan(df, cfg):
    """Pure: None, or dict(side, stop_pct, rank) for a quiet breakout on the last closed bar."""
    side, hi, lo = breakout(df, cfg["n_range"])
    if side == 0:
        return None
    rank = quiet_rank(df["c"].values, cfg["n_vol"], cfg["n_hist"], at=-2)
    if rank is None:
        return None
    c = float(df["c"].iloc[-1])
    level = lo if side > 0 else hi
    sp = float(np.clip(abs(c / level - 1), *cfg["stop_band"]))
    return {"side": side, "stop_pct": sp, "rank": rank, "quiet": rank <= cfg["quiet_pct"]}


def manage(ctx):
    """Stop to entry once a trade has gone +1R (risk = |entry - initial stop|)."""
    for bk in ctx.books():
        for p in bk.open_positions(tag=TAG):
            if not p.init_stop or p.best_px is None:
                continue
            risk = abs(p.entry_px - p.init_stop)
            if p.side * (p.best_px - p.entry_px) >= risk and p.side * (p.stop - p.entry_px) < 0:
                bk.set_stop(p, p.entry_px)


def on_cycle(ctx):
    cfg, book = ctx.cfg, ctx.book
    prices = ctx.hl.mids()
    cands = []
    for coin in ctx.hl.liquid_perps(cfg["min_day_vlm"], cfg["top_n"]):
        if book.holds(coin) and (ctx.shadow is None or ctx.shadow.holds(coin)):
            continue
        df = ctx.candles(coin, "4h", cfg["n_hist"] + cfg["n_vol"] + cfg["n_range"] + 10)
        p = plan(df, cfg)
        if p is None:
            continue
        if not p["quiet"]:
            ctx.log.info("breakout %s %s not quiet (rank %.2f): control only, no trade",
                         "LONG" if p["side"] > 0 else "SHORT", coin, p["rank"])
            continue
        cands.append((p["rank"], coin, p))
    cands.sort()                                         # quietest first for the main book's slots
    for rank, coin, p in cands:
        px = prices.get(coin)
        if not px:
            continue
        side, sp = p["side"], p["stop_pct"]
        main_ok = len(book.positions) < cfg["max_open"] and not book.holds(coin)
        m, s = ctx.emit(coin, side, px, px * (1 - side * sp), cfg["risk_pct"],
                        time_stop_h=cfg["hold_bars"] * cfg["bar_h"], tag=TAG, main=main_ok,
                        meta={"quiet_rank": round(rank, 3), "stop_pct": round(sp, 4)})
        ctx.log.info("SIGNAL %s %s quiet rank %.2f stop %.2f%% px=%.6g main=%s shadow=%s",
                     "LONG" if side > 0 else "SHORT", coin, rank, 100 * sp, px, bool(m), bool(s))
