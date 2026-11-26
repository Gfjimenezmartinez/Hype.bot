"""b4 -- Cross-sectional momentum rotation, market-neutral, daily.

The parent's cross_section_study.py design A (rot_ret7_buf), run live:

  Daily at 00:10 UTC, on the 60 most liquid perps (>= $3M/day, >= 60 days of
  history): rank by 7-day return. Long the top 5, short the bottom 5, equal
  notional, 1.5x gross in total (15% of equity per leg; moderate-plus).
  Turnover buffer: a held long is kept while it stays in the top 10 (short:
  bottom 10), so the book only trades names that have really changed rank.
  Disaster stop 25% per leg (a short squeezed 25% is closed, not averaged).

No stops/targets beyond that -- it is a portfolio, so judge it on daily
equity (Sharpe, drawdown, correlation to BTC), not per-trade R.
"""

CONFIG = {"start_equity": 10_000, "cycle": "1d", "cycle_offset_s": 600, "score_by": "equity", "shadow": False,
          "top_n": 60, "min_day_vlm": 3_000_000, "min_history_d": 60, "lookback_d": 7, "k": 5, "buffer_k": 10,
          "gross": 1.5, "disaster_stop": 0.25}


def rank(scores, k, buffer_k, held_long, held_short):
    """Pure: (longs_to_open, shorts_to_open, longs_to_close, shorts_to_close).
    scores: {coin: lookback return}."""
    order = sorted(scores, key=lambda c: -scores[c])
    top_buf, bot_buf = set(order[:buffer_k]), set(order[-buffer_k:])
    close_l = [c for c in held_long if c not in top_buf]
    close_s = [c for c in held_short if c not in bot_buf]
    keep_l = [c for c in held_long if c in top_buf]
    keep_s = [c for c in held_short if c in bot_buf]
    open_l = [c for c in order if c not in keep_l and c not in keep_s][:max(0, k - len(keep_l))]
    open_s = [c for c in reversed(order) if c not in keep_s and c not in keep_l and c not in open_l][:max(0, k - len(keep_s))]
    return open_l, open_s, close_l, close_s


def on_cycle(ctx):
    cfg, book = ctx.cfg, ctx.book
    scores = {}
    for coin in ctx.hl.liquid_perps(cfg["min_day_vlm"], cfg["top_n"]):
        df = ctx.hl.candles(coin, "1d", cfg["min_history_d"] + 2)
        if len(df) < cfg["min_history_d"]:
            continue
        c = df["c"]
        scores[coin] = float(c.iloc[-1] / c.iloc[-1 - cfg["lookback_d"]] - 1)
    if len(scores) < 4 * cfg["k"]:
        ctx.log.warning("only %d coins ranked; skipping rebalance", len(scores))
        return
    held_l = [p.coin for p in book.open_positions() if p.side > 0]
    held_s = [p.coin for p in book.open_positions() if p.side < 0]
    open_l, open_s, close_l, close_s = rank(scores, cfg["k"], cfg["buffer_k"], held_l, held_s)
    prices = ctx.hl.mids()
    for p in book.open_positions():
        if (p.side > 0 and p.coin in close_l) or (p.side < 0 and p.coin in close_s):
            book.close(p, ctx.now, "rebalance", ref_px=prices.get(p.coin))
            ctx.log.info("CLOSE %s %s (rank %s)", p.direction, p.coin, round(scores.get(p.coin, float("nan")), 4))
    if ctx.main_halted():
        return
    leg = book.equity(prices) * cfg["gross"] / (2 * cfg["k"])
    for side, coins in ((1, open_l), (-1, open_s)):
        for coin in coins:
            px = prices.get(coin)
            if not px:
                continue
            p = book.open(coin, side, leg / px, px, ctx.now, stop=px * (1 - side * cfg["disaster_stop"]),
                          tag="xsec_mom", meta={"ret7": round(scores[coin], 4)})
            ctx.record_signal(coin, side, px, p.stop, None, "xsec_mom", None, main_p=p)
            ctx.log.info("OPEN %s %s ret7=%.4f notional=%.0f", p.direction, coin, scores[coin], leg)
