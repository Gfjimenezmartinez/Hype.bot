"""b12 -- Cross-sectional perp carry (the futures "carry" factor: Koijen, Moskowitz,
Pedersen & Vrugt 2018, "Carry"), market-neutral, daily.

Differs from b6: b6 hedges one coin's perp with its own spot (pure funding,
no price risk, needs a spot twin). This trades perps only, across the whole
universe: short the coins whose longs pay the most funding, long the coins
whose shorts pay the most -- collecting funding on both legs, with the
market move hedged by the other side of the book.

  Rank     daily 00:40 UTC, 60 most liquid perps by their 72h mean funding.
  Book     short the 5 highest-funding coins, long the 5 most-negative,
           equal notional, 1.5x gross; turnover buffer: a held leg is kept
           while it stays in the top/bottom 10.
  Risk     disaster stop 25% per leg. Crowded-long coins can keep rallying
           (that is why funding is high) -- the bet is that funding paid
           exceeds that drift on average.
P&L includes the funding actually paid/received each hour.
"""
import numpy as np

CONFIG = {"start_equity": 10_000, "cycle": "1d", "cycle_offset_s": 2400, "shadow": False, "score_by": "equity",
          "top_n": 60, "min_day_vlm": 3_000_000, "funding_h": 72, "k": 5, "buffer_k": 10, "gross": 1.5,
          "band": 0.5, "disaster_stop": 0.25}


def select(f72, held_long, held_short, cfg):
    """Pure: (longs, shorts) after the turnover buffer. f72: {coin: mean hourly funding}."""
    order = sorted(f72, key=f72.get)                    # most negative first
    lo_buf, hi_buf = set(order[:cfg["buffer_k"]]), set(order[-cfg["buffer_k"]:])
    longs = [c for c in held_long if c in lo_buf]
    shorts = [c for c in held_short if c in hi_buf]
    longs += [c for c in order if c not in longs and c not in shorts][:cfg["k"] - len(longs)]
    shorts += [c for c in reversed(order) if c not in shorts and c not in longs][:cfg["k"] - len(shorts)]
    return longs, shorts


def on_cycle(ctx):
    cfg = ctx.cfg
    start = ctx.hl.now_ms() - cfg["funding_h"] * 3_600_000
    f72 = {}
    for coin in ctx.hl.liquid_perps(cfg["min_day_vlm"], cfg["top_n"]):
        try:
            rates = [r for _, r in ctx.hl.funding_history(coin, start)]
        except Exception:
            continue
        if len(rates) >= cfg["funding_h"] * 0.8:
            f72[coin] = float(np.mean(rates))
    if len(f72) < 4 * cfg["k"]:
        ctx.log.warning("only %d coins with funding history", len(f72))
        return
    held_l = [p.coin for p in ctx.book.open_positions() if p.side > 0]
    held_s = [p.coin for p in ctx.book.open_positions() if p.side < 0]
    longs, shorts = select(f72, held_l, held_s, cfg)
    eq = ctx.book.equity()
    leg = eq * cfg["gross"] / (2 * cfg["k"])
    targets = {c: leg for c in longs}
    targets.update({c: -leg for c in shorts})
    ctx.log.info("carry book: long %s / short %s (72h APY %s)", longs, shorts,
                 {c: round(f72[c] * 24 * 365 * 100, 1) for c in longs + shorts})
    ctx.portfolio.rebalance(ctx, targets, band=cfg["band"], stop_pct=cfg["disaster_stop"], tag="xsec_carry",
                            meta={c: {"funding_apy_72h": round(f72[c] * 24 * 365, 4)} for c in targets})
