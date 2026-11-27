"""b28 -- Cross-venue funding spread, market-neutral (edge #3a, docs/EDGE_RESEARCH_PLAN.md).
Untested before launch; research/edge/funding_spread_study.py is the historical check.

Not b12 (ranks HL funding LEVELS) and not b18 (funding vs its own history): this ranks
how much RICHER HL funding is than Binance/Bybit funding on the same coin. A coin whose HL
longs pay far more than the rest of the market's longs is locally crowded on HL; the bet
is that HL price underperforms -- and the short leg is paid the richer HL funding too.

  Data     HL predictedFundings (HL, Binance, Bybit predicted rates, normalised to per hour).
  Rank     every 4h, liquid perps (>= $3M/day, top 80) with HL + at least one CEX rate:
           spread = HL rate - mean(CEX rates).
  Book     short the 5 richest spreads, long the 5 cheapest; equal notional, 1.5x gross;
           a held leg stays while it is inside the top/bottom 10. Disaster stop 25%/leg.
P&L includes the HL funding actually paid/received each hour.
"""
import numpy as np

CONFIG = {"start_equity": 10_000, "cycle": "4h", "cycle_offset_s": 600, "shadow": False, "score_by": "equity",
          "top_n": 80, "min_day_vlm": 3_000_000, "k": 5, "buffer_k": 10, "gross": 1.5, "band": 0.5,
          "disaster_stop": 0.25}
VENUES = {"HlPerp": "hl", "BinPerp": "bin", "BybitPerp": "bybit"}


def spreads(raw, universe):
    """Pure: {coin: HL hourly rate - mean CEX hourly rate} from a predictedFundings payload."""
    out = {}
    for coin, venues in raw:
        if coin not in universe:
            continue
        r = {}
        for name, v in venues or []:
            if name in VENUES and v and v.get("fundingRate") is not None:
                r[VENUES[name]] = float(v["fundingRate"]) / float(v.get("fundingIntervalHours") or 1)
        cex = [r[k] for k in ("bin", "bybit") if k in r]
        if "hl" in r and cex:
            out[coin] = r["hl"] - float(np.mean(cex))
    return out


def select(sp, held_long, held_short, cfg):
    order = sorted(sp, key=sp.get)                     # cheapest HL first
    lo_buf, hi_buf = set(order[:cfg["buffer_k"]]), set(order[-cfg["buffer_k"]:])
    longs = [c for c in held_long if c in lo_buf]
    shorts = [c for c in held_short if c in hi_buf]
    longs += [c for c in order if c not in longs and c not in shorts][:cfg["k"] - len(longs)]
    shorts += [c for c in reversed(order) if c not in shorts and c not in longs][:cfg["k"] - len(shorts)]
    return longs, shorts


def on_cycle(ctx):
    cfg = ctx.cfg
    universe = set(ctx.hl.liquid_perps(cfg["min_day_vlm"], cfg["top_n"]))
    raw = ctx.hl.info({"type": "predictedFundings"}, weight=20)      # raises -> retried next tick
    sp = spreads(raw, universe)
    if len(sp) < 4 * cfg["k"]:
        ctx.log.warning("only %d coins with a cross-venue spread", len(sp))
        return
    held_l = [p.coin for p in ctx.book.open_positions() if p.side > 0]
    held_s = [p.coin for p in ctx.book.open_positions() if p.side < 0]
    longs, shorts = select(sp, held_l, held_s, cfg)
    leg = ctx.book.equity() * cfg["gross"] / (2 * cfg["k"])
    targets = {c: leg for c in longs}
    targets.update({c: -leg for c in shorts})
    ctx.log.info("xvenue book: long %s / short %s (spread APY %s)", longs, shorts,
                 {c: round(sp[c] * 24 * 365 * 100, 1) for c in longs + shorts})
    ctx.portfolio.rebalance(ctx, targets, band=cfg["band"], stop_pct=cfg["disaster_stop"], tag="xvenue_funding",
                            meta={c: {"spread_apy": round(sp[c] * 24 * 365, 4)} for c in targets})
