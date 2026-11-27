"""b11 -- Low-volatility anomaly / betting against beta (Frazzini & Pedersen 2014;
Ang, Hodrick, Xing & Zhang 2006), market-neutral, weekly.

The idea: high-volatility "lottery" coins are overbought by leverage-
constrained and gambling demand, so over time they underperform low-vol
coins on a risk-adjusted basis.

  Rank     every Monday 00:30 UTC, the 60 most liquid perps (>= $3M/day,
           >= 90 days listed) by 30-day realised volatility.
  Book     long the 5 LOWEST-vol coins, short the 5 HIGHEST-vol coins.
           Legs are inverse-vol weighted and each side is scaled to the same
           ex-ante volatility, so the book is risk-neutral rather than just
           dollar-neutral (low-vol longs get more notional). Gross <= 1.5x.
  Hold     one week; rebalance only names that left the basket or moved
           > 30% in size. Disaster stop 30% per leg (shorting lottery coins
           means occasional violent squeezes -- this is the known risk).

The parent's factor_study tested this on Hyperliquid history (results not
recorded in git); this is the live, out-of-sample run.
"""
import numpy as np

CONFIG = {"start_equity": 10_000, "cycle": "1d", "cycle_offset_s": 1800, "shadow": False, "score_by": "equity",
          "rebalance_weekday": 0, "top_n": 60, "min_day_vlm": 3_000_000, "min_history_d": 90, "vol_n": 30,
          "k": 5, "gross": 1.5, "band": 0.30, "disaster_stop": 0.30}


def baskets(vols, cfg):
    """Pure: {coin: signed weight} from {coin: annualised vol}. Inverse-vol
    weights give every leg the same ex-ante risk (w * vol = const), so both
    sides carry equal risk; then the whole book is scaled to `gross`."""
    if len(vols) < 4 * cfg["k"]:
        return {}
    order = sorted(vols, key=vols.get)
    raw = {c: 1 / vols[c] for c in order[:cfg["k"]]}
    raw.update({c: -1 / vols[c] for c in order[-cfg["k"]:]})
    scale = cfg["gross"] / sum(abs(v) for v in raw.values())
    return {c: v * scale for c, v in raw.items()}


def on_cycle(ctx):
    cfg = ctx.cfg
    if ctx.now.weekday() != cfg["rebalance_weekday"] and ctx.book.positions:
        return                      # weekly book; the first run after a restart builds it immediately
    vols = {}
    for coin in ctx.hl.liquid_perps(cfg["min_day_vlm"], cfg["top_n"]):
        d = ctx.hl.candles(coin, "1d", cfg["min_history_d"] + 2)
        if len(d) >= cfg["min_history_d"]:
            v = float(np.log(d["c"]).diff().iloc[-cfg["vol_n"]:].std() * np.sqrt(365))
            if v > 0:
                vols[coin] = v
    w = baskets(vols, cfg)
    if not w:
        ctx.log.warning("only %d coins ranked; no rebalance", len(vols))
        return
    eq = ctx.book.equity()
    ctx.log.info("low-vol book: %s", {k: round(v, 3) for k, v in w.items()})
    ctx.portfolio.rebalance(ctx, {k: v * eq for k, v in w.items()}, band=cfg["band"],
                            stop_pct=cfg["disaster_stop"], tag="low_vol",
                            meta={k: {"vol_30d": round(vols[k], 3), "weight": round(v, 4)} for k, v in w.items()})
