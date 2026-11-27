"""b16 -- Cross-sectional 1-day reversal basket, market-neutral, daily.

From the parent's 2026-11-26 forecast study (58 coins, ~650 daily bars,
walk-forward): yesterday's vol-normalised return predicted the next day with
the OPPOSITE sign on 45 of 55 coins; the cross-sectional rank IC was
positive, strongest in the second half (t=2.2). Each coin's edge is tiny
(IC ~0.03-0.05) -- far too small for a one-coin trade -- but a basket of
many coins adds roughly as IC x sqrt(N), and long/short cancels the market.

  Rank     daily 00:25 UTC, the 60 most liquid perps (>= 60 days of history):
           score = last CLOSED day's log return / its trailing 30d std.
  Book     long the 6 lowest scores (yesterday's biggest relative losers),
           short the 6 highest, equal notional, 1.5x gross. No turnover
           buffer: a 1-day signal is stale after a day, so the book follows it.
  Risk     disaster stop 25% per leg.
Different from b5 (hourly event: a fresh 2.5-sigma 24h residual, 24h hold) and
b4 (7-day momentum, the opposite bet): this is a continuously-held daily
reversal portfolio. Judge it on daily equity, not per-trade R.
"""
import numpy as np

CONFIG = {"start_equity": 10_000, "cycle": "1d", "cycle_offset_s": 1500, "shadow": False, "score_by": "equity",
          "top_n": 60, "min_day_vlm": 3_000_000, "min_history_d": 60, "vol_d": 30, "k": 6, "gross": 1.5,
          "band": 0.5, "disaster_stop": 0.25}


def score(close, vol_d=30):
    """Pure: last closed day's log return / std of the prior vol_d daily log returns."""
    r = np.diff(np.log(np.asarray(close, float)))
    if len(r) < vol_d + 1:
        return None
    sd = float(np.std(r[-vol_d - 1:-1], ddof=1))
    return float(r[-1] / sd) if sd > 0 else None


def targets(scores, equity, cfg):
    """Pure: {coin: signed notional}: long the k lowest, short the k highest."""
    order = sorted(scores, key=scores.get)
    k = cfg["k"]
    leg = equity * cfg["gross"] / (2 * k)
    out = {c: leg for c in order[:k]}
    out.update({c: -leg for c in order[-k:]})
    return out


def on_cycle(ctx):
    cfg = ctx.cfg
    scores = {}
    for coin in ctx.hl.liquid_perps(cfg["min_day_vlm"], cfg["top_n"]):
        df = ctx.hl.candles(coin, "1d", cfg["min_history_d"] + 2)     # raises -> cycle retried next tick
        if len(df) < cfg["min_history_d"]:
            continue
        s = score(df["c"].values, cfg["vol_d"])
        if s is not None and np.isfinite(s):
            scores[coin] = s
    if len(scores) < 4 * cfg["k"]:
        ctx.log.warning("only %d coins scored; skipping rebalance", len(scores))
        return
    tg = targets(scores, ctx.book.equity(), cfg)
    ctx.log.info("reversal book: long %s / short %s", [c for c in tg if tg[c] > 0], [c for c in tg if tg[c] < 0])
    ctx.portfolio.rebalance(ctx, tg, band=cfg["band"], stop_pct=cfg["disaster_stop"], tag="xsec_rev1",
                            meta={c: {"rev_z": round(scores[c], 3)} for c in tg})
