"""b139 -- Residual (idiosyncratic) momentum, market-neutral, weekly (Blitz, Huij & Martens 2011;
the BTC beta of Crypto.Quant.AI.Bot.Auto/59_beta_hedge.py compute_beta).

Plain momentum (b4) mostly buys high-beta coins in rallies and sells them in crashes. Residual
momentum ranks coins on the part of their return BTC does NOT explain.

  Beta     each coin's daily returns regressed on BTC's over the last 60 days.
  Score    sum of the daily residuals (r - beta r_BTC) over days -30..-2 (the last day is
           skipped: short-term reversal), divided by the residual std x sqrt(29).
  Book     every Monday ~00:55 UTC (and on the first run), among the 40 most liquid perps
           (>= $3M/day, >= 70 daily bars): long the 5 highest scores, short the 5 lowest,
           inverse-vol weights, 1.5x gross, plus a BTC leg that makes the book's beta zero.
  Hold     one week; 30% band; 30% disaster stop.
Judge it on daily equity; compare with b4 (plain cross-sectional momentum).
"""
import numpy as np

CONFIG = {"start_equity": 10_000, "cycle": "1d", "cycle_offset_s": 3300, "shadow": False, "score_by": "equity",
          "rebalance_weekday": 0, "top_n": 40, "min_day_vlm": 3_000_000, "min_history_d": 70, "beta_n": 60,
          "mom_from": 30, "mom_skip": 1, "vol_n": 30, "k": 5, "gross": 1.5, "band": 0.30, "disaster_stop": 0.30}


def residual_score(r_coin, r_btc, cfg):
    """Pure: (score, beta) from aligned daily log-return arrays (oldest first)."""
    rc, rb = np.asarray(r_coin, float), np.asarray(r_btc, float)
    n = cfg["beta_n"]
    x, y = rb[-n:], rc[-n:]
    vb = x.var()
    if not vb > 0:
        return None, None
    beta = float(((x - x.mean()) * (y - y.mean())).mean() / vb)
    res = y - beta * x
    window = res[-cfg["mom_from"]:len(res) - cfg["mom_skip"]]
    sd = res.std()
    if not sd > 0 or len(window) < 10:
        return None, beta
    return float(window.sum() / (sd * np.sqrt(len(window)))), beta


def book_weights(score, vols, betas, cfg):
    """Pure: {coin: signed weight} incl. a BTC hedge leg so that sum(w * beta) = 0."""
    if len(score) < 4 * cfg["k"]:
        return {}
    order = sorted(score, key=score.get)
    raw = {c: 1 / vols[c] for c in order[-cfg["k"]:]}
    raw.update({c: -1 / vols[c] for c in order[:cfg["k"]]})
    s = cfg["gross"] / sum(abs(v) for v in raw.values())
    w = {c: v * s for c, v in raw.items()}
    hedge = -sum(w[c] * betas[c] for c in w)
    if abs(hedge) > 1e-6:
        w["BTC"] = w.get("BTC", 0.0) + hedge
    return w


def on_cycle(ctx):
    cfg = ctx.cfg
    if ctx.now.weekday() != cfg["rebalance_weekday"] and ctx.book.positions:
        return
    btc = ctx.hl.candles("BTC", "1d", cfg["min_history_d"] + 2)
    if len(btc) < cfg["min_history_d"]:
        return
    rb = np.log(btc["c"]).diff()
    score, vols, betas = {}, {}, {}
    for coin in ctx.hl.liquid_perps(cfg["min_day_vlm"], cfg["top_n"]):
        if coin == "BTC":
            continue
        d = ctx.hl.candles(coin, "1d", cfg["min_history_d"] + 2)
        if len(d) < cfg["min_history_d"]:
            continue
        rc = np.log(d["c"]).diff()
        both = np.column_stack([rc.reindex(rb.index).values, rb.values])
        both = both[~np.isnan(both).any(axis=1)]
        if len(both) < cfg["beta_n"]:
            continue
        sc, beta = residual_score(both[:, 0], both[:, 1], cfg)
        v = float(np.std(both[-cfg["vol_n"]:, 0]) * np.sqrt(365))
        if sc is not None and v > 0:
            score[coin], vols[coin], betas[coin] = sc, v, beta
    w = book_weights(score, vols, betas, cfg)
    if not w:
        ctx.log.warning("only %d coins scored; no rebalance", len(score))
        return
    eq = ctx.book.equity()
    ctx.log.info("residual-momentum book: %s", {c: round(x, 3) for c, x in w.items()})
    ctx.portfolio.rebalance(ctx, {c: x * eq for c, x in w.items()}, band=cfg["band"], stop_pct=cfg["disaster_stop"],
                            tag="residual_momentum",
                            meta={c: {"score": round(score.get(c, 0.0), 3), "beta": round(betas.get(c, 1.0), 3)}
                                  for c in w})
