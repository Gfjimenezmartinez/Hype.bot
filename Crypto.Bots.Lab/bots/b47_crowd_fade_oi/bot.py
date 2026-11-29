"""b47 -- CROWD FADE (open interest), market-neutral and BTC-hedged. Forward test, pre-registered
2026-11-28 from research/alpha/oi_flow.py.

Thesis. Open interest built WITH a coin's 24h move is a crowd chasing it; over the next 24h,
coins like that underperformed, BTC-hedged. In the research sample (Hyperliquid, Oct 28 -
Nov 28, ~19.5 usable days, 14 features x horizons tested): crowd_24h vs next-24h hedged
return IC -0.088, t -3.0, survives Benjamini-Hochberg at 10%, negative in both halves;
top-minus-bottom quintile -150bp/day net of costs. Only 10 non-overlapping days -- a lead,
not a finding, so this bot exists to collect the out-of-sample evidence.

Rules
  Every hour   record each liquid perp's open interest and mark (>= $2M/day, top 60).
  Daily 00:xx  crowd = [ln OI_now - ln OI_24h ago] x sign(ln P_now - ln P_24h ago), on coins
  UTC          with both snapshots (BTC excluded: it is the hedge). Need >= 15 coins.
               SHORT the top quintile (most crowded with the move), LONG the bottom quintile;
               equal notional, 1.5x gross across the legs (as b4).
               BTC hedge: hold -sum(notional_i x beta_i) of BTC, beta_i = 168h OLS beta of the
               coin's hourly returns to BTC's, so the book's net BTC beta is ~0.
               core/portfolio.rebalance trades it (30% band, 25% disaster stop, taker fees).
Kill rule (written before any live data): after 60 daily rebalances, retire the bot unless
  (a) its daily return, regressed on BTC's, has intercept > 0 with t > 1.65, AND
  (b) the live crowd_24h IC is negative on average.
"""
import numpy as np

CONFIG = {"start_equity": 10_000, "cycle": "1h", "cycle_offset_s": 150, "score_by": "equity", "shadow": False,
          "control": False, "min_day_vlm": 2_000_000, "top_n": 60, "lookback_h": 24, "beta_h": 168,
          "min_coins": 15, "quantile": 0.2, "gross": 1.5, "band": 0.3, "disaster_stop": 0.25, "rebalance_hour": 0}


def crowd_scores(now_snap, old_snap):
    """{coin: crowd} from {coin: [oi, mark]} snapshots 24h apart. BTC is excluded (the hedge)."""
    out = {}
    for c, (oi, px) in now_snap.items():
        if c == "BTC" or c not in old_snap:
            continue
        oi0, px0 = old_snap[c]
        if min(oi, oi0, px, px0) <= 0:
            continue
        out[c] = float(np.log(oi / oi0) * np.sign(np.log(px / px0)))
    return out


def legs(scores, q):
    """(longs, shorts): bottom and top quantile by crowd score."""
    order = sorted(scores, key=lambda c: scores[c])
    k = max(1, int(round(q * len(order))))
    return order[:k], order[-k:]


def beta(coin_close, btc_close):
    r, b = np.diff(np.log(coin_close)), np.diff(np.log(btc_close))
    n = min(len(r), len(b))
    if n < 48:
        return 1.0
    r, b = r[-n:], b[-n:]
    v = np.var(b, ddof=1)
    return float(np.clip(np.cov(r, b, ddof=1)[0, 1] / v, -1, 4)) if v > 0 else 1.0


def targets(longs, shorts, betas, equity, gross):
    """Dollar targets: equal-notional legs plus the BTC hedge that zeroes net beta."""
    leg = equity * gross / (len(longs) + len(shorts))
    t = {c: leg for c in longs}
    t.update({c: -leg for c in shorts})
    net_beta = sum(v * betas.get(c, 1.0) for c, v in t.items())
    t["BTC"] = -net_beta
    return t


def on_cycle(ctx):
    cfg, st = ctx.cfg, ctx.state
    perps = ctx.hl.perp_ctx()
    hour = ctx.now.replace(minute=0, second=0, microsecond=0)
    snaps = st.setdefault("snaps", {})
    snaps[hour.isoformat()] = {c: [perps[c]["oi"], perps[c]["mark"]] for c in ctx.hl.liquid_perps(cfg["min_day_vlm"], cfg["top_n"])
                               if perps[c].get("oi") and perps[c].get("mark")}
    for k in sorted(snaps)[:-(cfg["lookback_h"] + 3)]:          # keep ~27h
        del snaps[k]
    if hour.hour != cfg["rebalance_hour"] or st.get("last_rebalance") == hour.isoformat():
        return
    import datetime as dt
    want = hour - dt.timedelta(hours=cfg["lookback_h"])
    old = snaps.get(want.isoformat())
    if not old:                       # fix 2026-11-29: one missed hourly cycle (a stalled pass or a
        for k in (1, -1, 2, -2):      # restart) used to skip the whole day; take the nearest within 2h
            old = snaps.get((want + dt.timedelta(hours=k)).isoformat())
            if old:
                ctx.log.info("24h-ago snapshot missing; using the one %+dh from it", k)
                break
    if not old:
        ctx.log.info("no snapshot from 24h ago yet; waiting")
        return
    scores = crowd_scores(snaps[hour.isoformat()], old)
    if len(scores) < cfg["min_coins"]:
        ctx.log.warning("only %d coins scored; skipping", len(scores))
        return
    longs, shorts = legs(scores, cfg["quantile"])
    btc = ctx.candles("BTC", "1h", cfg["beta_h"] + 1)["c"].values
    betas = {}
    for c in longs + shorts:
        cc = ctx.candles(c, "1h", cfg["beta_h"] + 1)["c"].values
        betas[c] = beta(cc, btc) if len(cc) > 48 and len(btc) > 48 else 1.0
    eq = ctx.book.equity(ctx.hl.mids())
    tg = targets(longs, shorts, betas, eq, cfg["gross"])
    meta = {c: {"crowd": round(scores.get(c, 0.0), 4), "beta": round(betas.get(c, 1.0), 3)} for c in tg}
    ctx.portfolio.rebalance(ctx, tg, band=cfg["band"], stop_pct=cfg["disaster_stop"], tag="crowd_fade", meta=meta)
    st["last_rebalance"] = hour.isoformat()
    st.setdefault("ic_log", []).append({"t": hour.isoformat(), "scores": {c: round(v, 5) for c, v in scores.items()}})
    st["ic_log"] = st["ic_log"][-90:]                           # the scores, to grade the live IC later
    ctx.log.info("REBALANCE %d coins: long %s | short %s | BTC hedge %.0f", len(scores), longs, shorts, tg["BTC"])
