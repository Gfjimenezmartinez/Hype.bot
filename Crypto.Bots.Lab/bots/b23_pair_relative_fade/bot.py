"""b23 -- Fade a 24h relative move inside a correlated pair, 5-day hold (portfolio, hourly).

The one pairs signal from the parent with a non-negative live record: script
64's "relative_move" (shadow-logged since 2026-10-20: 49 closed, +0.09% of
gross per trade net of fees, 47% win). Its sibling signals lost live
(Kalman spread -1.21%/trade n=45, peer pairs -0.5% n=16), so they are not
ported. Rules unchanged from 64_pairs_stat_arb.evaluate_relative_move:

  Pairs   ETH/BTC, SOL/ETH, SOL/BTC, BNB/BTC, AVAX/SOL, LINK/ETH (curated).
  Gate    30-day correlation of hourly log returns >= 0.75.
  Event   A's 24h log return minus B's >= 2.5% in size -> short the winner,
          long the loser, equal notional.
  Exit    120h, or the gap widens another 2.5% (stop); 12h cooldown per pair.
  Size    20% of equity per leg (0.5% equity at the 2.5% spread stop), coins
          shared by several packages are netted; 25% disaster stop per leg.
Judge it on daily equity.
"""
import numpy as np
import pandas as pd

CONFIG = {"start_equity": 10_000, "cycle": "1h", "cycle_offset_s": 300, "shadow": False, "score_by": "equity",
          "pairs": [["ETH", "BTC"], ["SOL", "ETH"], ["SOL", "BTC"], ["BNB", "BTC"], ["AVAX", "SOL"], ["LINK", "ETH"]],
          "form_bars": 720, "min_corr": 0.75, "min_gap": 0.025, "hold_h": 120, "cooldown_h": 12,
          "leg_pct": 0.20, "band": 0.35, "disaster_stop": 0.25}


def signal(ca, cb, cfg):
    """Pure: (gap, corr) if the pair qualifies now, else None. ca/cb: aligned closes, oldest first."""
    la, lb = np.log(np.asarray(ca, float)), np.log(np.asarray(cb, float))
    if len(la) < cfg["form_bars"] + 25:
        return None
    corr = float(np.corrcoef(np.diff(la[-cfg["form_bars"]:]), np.diff(lb[-cfg["form_bars"]:]))[0, 1])
    gap = float((la[-1] - la[-25]) - (lb[-1] - lb[-25]))
    if corr < cfg["min_corr"] or abs(gap) < cfg["min_gap"]:
        return None
    return gap, corr


def spread_move(pkg, pa, pb):
    """Pure: how far the gap has moved since entry, signed so + = against the fade."""
    move = np.log(pa / pkg["pa"]) - np.log(pb / pkg["pb"])
    return float(np.sign(pkg["gap"]) * move)


def net_targets(pkgs, equity, cfg):
    out = {}
    leg = cfg["leg_pct"] * equity
    for p in pkgs.values():
        s = -1 if p["gap"] > 0 else 1               # short A when it outran B
        out[p["a"]] = out.get(p["a"], 0.0) + s * leg
        out[p["b"]] = out.get(p["b"], 0.0) - s * leg
    return {c: v for c, v in out.items() if abs(v) > 1e-9}


def on_cycle(ctx):
    cfg = ctx.cfg
    pkgs = ctx.state.setdefault("packages", {})      # "A/B" -> package
    cool = ctx.state.setdefault("cooldown", {})
    prices = ctx.hl.mids()
    now = pd.Timestamp(ctx.now)
    for key, p in list(pkgs.items()):
        pa, pb = prices.get(p["a"]), prices.get(p["b"])
        age_h = (now - pd.Timestamp(p["opened"])).total_seconds() / 3600
        why = "time" if age_h >= cfg["hold_h"] else (
            "spread stop" if pa and pb and spread_move(p, pa, pb) >= cfg["min_gap"] else None)
        if why:
            ctx.log.info("close package %s (%s) after %.0fh", key, why, age_h)
            del pkgs[key]
            cool[key] = str(now)
    for a, b in cfg["pairs"]:
        key = f"{a}/{b}"
        if key in pkgs or (key in cool and (now - pd.Timestamp(cool[key])).total_seconds() < 3600 * cfg["cooldown_h"]):
            continue
        da = ctx.hl.candles(a, "1h", cfg["form_bars"] + 30)   # raises -> cycle retried next tick
        db = ctx.hl.candles(b, "1h", cfg["form_bars"] + 30)
        both = pd.concat([da["c"], db["c"]], axis=1, keys=["a", "b"]).dropna()
        sig = signal(both["a"].values, both["b"].values, cfg)
        if sig is None or not (prices.get(a) and prices.get(b)):
            continue
        gap, corr = sig
        pkgs[key] = {"a": a, "b": b, "gap": gap, "corr": round(corr, 3), "opened": str(now),
                     "pa": prices[a], "pb": prices[b]}
        ctx.log.info("open package %s: 24h gap %+.2f%% (corr %.2f) -> %s %s / %s %s", key, 100 * gap, corr,
                     "short" if gap > 0 else "long", a, "long" if gap > 0 else "short", b)
    tg = net_targets(pkgs, ctx.book.equity(), cfg)
    ctx.portfolio.rebalance(ctx, tg, band=cfg["band"], stop_pct=cfg["disaster_stop"], tag="pair_rel_fade",
                            meta={c: {"packages": [k for k, p in pkgs.items() if c in (p["a"], p["b"])]} for c in tg})
