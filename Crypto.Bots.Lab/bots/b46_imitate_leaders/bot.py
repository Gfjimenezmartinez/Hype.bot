"""b46 -- trade like the copy leaders: a model of WHEN they open positions (2026-11-28).

The user asked for an ML that "learns to trade like" the ten copy leaders (b34-b43).
research/copytrade/imitate_study.py rebuilt a year of the leaders' perp decisions from
their public fills (opens, and hours where a position grew >= 1.5x: 4,491 entries on the
50 coins below) and trained a gradient-boosted classifier on market features at those
hours vs 15x as many hours with no leader entry within +-6h.

Study result (70/30 time split, before launch): it does recognise leader entries
(AUC 0.66; long vs short AUC 0.71; it keys mostly on 7-day volatility and RSI), but its
own 20 test trades were NOT better than random (24h: +51bp vs random +28bp, t=0.95), and
the leaders' own entries taken an hour late LOST (-65bp at 24h). This bot runs anyway
(the lab's rule: new ideas run live; the live record is the test).

  Model   frozen in model.pkl (research/copytrade/train_b46.py, fit on the whole year);
          retraining = a new bot. Features: core/imitation.py, the same code as training.
  Signal  each hour, for each of the 50 coins, from CLOSED 1h bars: P(leader opens long)
          or P(short) >= the 99.5th percentile of the model's training scores.
  Trade   enter at market; hold 24h (time stop); stop 3 x 24h-vol (min 5%, max 25%);
          1% risk; at most one entry per coin per 24h. Flat-sized (controller off), plus a
          shadow book; every entry is a signal row for the per-bot shadow ML.
"""
import os
import pickle
from datetime import datetime

import numpy as np
import pandas as pd

from core import imitation

CONFIG = {"start_equity": 10_000, "cycle": "1h", "cycle_offset_s": 150, "control": False,
          "risk_pct": 0.01, "hold_h": 24, "stop_vol_mult": 3.0, "stop_min": 0.05, "stop_max": 0.25,
          "cooldown_h": 24, "max_open": 10}

_ART = None


def model():
    global _ART
    if _ART is None:
        with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "model.pkl"), "rb") as f:
            _ART = pickle.load(f)
    return _ART


def decide(art, rows):
    """Pure: [(coin, side, p)] for coins whose P(long)/P(short) clears its threshold."""
    if not rows:
        return []
    coins = list(rows)
    X = pd.DataFrame([[rows[c][k] for k in art["feats"]] for c in coins], columns=art["feats"])
    pr = art["model"].predict_proba(X)
    ci = {c: i for i, c in enumerate(art["classes"])}
    out = []
    for i, c in enumerate(coins):
        pl, ps = pr[i, ci[1]], pr[i, ci[2]]
        if pl >= art["thr_long"] and pl / art["thr_long"] >= ps / art["thr_short"]:
            out.append((c, 1, float(pl)))
        elif ps >= art["thr_short"]:
            out.append((c, -1, float(ps)))
    return sorted(out, key=lambda x: -x[2])


def stop_dist(vol1h, cfg):
    return float(np.clip(cfg["stop_vol_mult"] * vol1h * np.sqrt(24), cfg["stop_min"], cfg["stop_max"]))


def on_cycle(ctx):
    cfg, art = ctx.cfg, model()
    btc = ctx.candles("BTC", "1h", imitation.MIN_BARS + 10)
    rows = {}
    for coin in art["universe"]:
        df = btc if coin == "BTC" else ctx.candles(coin, "1h", imitation.MIN_BARS + 10)
        r = imitation.live_row(df, btc)
        if r is not None:
            rows[coin] = r
    picks = decide(art, rows)
    ctx.log.info("scored %d/%d coins; %d over threshold: %s", len(rows), len(art["universe"]), len(picks),
                 [(c, s, round(p, 3)) for c, s, p in picks])
    last = ctx.state.setdefault("last_entry", {})
    mids = ctx.hl.mids()
    for coin, side, p in picks:
        if len(ctx.book.positions) >= cfg["max_open"]:
            break
        t = last.get(coin)
        if t and (ctx.now - datetime.fromisoformat(t)).total_seconds() < cfg["cooldown_h"] * 3600:
            continue
        if ctx.book.holds(coin):
            continue
        px = mids.get(coin)
        if not px:
            continue
        d = stop_dist(rows[coin]["vol24"], cfg)
        stop = px * (1 - side * d)
        main_p, shadow_p = ctx.emit(coin, side, px, stop, cfg["risk_pct"], time_stop_h=cfg["hold_h"], tag="imitate",
                                    meta={"p_model": round(p, 4), "stop_dist": round(d, 4)})
        if main_p or shadow_p:
            last[coin] = ctx.now.isoformat(timespec="seconds")
            ctx.log.info("OPEN %s %s p=%.3f stop %.1f%%", "LONG" if side > 0 else "SHORT", coin, p, 100 * d)
