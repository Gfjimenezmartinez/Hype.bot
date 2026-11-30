"""Four more prediction-market strategies (b144-b151), each run as one bot per venue.

  gp_value       fair_value's rules (b64/b65) on the Gaussian-process probability (script 37).
  copula_value   GROUP strategy: for an ETH/SOL/XRP/HYPE contract with a BTC contract on the same
                 venue expiring at the same time, shift our fair value by what the BTC market's
                 price says about BTC beyond our model (Gaussian copula, rho from 1m returns), then
                 fair_value's rules. Script 18. BTC contracts themselves are not traded.
  fused_late     late's rules (b66/b67) with the spot from a Kalman fusion of Binance, Coinbase and
                 Hyperliquid (scripts 20/42) -- the late window is where a better spot matters.
  thompson       meta-bot (script 31, Bayesian; Thompson sampling): every 15 minutes, draw each
                 same-venue strategy bot's mean R from its posterior (normal prior N(0, 0.5^2),
                 unit noise, its settled trades) and copy the NEW fills of the bot with the best
                 draw until the next draw. Exploits the bots that work while still trying others.
"""
import csv
import math
import os
import time

import numpy as np

from core.predmkt import feeds, models4, pricing
from core.predmkt.book import pkey
from core.predmkt.strategies import fair_value, late


def gp_value(m, snap, fv, book, cfg):
    if fv is None or fv.get("touched"):
        return
    p = models4.gp_prob(m, fv)
    if p is not None:
        fair_value(m, snap, dict(fv, fair=p), book, cfg)


def copula_value(view, book, cfg, now):
    btc = {}
    for m, s, t, fv in list(view.values()):
        if m["coin"] == "BTC" and fv and now - t <= cfg["max_age_s"] and m["kind"] in ("above", "updown"):
            y = s["yes"]
            if y["bid"] is not None and y["ask"] is not None and y["ask"] - y["bid"] <= cfg["max_btc_spread"]:
                btc[(round(m["end"]), m["kind"])] = ((y["bid"] + y["ask"]) / 2, fv["fair"])
    if not btc:
        return
    for m, s, t, fv in list(view.values()):
        if m["coin"] == "BTC" or fv is None or now - t > cfg["max_age_s"] or m["kind"] not in ("above", "updown"):
            continue
        ref = btc.get((round(m["end"]), m["kind"]))
        if not ref:
            continue
        rho = float(feeds.corr(["BTC", m["coin"]])[0, 1])
        if not rho > 0:
            continue
        p, d = models4.copula_shift(fv["fair"], ref[1], ref[0], rho)
        fair_value(m, s, dict(fv, fair=p, btc_shift=round(d, 3), rho=round(rho, 3)), book, cfg)


def fused_late(m, snap, fv, book, cfg):
    if fv is None or fv.get("touched"):
        return
    S = models4.fused_spot(m["coin"])
    if not S:
        return
    K, s2, tau, tw = fv["K"], fv["s2"], fv["tau"], m.get("twap_s", 0.0)
    p = pricing.prob_touch(S, K, s2, tau) if m["kind"] == "touch" else pricing.prob_above(S, K, s2, tau, tw)
    if p is not None:
        late(m, snap, dict(fv, fair=p, S=S), book, cfg)


# ---------------------------------------------------------------------- Thompson sampling
def _posterior(path, prior_sd=0.5, noise_sd=1.0):
    """Normal-normal posterior (mean, sd) of a bot's mean R from its trades.csv."""
    rs = []
    if os.path.exists(path):
        with open(path, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                try:
                    rs.append(max(-3.0, min(3.0, float(r["R"]))))
                except (TypeError, ValueError):
                    pass
    prec = 1 / prior_sd ** 2 + len(rs) / noise_sd ** 2
    mean = (sum(rs) / noise_sd ** 2) / prec
    return mean, math.sqrt(1 / prec), len(rs)


def thompson(m, snap, fv, book, cfg, candidates):
    """candidates: {bot name: BinaryBook} of this venue's strategy bots."""
    st = cfg.setdefault("_ts", {"chosen": None, "since": 0.0, "drawn_at": 0.0})
    now = time.time()
    if now - st["drawn_at"] >= cfg["redraw_s"] and candidates:
        rng = np.random.default_rng(int(now))
        draws = {}
        for name, bk in candidates.items():
            mean, sd, n = _posterior(os.path.join(bk.dir, "trades.csv"))
            draws[name] = rng.normal(mean, sd)
        best = max(draws, key=draws.get)
        if best != st["chosen"]:
            st.update(chosen=best, since=now)
        st["drawn_at"] = now
    parent = candidates.get(st["chosen"])
    if parent is None:
        return
    mid = m["id"]
    for side in ("yes", "no"):
        p = parent.positions.get(pkey(mid, side))
        if not p or p["t"] < st["since"]:
            continue
        q = snap[side]
        if q["ask"] is None or q["ask_sz"] <= 0:
            continue
        target = min(p["shares"], cfg["usd"] / max(q["ask"], 0.01))      # same side, at most $usd a market
        want = target - book.shares(mid, side)
        if want < m.get("min_size", 1) or any(o["mid"] == mid and o["side"] == side for o in book.pending):
            continue
        book.take(m, side, q["ask"], info={"copied": st["chosen"], "fair": round(fv["fair"], 4) if fv else None,
                                           "edge": None, "tau": round(fv["tau"], 1) if fv else None}, shares=want)


MATH4_STRATEGIES = {"gp_value": gp_value, "copula_value": copula_value, "fused_late": fused_late}
GROUP4 = {"copula_value"}
