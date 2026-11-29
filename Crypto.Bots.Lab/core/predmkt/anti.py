"""Anti-bots for prediction-market bots (b115-b119): take the OTHER side of everything a parent
bot buys (the user's request, 2026-11-29).

Rule: on each snapshot of a market, the anti-bot compares the parent's shares on each side with
its own shares on the opposite side. If the parent holds more (it took or got a maker fill since
the anti-bot started), the anti-bot buys the difference of the OPPOSITE outcome at that
outcome's current ask (filled on the next snapshot like every take: real spread, real taker
fee). Positions the parent opened before the anti-bot's start are ignored. Both hold to
settlement, as every predbot does, so "same exits" is automatic.

Why a loser's mirror is not automatically a winner here: YES ask + NO ask > $1 (the spread),
and both sides pay it, plus Polymarket's taker fee on the anti side even when the parent was a
fee-free maker. A parent that loses only the spread makes an anti-bot that loses it too.
"""
import json
import os
import time

from core.predmkt.book import pkey

OPP = {"yes": "no", "no": "yes"}


def epoch(book):
    """The anti-bot's start time, kept in its data folder (survives restarts)."""
    path = os.path.join(book.dir, "anti_epoch.json")
    if not os.path.exists(path):
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"t": time.time()}, f)
    with open(path, encoding="utf-8") as f:
        return float(json.load(f)["t"])


def anti(m, snap, fv, book, cfg, parent):
    if parent is None:
        return
    t0 = cfg.setdefault("_epoch", epoch(book))
    mid = m["id"]
    for side in ("yes", "no"):
        p = parent.positions.get(pkey(mid, side))
        if not p or p["t"] < t0:
            continue
        opp = OPP[side]
        want = p["shares"] - book.shares(mid, opp)
        if want < m.get("min_size", 1):
            continue
        if any(o["mid"] == mid and o["side"] == opp for o in book.pending):
            continue
        a = snap[opp]["ask"]
        if a is None or snap[opp]["ask_sz"] <= 0:
            continue
        book.take(m, opp, a, info={"anti_of": cfg["anti_of"], "parent_side": side,
                                   "parent_avg_px": round(p["cost"] / p["shares"], 5),
                                   "fair": round(1 - fv["fair"], 4) if fv and side == "yes" else
                                   (round(fv["fair"], 4) if fv else None),
                                   "edge": None, "tau": round(fv["tau"], 1) if fv else None},
                  shares=want)
