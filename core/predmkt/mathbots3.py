"""Seven more prediction-market strategies from Crypto.Quant.AI.Bot.Auto concepts (b124-b136).
Six run as one bot per venue with identical parameters; the seventh trades across venues.

  fair_value_dist  fair_value's rules (b64/b65) with the probability from another model:
                   "fhs" filtered historical simulation, "evt" FHS + Generalized-Pareto tails,
                   "regime" 2-state HMM variance mixture, "seasonal" time-of-day vol profile.
  obi_direction    order-book imbalance >= 0.4 early in a 5-60 min window -> bet that side,
                   paying at most fair + 2c (the momentum test with a microstructure signal).
  calibrated_value fair_value's rules on a probability calibrated from our own settled markets
                   (logit fair + logit market mid); idle until it beats the market out of sample.
  cross_arb        the no-arbitrage ladder ACROSS venues: Hyperliquid contracts that settle on
                   Chainlink's BTC/USD 60s TWAP and Polymarket Up/Down windows ending at the same
                   time settle on the same price; YES(lower strike) + NO(higher strike) >= $1.
"""
import math

from core.predmkt import empirical, models3, pricing
from core.predmkt.mathbots import _leg_cost
from core.predmkt.strategies import _info, _room, _side_fair, fair_value


def fair_value_dist(m, snap, fv, book, cfg):
    if fv is None:
        return
    if fv.get("touched"):
        fair_value(m, snap, fv, book, cfg)
        return
    model = cfg["dist_model"]
    if model in ("fhs", "evt"):
        p = empirical.prob(m, fv, evt=(model == "evt"))
    elif model == "regime":
        p = models3.regime_prob(m, fv)
    elif model == "seasonal":
        mult = models3.seasonal_mult(m["coin"], m["end"] - fv["tau"], fv["tau"])
        if not mult:
            return
        s2 = fv["s2"] * mult
        p = (pricing.prob_touch(fv["S"], fv["K"], s2, fv["tau"]) if m["kind"] == "touch"
             else pricing.prob_above(fv["S"], fv["K"], s2, fv["tau"], m.get("twap_s", 0.0)))
    else:
        raise ValueError(model)
    if p is not None:
        fair_value(m, snap, dict(fv, fair=p), book, cfg)


def obi_direction(m, snap, fv, book, cfg):
    if fv is None or m["kind"] == "touch" or m["dur"] > cfg["max_dur"] or book.held(m["id"]) or not _room(book, cfg):
        return
    if fv["elapsed"] > cfg["max_elapsed"] or fv["tau"] < cfg.get("min_tau", 60):
        return
    imb = models3.imbalance(m["coin"])
    if imb is None or abs(imb) < cfg["min_imbalance"]:
        return
    side = "yes" if imb > 0 else "no"
    q = snap[side]
    a = q["ask"]
    f = _side_fair(fv, side, cfg.get("fair_cap", 0.97))
    if a is None or q["ask_sz"] <= 0 or a > cfg["px_hi"] or a > f + cfg["max_premium"]:
        return
    fee = m.get("fee_rate", 0.0) * a * (1 - a) + m.get("settle_fee", 0.0) * f
    book.take(m, side, a, cfg["usd"], _info(fv, side, f - a - fee, imbalance=round(imb, 3)))


def calibrated_value(m, snap, fv, book, cfg):
    if fv is None or fv.get("touched"):
        return
    p, st = models3.calibrated(m, fv, snap)
    if p is not None:
        fair_value(m, snap, dict(fv, fair=p), book, cfg)


def cross_arb(view, book, cfg, now):
    """view: every venue's latest snapshots {venue|id: (market, snap, time, fv)}. Pairs only
    legs on DIFFERENT venues with the same coin, the same expiry (within 1 s) and the same
    settlement reference (Chainlink BTC/USD 60s TWAP). Polymarket strikes are estimates, so the
    strikes must differ by >= min_gap_bp."""
    if len(book.markets_open()) >= cfg.get("max_open", 40):
        return
    rows = [(m, s, fv) for (m, s, t, fv) in list(view.values())
            if now - t <= cfg["max_age_s"] and m["end"] - now >= cfg["min_tau"] and m.get("ref") == cfg["ref"]]
    groups = {}
    for m, s, fv in rows:
        K = m["K"] if m["K"] is not None else (fv or {}).get("K")
        if K and m["kind"] in ("above", "updown"):
            groups.setdefault((m["coin"], round(m["end"])), []).append((float(K), m, s))
    for g in groups.values():
        g.sort(key=lambda x: x[0])
        for i in range(len(g)):
            for j in range(i + 1, len(g)):
                (k1, m1, s1), (k2, m2, s2) = g[i], g[j]
                if m1["venue"] == m2["venue"] or (k2 / k1 - 1.0) * 1e4 < cfg["min_gap_bp"]:
                    continue
                if book.held(m1["id"], "yes") or book.held(m2["id"], "no"):
                    continue
                ya, na = s1["yes"]["ask"], s2["no"]["ask"]
                if ya is None or na is None:
                    continue
                edge = 1.0 - _leg_cost(m1, ya) - _leg_cost(m2, na)
                if edge < cfg["min_edge"]:
                    continue
                sh = min(cfg["usd"] / (ya + na), s1["yes"]["ask_sz"], s2["no"]["ask_sz"])
                if sh < max(m1.get("min_size", 1), m2.get("min_size", 1)):
                    continue
                info = {"arb": "cross", "edge": round(edge, 4), "fair": None, "tau": round(m1["end"] - now, 1),
                        "legs": [f"{m1['venue']}:{m1['id']}:yes@{ya}", f"{m2['venue']}:{m2['id']}:no@{na}"],
                        "strikes": [k1, k2]}
                book.take(m1, "yes", ya, info=info, shares=sh)
                book.take(m2, "no", na, info=info, shares=sh)


MATH3_STRATEGIES = {"fair_value_dist": fair_value_dist, "obi_direction": obi_direction,
                    "calibrated_value": calibrated_value, "cross_arb": cross_arb}
CROSS_STRATEGIES = {"cross_arb"}
