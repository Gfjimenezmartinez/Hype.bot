"""The four prediction-market strategies. Each runs as one bot PER VENUE (same code, same
parameters), so Polymarket vs Hyperliquid is a clean comparison of the venues.

Every strategy gets, per fresh book snapshot of one market:
  m     market dict (core/predmkt/polymarket.py or hlout.py)
  snap  {"yes": {bid, bid_sz, ask, ask_sz}, "no": {...}}
  fv    {"fair": P(YES), "tau", "S", "K", "s2", "elapsed"} from core/predmkt/pricing.py, or None
  book  the bot's BinaryBook;  cfg  the bot's CONFIG
Costs counted in every edge: the venue's taker fee per share (Polymarket rate*p*(1-p)) and
the settlement fee on the expected payout (Hyperliquid).

  fair_value  take any side whose ask is >= min_edge below the model's fair value.
  late        same, but only in the last 20% of the window and only on the likely winner
              (fair >= 0.85): near-decided markets whose price lags the underlying.
  momentum    early in the window, bet that the recent move continues (|z| >= 1 over the
              last window-length), paying at most fair + 3c. Tests whether momentum adds
              anything over the random-walk price. Mostly a labelled-data generator for ML.
  maker       rest bids fair - 3c on both sides (no taker fee), re-quote as fair moves.
              Fills only when a seller comes down to us (see book.py) -- adverse selection
              included.
"""
import math

from core.predmkt import feeds


def _fees(m, side_fair, p):
    return m.get("fee_rate", 0.0) * p * (1 - p) + m.get("settle_fee", 0.0) * side_fair


def _side_fair(fv, side, cap=0.97):
    """Model probability for one side, never more confident than `cap` (fat tails: the
    lognormal model put a -8.5% BTC touch in 31h at 0.3%, the market at 5-8%)."""
    f = fv["fair"] if side == "yes" else 1.0 - fv["fair"]
    return min(cap, max(1.0 - cap, f))


def _info(fv, side, edge, **kw):
    d = {"fair": round(_side_fair(fv, side, 1.0), 4), "edge": round(edge, 4), "tau": round(fv["tau"], 1),
         "S": fv["S"], "K": fv["K"], "s2": fv["s2"], "elapsed": round(fv["elapsed"], 3)}
    d.update(kw)
    return d


def _room(book, cfg):
    return len(book.positions) < cfg.get("max_open", 40)


def _best_take(m, snap, fv, cfg, sides=("yes", "no")):
    best = None
    for side in sides:
        q = snap[side]
        a = q["ask"]
        if a is None or not (cfg["px_lo"] <= a <= cfg["px_hi"]) or q["ask_sz"] <= 0:
            continue
        f = _side_fair(fv, side, cfg.get("fair_cap", 0.97))
        edge = f - a - _fees(m, f, a)
        if best is None or edge > best[1]:
            best = (side, edge, a)
    return best


def fair_value(m, snap, fv, book, cfg):
    if fv is None or fv["tau"] < cfg.get("min_tau", 20) or book.held(m["id"]) or not _room(book, cfg):
        return
    b = _best_take(m, snap, fv, cfg)
    if b and b[1] >= cfg["min_edge"]:
        book.take(m, b[0], b[2], cfg["usd"], _info(fv, b[0], b[1]))


def late(m, snap, fv, book, cfg):
    if fv is None or book.held(m["id"]) or not _room(book, cfg):
        return
    if fv["tau"] > cfg["late_frac"] * m["dur"] or fv["tau"] < cfg.get("min_tau", 10):
        return
    side = "yes" if fv["fair"] >= 0.5 else "no"
    if _side_fair(fv, side, 1.0) < cfg["min_fair"]:
        return
    b = _best_take(m, snap, fv, cfg, sides=(side,))
    if b and b[1] >= cfg["min_edge"]:
        book.take(m, b[0], b[2], cfg["usd"], _info(fv, b[0], b[1]))


def momentum(m, snap, fv, book, cfg):
    if fv is None or m["kind"] == "touch" or book.held(m["id"]) or not _room(book, cfg):
        return
    if fv["elapsed"] > cfg["max_elapsed"] or fv["tau"] < cfg.get("min_tau", 60):
        return
    look = min(m["dur"], cfg.get("max_lookback_s", 3600))
    r = feeds.ret(m["coin"], look, spot=None)
    if r is None or not fv["s2"]:
        return
    z = r / math.sqrt(fv["s2"] * look)
    if abs(z) < cfg["z_min"]:
        return
    side = "yes" if z > 0 else "no"
    q = snap[side]
    a = q["ask"]
    f = _side_fair(fv, side, cfg.get("fair_cap", 0.97))
    if a is None or q["ask_sz"] <= 0 or a > cfg["px_hi"] or a > f + cfg["max_premium"]:
        return
    book.take(m, side, a, cfg["usd"], _info(fv, side, f - a - _fees(m, f, a), z=round(z, 3), look_s=look))


def _floor_tick(x, tick):
    return math.floor(x / tick + 1e-9) * tick


def maker(m, snap, fv, book, cfg):
    mid = m["id"]
    if fv is None or fv["tau"] < cfg.get("min_tau", 60) or book.held(mid) or not _room(book, cfg):
        book.cancel_stale(mid, set())
        return
    keep = set()
    for side in ("yes", "no"):
        q, f = snap[side], _side_fair(fv, side, cfg.get("fair_cap", 0.97))
        px = _floor_tick(f - cfg["maker_edge"] - m.get("settle_fee", 0.0) * f, m["tick"])
        if px < cfg["px_lo"] or px > cfg["px_hi"]:
            continue
        if q["ask"] is not None and px >= q["ask"]:
            continue                              # would cross: that is a take, not a quote
        alone = q["bid"] is None or px > q["bid"] + 1e-12
        book.quote(m, side, round(px, 6), cfg["usd"], _info(fv, side, f - px), alone)
        keep.add(f"{mid}|{side}")
    book.cancel_stale(mid, keep)


STRATEGIES = {"fair_value": fair_value, "late": late, "momentum": momentum, "maker": maker}
