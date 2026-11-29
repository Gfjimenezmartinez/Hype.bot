"""Five more prediction-market strategies, each a different piece of math (b75-b84).
Like core/predmkt/strategies.py, each runs as one bot per venue with identical parameters.

  arb              no-arbitrage: riskless YES+NO / strike-ladder combinations (group strategy)
  fair_value_model fair_value's rules priced with fat tails (Student-t) or jumps (Merton)
  as_maker         Avellaneda-Stoikov inventory-aware market making
  kelly            fair_value's entries sized by joint fractional Kelly across correlated bets

Reused from Crypto.Quant.AI.Bot.Auto (read, not modified): the Merton path scheme of
3_montecarlo_options_pricing.py, the 3-sigma jump rule of 51_hawkes_cascade_model.py.
"""
import math

import numpy as np

from core.predmkt import feeds, pricing
from core.predmkt.strategies import _best_take, _floor_tick, _info, _room, _side_fair, fair_value


# ---------------------------------------------------------------------- fat tails / jumps
def reprice(fv, m, model):
    """Same inputs as the lognormal fair value (spot, strike, variance, time), other law."""
    if fv is None:
        return None
    if fv.get("touched"):
        return fv                                         # already touched: YES worth 1 in any model
    S, K, s2, tau, tw = fv["S"], fv["K"], fv["s2"], fv["tau"], m.get("twap_s", 0.0)
    if model == "student_t":
        p = pricing.prob_touch_t(S, K, s2, tau) if m["kind"] == "touch" else pricing.prob_above_t(S, K, s2, tau, tw)
    elif model == "merton":
        jp = feeds.jump_params(m["coin"])
        if not jp or jp["lam"] <= 0:
            return None
        # Same TOTAL variance as the lognormal/t models (live s2), split by the 25h sample's
        # jump share: diffusion s2*share, jumps lam*sig_j^2 = s2*(1-share). Scaling only the
        # diffusion to live vol mixed a live and a 25h-average level (audit 2026-11-29).
        lam = jp["lam"]
        sd2 = s2 * jp["diff_share"]
        sj = math.sqrt(s2 * (1.0 - jp["diff_share"]) / lam)
        # jump mean set to 0: one day's average jump is mostly that day's trend, not a law
        p = (pricing.prob_touch_merton(S, K, sd2, lam, 0.0, sj, tau) if m["kind"] == "touch"
             else pricing.prob_above_merton(S, K, sd2, lam, 0.0, sj, tau, tw))
    else:
        raise ValueError(model)
    return None if p is None else dict(fv, fair=p)


def fair_value_model(m, snap, fv, book, cfg):
    """fair_value's rules, unchanged, priced with cfg['model'] (student_t | merton)."""
    fair_value(m, snap, reprice(fv, m, cfg["model"]), book, cfg)


# ---------------------------------------------------------------------- Avellaneda-Stoikov
def as_maker(m, snap, fv, book, cfg):
    """Avellaneda & Stoikov (2008) quotes on a binary contract.

    Reservation price r = f - q * k_inv * V, half-spread d = gamma * V / 2 + d0, with f the
    model fair value, V = f(1 - f) the variance of the remaining payoff (shrinks as the
    outcome becomes certain: this is how time to expiry enters) and q the net YES inventory
    in stakes (+ long YES, - long NO). Bid YES at r - d and NO at (1 - r) - d: a long book
    shades its YES bid down and its NO bid up, so fills pull inventory back toward flat.
    Holding YES and NO together is a hedge (a pair pays exactly $1). <= max_stakes a side.
    """
    mid = m["id"]
    if fv is None or fv["tau"] < cfg.get("min_tau", 60) or (
            not book.held(mid) and len(book.markets_open()) >= cfg.get("max_open", 40)):
        book.cancel_stale(mid, set())
        return
    f = _side_fair(fv, "yes", cfg.get("fair_cap", 0.97))
    q = (book.shares(mid, "yes") - book.shares(mid, "no")) / (cfg["usd"] / 0.5)
    V = f * (1.0 - f)
    r = f - q * cfg["k_inv"] * V
    d = cfg["gamma"] * V / 2.0 + cfg["d0"]
    keep = set()
    for side, raw in (("yes", r - d), ("no", (1.0 - r) - d)):
        px = _floor_tick(raw - m.get("settle_fee", 0.0), m["tick"])
        qs = snap[side]
        if not (cfg["px_lo"] <= px <= cfg["px_hi"]):
            continue
        if qs["ask"] is not None and px >= qs["ask"]:
            continue                                  # would cross: a take, not a quote
        if book.shares(mid, side) * px >= cfg["max_stakes"] * cfg["usd"]:
            continue
        alone = qs["bid"] is None or px > qs["bid"] + 1e-12
        f_side = f if side == "yes" else 1.0 - f
        book.quote(m, side, round(px, 6), cfg["usd"],
                   _info(fv, side, f_side - px, q=round(q, 3), r=round(r, 4), half_spread=round(d, 4)), alone)
        keep.add(f"{mid}|{side}")
    book.cancel_stale(mid, keep)


# ---------------------------------------------------------------------- joint Kelly
def kelly_scenarios(book, venue, cand, n, seed):
    """Wealth at the candidate's expiry across n joint scenarios of every coin held:
    correlated Gaussian log-increments between successive expiries (same marginals as the
    lognormal fair value; correlation of 1m returns over ~4h). Returns (wealth, payoff)."""
    rng = np.random.default_rng(seed)
    legs = [(p["coin"], p["end"], float(p["K"]), p["side"], p["shares"])
            for p in book.positions.values() if p.get("K") and p["kind"] in ("above", "updown")]
    other = 0.0                                       # unmodelled legs (touch): at their current bid
    for k, p in book.positions.items():
        if not (p.get("K") and p["kind"] in ("above", "updown")):
            bid = (book.marks.get(k.rsplit("|", 1)[0]) or {}).get(p["side"])
            other += p["shares"] * (bid if bid is not None else p["cost"] / p["shares"])
    coins = sorted({c for c, *_ in legs} | {cand["coin"]})
    if venue == "polymarket":
        feeds.refresh_spot_pm(coins)
    spot = {c: cand["S"] if c == cand["coin"] else (feeds.spot_pm(c) if venue == "polymarket" else feeds.spot_hl(c))
            for c in coins}
    s2 = {c: cand["s2"] if c == cand["coin"] else feeds.var_per_s(c) for c in coins}
    if any(not spot[c] or not s2[c] for c in coins):
        return None
    now = cand["now"]
    times = sorted({t for _, t, *_ in legs if t > now} | {cand["end"]})
    R = feeds.corr(coins)
    L = np.linalg.cholesky(R + 1e-9 * np.eye(len(coins)))
    var = np.array([s2[c] for c in coins])
    logS = np.tile(np.log([spot[c] for c in coins]), (n, 1))
    at, prev = {}, now
    for t in times:
        dt = max(0.0, t - prev)
        logS = logS + (rng.standard_normal((n, len(coins))) @ L.T) * np.sqrt(var * dt) - 0.5 * var * dt
        at[t], prev = logS.copy(), t
    ci = {c: i for i, c in enumerate(coins)}
    wealth = np.full(n, book.cash + other)
    for c, t, K, side, sh in legs:
        x = at[t][:, ci[c]] if t in at else np.full(n, math.log(spot[c]))
        yes = x >= math.log(K)
        wealth = wealth + sh * (yes if side == "yes" else ~yes)
    yes_c = at[cand["end"]][:, ci[cand["coin"]]] >= math.log(cand["K"])
    return wealth, (yes_c if cand["side"] == "yes" else ~yes_c).astype(float)


def kelly(m, snap, fv, book, cfg):
    """fair_value's entry rule (same min_edge), staked by fractional (1/4) Kelly given everything
    already held, capped at max_bet: maximise E[log wealth] over joint scenarios of all coins (BTC/ETH/SOL/XRP
    1m returns correlate ~0.9, so ten open $100 bets are nearly one $1,000 bet)."""
    from scipy.optimize import minimize_scalar
    if fv is None or m["kind"] == "touch" or fv["tau"] < cfg.get("min_tau", 20) or book.held(m["id"]) \
            or not _room(book, cfg):
        return
    b = _best_take(m, snap, fv, cfg)
    if not b or b[1] < cfg["min_edge"]:
        return
    side, edge, a = b
    cand = {"coin": m["coin"], "end": m["end"], "K": fv["K"], "side": side, "S": fv["S"], "s2": fv["s2"],
            "now": m["end"] - fv["tau"]}
    sc = kelly_scenarios(book, m["venue"], cand, cfg.get("n_scen", 3000), seed=int(m["end"]) % 100_000)
    if sc is None:
        return
    wealth, pay = sc
    g = pay / a - 1.0 - m.get("fee_rate", 0.0) * (1 - a) - m.get("settle_fee", 0.0) * pay / a   # return per $1
    if g.mean() <= 0:
        return
    hi = float(wealth.mean())                        # full Kelly is searched without the bet cap ...
    if g.min() < 0:
        hi = min(hi, 0.999 * float(wealth.min()) / -float(g.min()))
    res = minimize_scalar(lambda x: -float(np.mean(np.log(np.maximum(wealth + x * g, 1e-9)))),
                          bounds=(0.0, max(hi, 1e-6)), method="bounded")
    x = min(cfg["max_bet"], cfg["kelly_frac"] * float(res.x))   # ... then scaled, then capped
    if x < cfg.get("min_bet", 10):
        return
    book.take(m, side, a, x, _info(fv, side, edge, kelly_full=round(float(res.x), 2), stake=round(x, 2),
                                   scen_p=round(float(pay.mean()), 4)))


# ---------------------------------------------------------------------- no-arbitrage
def _leg_cost(m, a):
    """Price + taker fee + settlement fee on the $1 a winning share pays (worst case)."""
    return a + m.get("fee_rate", 0.0) * a * (1 - a) + m.get("settle_fee", 0.0)


def arb(view, book, cfg, now):
    """Riskless combinations, both legs held to settlement (payoff >= $1 in every outcome):
      complement  YES + NO of one Polymarket market (two separate books) for < $1 after fees.
      ladder      same coin, expiry and settlement price: P(>= K1) >= P(>= K2) when K1 < K2,
                  so YES(K1) + NO(K2) pays $1 or $2 -- buy both when they cost < $1.
                  Polymarket: Up/Down windows of different lengths that END together all
                  settle on the same Chainlink TWAP; their strikes (start TWAPs) are our
                  estimates, so a min_gap keeps estimation error from flipping the order.
                  Hyperliquid: threshold markets with the same expiry AND price reference.
    view: {key: (market, snap, snap_time, fv)}. Legs execute independently on their next
    snapshots, so legging risk (one leg fills, the other does not) is real and kept."""
    if len(book.markets_open()) >= cfg.get("max_open", 40):
        return
    rows = [(m, s, fv) for (m, s, t, fv) in view.values() if now - t <= cfg["max_age_s"] and m["end"] - now >= cfg["min_tau"]]

    def go(legs, edge, kind):
        sh = min(cfg["usd"] / sum(a for _, _, a, _ in legs), *[sz for _, _, _, sz in legs])
        if sh < max(m.get("min_size", 1) for m, *_ in legs):
            return
        info = {"arb": kind, "edge": round(edge, 4), "fair": None, "tau": round(legs[0][0]["end"] - now, 1),
                "legs": [f"{m['id']}:{s}@{a}" for m, s, a, _ in legs]}
        for m, s, a, _ in legs:
            book.take(m, s, a, info=info, shares=sh)

    for m, s, fv in rows:                                    # complement (Polymarket)
        y, n = s["yes"], s["no"]
        if m["venue"] != "polymarket" or y["ask"] is None or n["ask"] is None or book.held(m["id"]):
            continue
        edge = 1.0 - _leg_cost(m, y["ask"]) - _leg_cost(m, n["ask"])
        if edge >= cfg["min_edge"]:
            go([(m, "yes", y["ask"], y["ask_sz"]), (m, "no", n["ask"], n["ask_sz"])], edge, "complement")

    groups = {}
    for m, s, fv in rows:                                    # ladders
        K = m["K"] if m["K"] is not None else (fv or {}).get("K")
        if m["kind"] in ("above", "updown") and K:
            groups.setdefault((m["coin"], round(m["end"]), m.get("ref", m["venue"])), []).append((float(K), m, s))
    for g in groups.values():
        g.sort(key=lambda x: x[0])
        for i in range(len(g)):
            for j in range(i + 1, len(g)):
                (k1, m1, s1), (k2, m2, s2) = g[i], g[j]
                if (k2 / k1 - 1.0) * 1e4 < cfg["min_gap_bp"].get(m1["venue"], 0.0):
                    continue
                if book.held(m1["id"], "yes") or book.held(m2["id"], "no"):
                    continue
                ya, na = s1["yes"]["ask"], s2["no"]["ask"]
                if ya is None or na is None:
                    continue
                edge = 1.0 - _leg_cost(m1, ya) - _leg_cost(m2, na)
                if edge >= cfg["min_edge"]:
                    go([(m1, "yes", ya, s1["yes"]["ask_sz"]), (m2, "no", na, s2["no"]["ask_sz"])], edge, "ladder")


MATH_STRATEGIES = {"fair_value_model": fair_value_model, "as_maker": as_maker, "kelly": kelly, "arb": arb}
GROUP_STRATEGIES = {"arb"}
ALLOW_BOTH = {"arb", "as_maker"}
