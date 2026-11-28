"""Optimising the USE of alpha: isolate it, estimate it honestly, allocate to it (2026-11-28).

Read-only research on b7's momentum signal (the signal b33 trades), on 15m (Hyperliquid,
~51 days) and 1h (Binance, 2022 -> now) bars, through research/distribution/b7_timeframes.py
(b7's own scoring, verified identical; same exits, fees and slippage as core/paper.py).

Step 1  ISOLATE   every trade carries a BTC hedge of beta x its notional (beta = the coin's
                  720-bar OLS beta to BTC, known at entry), opened and closed with the trade,
                  taker fee + slippage on both legs. Hedged R = trade R + hedge R - hedge cost.
                  What is left is the trade's alpha plus idiosyncratic noise.
Step 2  ESTIMATE  expected hedged R per cell (side x score band x stop band, bands fixed in
                  advance), from trades that had CLOSED before the entry -- walk-forward, never
                  the future -- shrunk toward zero: mu = n/(n+K) x mean (empirical Bayes, K=50).
Step 3  ALLOCATE  every bar, fill the free main-book slots by solving a 0/1 knapsack
                  (scipy milp):  max sum(mu_i x_i)  s.t.  sum x_i <= free slots,
                  sum gross_i x_i <= gross room (trade + hedge notional, 3x equity cap),
                  one position per coin, only mu_i > 0.
        SIZE      flat 1% risk, or quarter-Kelly: risk = 0.25 x mu / sigma^2 (sigma^2 = the
                  cell's walk-forward R variance), capped at 2%. Quarter-Kelly is the main
                  bot's existing fraction (risk_guards.KELLY_FRACTION), not tuned here.

Policies  P0 b7 as is          b7's greedy slots (explosion order), unhedged, flat 1%
          P1 hedged            P0's trades with the BTC hedge
          P2 hedged + MIP      walk-forward alpha estimates choose the slots
          P3 hedged + MIP + K  P2 sized by quarter-Kelly
          ALL hedged           every signal (the shadow book), hedged, flat 1%

    python research/alpha/alpha_opt.py [--tf 15m 1h]
"""
import argparse
import heapq
import importlib.util
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp

HERE = os.path.dirname(os.path.abspath(__file__))
LAB = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, LAB)
_spec = importlib.util.spec_from_file_location("b7tf", os.path.join(LAB, "research", "distribution", "b7_timeframes.py"))
tf = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tf)
from core.paper import PERP_TAKER, SLIPPAGE  # noqa: E402

OUT = os.path.join(HERE, "out")
BETA_WIN = 720
K_SHRINK = 50
KELLY_FRAC = 0.25
MAX_RISK = 0.02
FLAT_RISK = 0.01
GROSS_CAP = 3.0
SLOTS = tf.CFG["max_open"]


def betas(C):
    """Rolling OLS beta of each coin's bar returns to BTC's, using bars up to and including t."""
    r = C.pct_change(fill_method=None)
    b = r["BTC"]
    mb = b.rolling(BETA_WIN, min_periods=BETA_WIN // 2).mean()
    vb = b.rolling(BETA_WIN, min_periods=BETA_WIN // 2).var()
    mx = r.rolling(BETA_WIN, min_periods=BETA_WIN // 2).mean()
    mxy = r.mul(b, axis=0).rolling(BETA_WIN, min_periods=BETA_WIN // 2).mean()
    n = r.rolling(BETA_WIN, min_periods=BETA_WIN // 2).count()
    cov = (mxy - mx.mul(mb, axis=0)) * n / (n - 1)
    return cov.div(vb, axis=0).clip(-1, 4)


def candidates(P):
    """Every signal the shadow book would take (one per coin), with its outcome, entry beta
    and BTC's move over the trade."""
    tr = tf.books(P)
    c = tr[tr.book == "shadow"].copy()
    B = betas(P["C"])
    btc = P["C"]["BTC"].values
    cols = {k: i for i, k in enumerate(P["C"].columns)}
    c["beta"] = [B.iat[t, cols[k]] for t, k in zip(c.t, c.coin)]
    c["btc_ret"] = btc[c.exit_t.values] / btc[c.t.values] - 1
    c = c[(c.coin != "BTC") & np.isfinite(c.beta) & np.isfinite(c.btc_ret) & np.isfinite(c.r)].copy()
    # hedge: short beta x notional of BTC for a long, long it for a short. In R units
    # (notional / risk = 1 / stop_pct): hedge R = -side * beta * btc_ret / stop_pct
    hedge_cost = np.abs(c.beta) * 2 * (PERP_TAKER + SLIPPAGE) / c.stop_pct
    c["r_h"] = c.r - c.side * c.beta * c.btc_ret / c.stop_pct - hedge_cost
    c["gross"] = (1 + np.abs(c.beta)) / c.stop_pct            # trade + hedge notional per 1.0 of risk
    score = np.where(c.side > 0, c.explosion, c.exhaustion)
    c["cell"] = (c.side.astype(str) + "|" + pd.cut(score, [0, 75, 85, 101], labels=["s65", "s75", "s85"]).astype(str)
                 + "|" + pd.cut(c.stop_pct, [0, 0.015, 0.0295, 1], labels=["v_lo", "v_mid", "v_cap"]).astype(str))
    return c.sort_values(["t", "explosion"], ascending=[True, False]).reset_index(drop=True)


def walk_forward_estimates(c):
    """mu (shrunk mean hedged R) and var per candidate, from trades closed before its entry."""
    stats = {}                                              # cell -> [n, sum, sumsq]
    pending = []                                            # (exit_t, cell, r_h)
    mu, var, n_used = np.zeros(len(c)), np.zeros(len(c)), np.zeros(len(c), int)
    for i, (t, cell, ex, r) in enumerate(zip(c.t.values, c.cell.values, c.exit_t.values, c.r_h.values)):
        while pending and pending[0][0] < t:
            _, cl, rr = heapq.heappop(pending)
            s = stats.setdefault(cl, [0, 0.0, 0.0])
            s[0] += 1; s[1] += rr; s[2] += rr * rr
        n, sm, sq = stats.get(cell, [0, 0.0, 0.0])
        m = sm / n if n else 0.0
        v = (sq / n - m * m) * n / (n - 1) if n > 1 else 1.0
        mu[i], var[i], n_used[i] = n / (n + K_SHRINK) * m, max(v, 0.05), n
        heapq.heappush(pending, (ex, cell, r))
    c = c.copy()
    c["mu"], c["var"], c["n_est"] = mu, var, n_used
    return c


def knapsack(mu, gross, free, room):
    """0/1 knapsack: max mu.x  s.t.  sum x <= free, gross.x <= room."""
    n = len(mu)
    if n == 0 or free <= 0:
        return np.zeros(n, bool)
    A = np.vstack([np.ones(n), gross])
    res = milp(c=-mu, constraints=LinearConstraint(A, -np.inf, [free, room]), integrality=np.ones(n),
               bounds=Bounds(0, 1))
    return (res.x > 0.5) if res.success else np.zeros(n, bool)


def simulate(c, policy):
    """Main-book slot simulation. Returns the taken trades with their risk fraction."""
    held = {}                                               # coin -> (exit_t, gross)
    taken = []
    for t, g in c.groupby("t", sort=True):
        for k in [k for k, (e, _) in held.items() if e <= t]:
            del held[k]
        g = g[~g.coin.isin(held)]
        free = SLOTS - len(held)
        if g.empty or free <= 0:
            continue
        if policy in ("P0", "P1"):                          # b7: explosion order, first come first served
            pick = g.head(free)
            risk = np.full(len(pick), FLAT_RISK)
        else:
            g = g[g.mu > 0]
            if g.empty:
                continue
            risk_g = (np.clip(KELLY_FRAC * g.mu / g["var"], 0, MAX_RISK) if policy == "P3"
                      else np.full(len(g), FLAT_RISK))
            used = sum(gr for _, gr in held.values())
            x = knapsack(g.mu.values, g.gross.values * np.asarray(risk_g), free, GROSS_CAP - used)
            pick, risk = g[x], np.asarray(risk_g)[x]
            keep = risk > 0
            pick, risk = pick[keep], risk[keep]
        for (_, row), rk in zip(pick.iterrows(), risk):
            held[row.coin] = (row.exit_t, row.gross * rk if policy != "P0" else rk / row.stop_pct)
            taken.append(dict(row, risk=rk))
    return pd.DataFrame(taken)


def evaluate(name, x, rcol, btc_daily, start):
    """Per-trade and daily-P&L statistics for one policy (P&L in % of equity, simple sum)."""
    if x.empty:
        return {"policy": name, "trades": 0}
    x = x[x.time >= start]
    pnl = x.risk * x[rcol]
    day = x.exit_time.dt.floor("D")
    d = pnl.groupby(day).sum()
    d = d.reindex(pd.date_range(d.index.min(), d.index.max(), freq="D"), fill_value=0.0)
    m, lo, hi = tf.ev_ci(x.assign(r=x[rcol]))
    j = pd.concat([d.rename("y"), btc_daily.rename("b")], axis=1, join="inner").dropna()
    beta = np.polyfit(j.b, j.y, 1)[0] if len(j) > 10 else np.nan
    return {"policy": name, "trades": len(x), "mean_R": round(m, 3), "R_CI95": f"[{lo:+.3f}, {hi:+.3f}]",
            "win%": round(100 * (x[rcol] > 0).mean(), 1), "avg_risk%": round(100 * x.risk.mean(), 2),
            "return%": round(100 * d.sum(), 1), "sharpe": round(d.mean() / d.std() * np.sqrt(365), 2) if d.std() > 0 else np.nan,
            "max_dd%": round(100 * float((d.cumsum() - d.cumsum().cummax()).min()), 1),
            "daily_beta_btc": round(beta, 3), "days": len(d)}


def run(tfname):
    hl_coins = json.load(open(os.path.join(tf.HL, "universe.json")))["coins"]
    bn_coins = json.load(open(os.path.join(tf.BN, "universe.json")))["coins"]
    if tfname == "15m":
        bars, root, bar = tf.load(tf.HL, "15m", hl_coins), tf.HL, pd.Timedelta("15min")
    else:
        bars, root, bar = tf.load(tf.BN, "1h", bn_coins), tf.BN, pd.Timedelta("1h")
    F = tf.funding_panel(root, list(bars), tf.panel(bars, "c").index, bar)
    P = tf.build(bars, F, bar)
    c = walk_forward_estimates(candidates(P))
    btc = P["C"]["BTC"]
    btc_daily = btc.resample("1D").last().pct_change().dropna()
    # evaluation starts once the estimates have had a quarter of the sample to learn
    start = c.time.quantile(0.25)
    rows = [evaluate("ALL unhedged", c.assign(risk=FLAT_RISK), "r", btc_daily, start),
            evaluate("ALL hedged", c.assign(risk=FLAT_RISK), "r_h", btc_daily, start)]
    for pol, rcol, label in (("P0", "r", "P0 b7 as is"), ("P1", "r_h", "P1 hedged"),
                             ("P2", "r_h", "P2 hedged + MIP"), ("P3", "r_h", "P3 hedged + MIP + qKelly")):
        rows.append(evaluate(label, simulate(c, pol), rcol, btc_daily, start))
    S = pd.DataFrame(rows)
    S.insert(0, "tf", tfname)
    cells = (c[c.time >= start].groupby("cell").agg(n=("r_h", "size"), raw_R=("r", "mean"), hedged_R=("r_h", "mean"),
                                                    beta=("beta", "mean")).round(3).reset_index())
    cells.insert(0, "tf", tfname)
    # did the walk-forward estimate rank trades? realised hedged R by mu quintile
    e = c[(c.time >= start) & (c.n_est >= 30)].copy()
    e["mu_q"] = pd.qcut(e.mu.rank(method="first"), 5, labels=["q1 low", "q2", "q3", "q4", "q5 high"])
    calib = e.groupby("mu_q", observed=True).agg(n=("r_h", "size"), mu=("mu", "mean"), realised=("r_h", "mean")).round(3).reset_index()
    calib.insert(0, "tf", tfname)
    return S, cells, calib


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tf", nargs="*", default=["15m", "1h"])
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    outs = [run(t) for t in a.tf]
    S, Cc, Ca = (pd.concat(z) for z in zip(*outs))
    pd.set_option("display.width", 250)
    for name, df in (("alpha_opt_policies", S), ("alpha_opt_cells", Cc), ("alpha_opt_calibration", Ca)):
        df.to_csv(os.path.join(OUT, f"{name}.csv"), index=False)
        print(df.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
