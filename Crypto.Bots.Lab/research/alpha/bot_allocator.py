"""Allocating capital across bots by their ALPHA, not their raw P&L (2026-11-28).

Read-only research. Input: daily returns of every main book in the Binance multi-year
replay (~/.cryptobotslab/replay_bn/runs, 2022 -> now; the latest run of each bot).

Walk-forward, rebalanced monthly; at each rebalance only the past LOOKBACK days are used:

  1. ISOLATE   beta_i = OLS beta of bot i's daily return to BTC's; hedged return
               h_i = r_i - beta_i r_BTC (the hedge is applied out of sample with the beta
               estimated in sample, so a wrong beta shows up as residual BTC exposure).
  2. ESTIMATE  mu_i = shrunk mean of h_i: n_eff/(n_eff+K) x mean, n_eff = active days.
  3. ALLOCATE  most alpha for a fixed tail-risk budget -- firm/alpha_book.cvar_lp, a
               Rockafellar-Uryasev linear program (ESE 403 / 415):
                 max  mu'w   s.t.  CVaR_95(h'w) <= CVAR_CAP (daily), 0 <= w_i <= 3, sum w <= 12
               w_i = multiples of bot i as it runs; the rest is cash. The CVaR constraint's
               dual is the price of risk: extra daily alpha per unit of daily CVaR budget.
               (A first version maximised mu'w - CVaR with sum w = 1; with a cash option it
               held nothing, because daily alpha is ~1bp and the penalty ~1%: that version was
               really a minimum-CVaR portfolio, so it was replaced.)

Compared (all out of sample, same months):
  EW raw        equal weight, unhedged          EW hedged     equal weight, BTC-hedged
  InvVol hedged inverse-volatility (risk parity without correlations), hedged
  CVaR hedged   the LP above                    BTC           buy and hold, for scale

    python research/alpha/bot_allocator.py
"""
import glob
import os
import sys

import cvxpy as cp
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
HOME = os.path.expanduser("~")
RUNS = sorted(glob.glob(os.path.join(HOME, ".cryptobotslab", "replay_bn", "runs", "2026-*")))
BN_HIST = os.path.join(HOME, ".cryptobotslab", "replay_bn", "hist")
OUT = os.path.join(HERE, "out")
LOOKBACK, K = 365, 60
SKIP = {"b0_random_baseline"}                  # the control is not a strategy


def book_returns():
    sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
    from firm.alpha_book import strategy_returns          # shadow book, else main cut at its halt
    r = {}
    for run in RUNS:                           # later runs overwrite earlier ones
        for d in glob.glob(os.path.join(run, "b*")):
            name = os.path.basename(d)
            if name in SKIP:
                continue
            x = strategy_returns(d)
            if x is not None:
                r[name] = x
    R = pd.DataFrame(r).dropna(how="all")
    btc = pd.read_pickle(os.path.join(BN_HIST, "BTC_1d.pkl"))["c"]
    btc.index = btc.index + pd.Timedelta("1D")
    return R, btc.pct_change().reindex(R.index)


def cvar_lp(H, mu):
    sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
    from firm.alpha_book import cvar_lp as lp            # one implementation, used by the live book too
    return lp(H, mu)


def stats(x):
    x = x.dropna()
    eq = (1 + x).cumprod()
    return {"ann_ret%": round(100 * ((eq.iloc[-1]) ** (365 / len(x)) - 1), 1),
            "ann_vol%": round(100 * x.std() * np.sqrt(365), 1),
            "sharpe": round(x.mean() / x.std() * np.sqrt(365), 2) if x.std() > 0 else np.nan,
            "max_dd%": round(100 * float((eq / eq.cummax() - 1).min()), 1), "days": len(x)}


def main():
    os.makedirs(OUT, exist_ok=True)
    R, btc = book_returns()
    R = R.fillna(0.0)
    months = pd.date_range(R.index[0] + pd.Timedelta(days=LOOKBACK), R.index[-1], freq="MS")
    out = {k: [] for k in ("EW raw", "EW hedged", "InvVol hedged", "CVaR hedged")}
    weights, duals, invested = [], [], []
    for m0, m1 in zip(months, list(months[1:]) + [R.index[-1] + pd.Timedelta(days=1)]):
        ins = R[(R.index < m0) & (R.index >= m0 - pd.Timedelta(days=LOOKBACK))]
        b_in = btc.reindex(ins.index).fillna(0.0)
        oos = R[(R.index >= m0) & (R.index < m1)]
        b_oos = btc.reindex(oos.index).fillna(0.0)
        if len(ins) < LOOKBACK * 0.8 or oos.empty:
            continue
        live = ins.columns[(ins != 0).sum() >= 30]             # bots that actually traded in sample
        beta = np.array([np.polyfit(b_in.values, ins[c].values, 1)[0] for c in live])
        H_in = ins[live].values - np.outer(b_in.values, beta)
        H_oos = oos[live].values - np.outer(b_oos.values, beta)
        active = (ins[live] != 0).sum().values
        mu = active / (active + K) * H_in.mean(axis=0)
        w, d_budget, d_cap = cvar_lp(H_in, mu)
        invested.append(w.sum())
        vol = H_in.std(axis=0)
        iv = (1 / np.where(vol > 0, vol, np.inf)); iv = iv / iv.sum()
        ew = np.full(len(live), 1 / len(live))
        idx = oos.index
        out["EW raw"].append(pd.Series(oos[live].values @ ew, idx))
        out["EW hedged"].append(pd.Series(H_oos @ ew, idx))
        out["InvVol hedged"].append(pd.Series(H_oos @ iv, idx))
        out["CVaR hedged"].append(pd.Series(H_oos @ w, idx))
        weights.append(pd.Series(w, live, name=m0))
        duals.append({"month": m0.date(), "risk_price": round(d_budget, 4),
                      "invested_multiples": round(float(np.sum(w)), 2),
                      "top3": ", ".join(f"{c}:{x:.2f}" for c, x in sorted(zip(live, w), key=lambda z: -z[1])[:3])})
    rows = []
    for k, v in out.items():
        x = pd.concat(v)
        j = pd.concat([x.rename("y"), btc.rename("b")], axis=1, join="inner").dropna()
        rows.append({"policy": k, **stats(x), "beta_btc": round(np.polyfit(j.b, j.y, 1)[0], 3)})
    bt = btc.reindex(pd.concat(out["EW raw"]).index)
    rows.append({"policy": "BTC buy & hold", **stats(bt), "beta_btc": 1.0})
    S = pd.DataFrame(rows)
    W = pd.DataFrame(weights).fillna(0.0)
    D = pd.DataFrame(duals)
    S.to_csv(os.path.join(OUT, "bot_allocator_policies.csv"), index=False)
    W.to_csv(os.path.join(OUT, "bot_allocator_weights.csv"))
    D.to_csv(os.path.join(OUT, "bot_allocator_duals.csv"), index=False)
    pd.set_option("display.width", 250)
    print(S.to_string(index=False))
    print("\nAverage CVaR weight per bot (months held):")
    print(W.mean().sort_values(ascending=False).round(3).head(12).to_string())
    print(D.tail(8).to_string(index=False))


if __name__ == "__main__":
    main()
