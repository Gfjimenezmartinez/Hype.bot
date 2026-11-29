"""Which BTC beta hedges an alt best over the next 24h? Rolling OLS vs a Kalman filter
(ESE 4xx control / state estimation), 2026-11-29. Read-only.

Question for b47 (and any hedged book): b47 hedges each leg with the coin's 168h OLS beta
to BTC, fixed for the next 24h. A beta that drifts is a hidden state; a Kalman filter tracks
it with a random-walk model:

    beta_t = beta_{t-1} + w_t           (state; discount form: P_prior = P / delta)
    r_t    = beta_t * b_t + e_t         (observation: coin vs BTC hourly log returns)
    R_t    = EWMA of the innovation^2   (observation noise, half-life ~1 week)

Each 00 UTC, every method's beta (data to that hour only) hedges the coin's NEXT 24h:
    hedged = R_coin(t, t+24h) - beta * R_BTC(t, t+24h)
Score = mean squared hedged return, pooled over coins and days; lower = better hedge.
Paired per-day differences vs b47's OLS168 give a day-clustered t.

Methods, fixed before any result: OLS168 (b47), OLS720, KF with delta in {0.99, 0.995,
0.998, 0.999}. delta is CHOSEN on the first half of the Binance sample only, then judged on
the second half and, out of venue, on Hyperliquid. Betas clipped to [-1, 4] like b47.

    python research/hedge/kalman_beta.py
"""
import glob
import os

import numpy as np
import pandas as pd
from numba import njit

HOME = os.path.expanduser("~")
HIST = {"binance": os.path.join(HOME, ".cryptobotslab", "replay_bn", "hist"),
        "hyperliquid": os.path.join(HOME, ".cryptobotslab", "replay", "hist")}
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")
DELTAS = (0.99, 0.995, 0.998, 0.999)
R_LAMBDA = 0.99587                       # EWMA half-life 168h
MAX_COINS = 80                           # most-traded alts by dollar volume (b47 trades the top 60)
CLIP = (-1.0, 4.0)


@njit(cache=True)
def kalman(r, b, delta, lam):
    n = len(r)
    out = np.empty(n)
    beta, P, R = 1.0, 1.0, 1e-4
    for i in range(n):
        if np.isfinite(r[i]) and np.isfinite(b[i]):
            Pp = P / delta
            y = r[i] - beta * b[i]
            S = b[i] * b[i] * Pp + R
            K = Pp * b[i] / S
            beta = beta + K * y
            P = (1.0 - K * b[i]) * Pp
            R = lam * R + (1.0 - lam) * y * y
        out[i] = beta
    return out


def rolling_ols(r, b, h):
    rs, bs = pd.Series(r), pd.Series(b)
    cov = rs.rolling(h, min_periods=48).cov(bs)
    var = bs.rolling(h, min_periods=48).var()
    return (cov / var).values


def load(venue):
    d = HIST[venue]
    btc = pd.read_pickle(os.path.join(d, "BTC_1h.pkl"))["c"]
    coins = []
    for p in glob.glob(os.path.join(d, "*_1h.pkl")):
        c = os.path.basename(p)[:-7]
        if c in ("BTC",) or c.endswith("USDC"):
            continue
        x = pd.read_pickle(p)
        coins.append((float((x["c"] * x["v"]).tail(24 * 90).mean()), c, x["c"]))
    coins.sort(reverse=True)
    return btc, [(c, s) for _, c, s in coins[:MAX_COINS]]


def evaluate(venue):
    btc, coins = load(venue)
    rows = []
    for coin, px in coins:
        j = pd.concat([np.log(px).diff().rename("r"), np.log(btc).diff().rename("b")], axis=1).dropna()
        if len(j) < 24 * 30:
            continue
        r, b = j["r"].values, j["b"].values
        betas = {"OLS168": rolling_ols(r, b, 168), "OLS720": rolling_ols(r, b, 720)}
        for dl in DELTAS:
            betas[f"KF{dl}"] = kalman(r, b, dl, R_LAMBDA)
        idx = j.index
        lp, lb = np.log(px.reindex(idx)), np.log(btc.reindex(idx))
        fwd_r = (lp.shift(-24) - lp).values
        fwd_b = (lb.shift(-24) - lb).values
        at = np.where((idx.hour == 0) & np.isfinite(fwd_r) & np.isfinite(fwd_b))[0]
        at = at[at >= 720]                                      # every method has a full window
        if not len(at):
            continue
        rec = {"coin": coin, "t": idx[at], "unhedged": fwd_r[at] ** 2}
        for k, bt in betas.items():
            be = np.clip(bt[at], *CLIP)
            rec[k] = (fwd_r[at] - be * fwd_b[at]) ** 2
            rec[k + "_beta"] = be
        rows.append(pd.DataFrame(rec))
    return pd.concat(rows, ignore_index=True)


def score(df, methods, base="OLS168"):
    out = []
    day = df["t"].dt.floor("D")
    for m in methods:
        dif = (df[m] - df[base]).groupby(day).mean()
        t = dif.mean() / (dif.std(ddof=1) / np.sqrt(len(dif))) if len(dif) > 1 and m != base else np.nan
        out.append({"method": m, "mse_x1e4": round(1e4 * df[m].mean(), 3),
                    "vs_OLS168_%": round(100 * (df[m].mean() / df[base].mean() - 1), 2),
                    "t_vs_OLS168": round(float(t), 2) if t == t else np.nan,
                    "days": int(day.nunique()), "coin_days": len(df)})
    return pd.DataFrame(out)


def main():
    os.makedirs(OUT, exist_ok=True)
    methods = ["unhedged", "OLS168", "OLS720"] + [f"KF{d}" for d in DELTAS]
    bn = evaluate("binance")
    mid = bn["t"].sort_values().iloc[len(bn) // 2]
    first, second = bn[bn["t"] < mid], bn[bn["t"] >= mid]
    s1 = score(first, methods)
    best = min((f"KF{d}" for d in DELTAS), key=lambda m: first[m].mean())
    print(f"Binance first half (choose delta) to {mid.date()}:\n{s1.to_string(index=False)}\nchosen: {best}\n")
    s2 = score(second, methods)
    print(f"Binance second half (judge):\n{s2.to_string(index=False)}\n")
    hl = evaluate("hyperliquid")
    s3 = score(hl, methods)
    print(f"Hyperliquid (out of venue, judge):\n{s3.to_string(index=False)}\n")
    for name, s in (("bn_first", s1), ("bn_second", s2), ("hyperliquid", s3)):
        s.insert(0, "sample", name)
    pd.concat([s1, s2, s3]).assign(chosen=best).to_csv(os.path.join(OUT, "kalman_beta_summary.csv"), index=False)


if __name__ == "__main__":
    main()
