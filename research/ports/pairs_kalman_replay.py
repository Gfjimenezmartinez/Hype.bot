"""Replay of the main bot's Kalman-spread pairs signal (64_pairs_stat_arb.evaluate_spread) on
Binance 1h bars 2022+, before it becomes lab bot b97 (2026-11-29). Read-only.

Rules unchanged from the main bot: curated pairs; 30-day (720h) correlation of hourly log returns
>= 0.75 and Engle-Granger p < 0.10 on the formation window; Kalman hedge ratio (delta 1e-5) run
over the last 1,000 bars; spread LEVEL log A - beta log B over the last 720 bars; Student-t fit
(current bar excluded); enter beyond the fitted 10th/90th percentile, target the fitted median,
stop beyond the 1st/99th; skip if already past the stop; max hold 168h (alt_executor).
Evaluated every 4 hours (the bot checks hourly), one package per pair at a time; exits checked
hourly on closes. Returns per package on the A leg's notional (B leg = beta x A), net of
0.065% per side on both legs.
The main bot's live shadow grade of this signal: 13 signals, 0 wins, -2.11% each (alt_executor).
"""
import os

import numpy as np
import pandas as pd
from numba import njit
from scipy import stats
from statsmodels.tsa.stattools import coint

HIST = os.path.join(os.path.expanduser("~"), ".cryptobotslab", "replay_bn", "hist")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")
PAIRS = [("ETH", "BTC"), ("SOL", "ETH"), ("SOL", "BTC"), ("BNB", "BTC"), ("AVAX", "SOL"), ("LINK", "ETH")]
FORM, KBARS, STEP, MAX_HOLD = 720, 1000, 4, 168
COST = 0.00065


@njit(cache=True)
def kalman_beta_last(y, x, delta):
    q = delta / (1 - delta)
    s0, s1 = 1.0, 0.0
    p00, p01, p11 = 1.0, 0.0, 1.0
    dy = np.diff(y)
    r = dy.var() if len(y) > 2 else 1e-4
    beta = s0
    for t in range(len(y)):
        p00 += q; p11 += q
        h0, h1 = x[t], 1.0
        e = y[t] - (h0 * s0 + h1 * s1)
        ph0 = p00 * h0 + p01 * h1
        ph1 = p01 * h0 + p11 * h1
        s = h0 * ph0 + h1 * ph1 + r
        k0, k1 = ph0 / s, ph1 / s
        beta = s0
        s0 += k0 * e; s1 += k1 * e
        # P = P - k h' P
        n00 = p00 - k0 * ph0; n01 = p01 - k0 * ph1; n11 = p11 - k1 * ph1
        p00, p01, p11 = n00, n01, n11
    return beta                                 # the prior state at the LAST bar (as the main bot)


def run_pair(a, b):
    ca = pd.read_pickle(os.path.join(HIST, f"{a}_1h.pkl"))["c"]
    cb = pd.read_pickle(os.path.join(HIST, f"{b}_1h.pkl"))["c"]
    j = pd.concat([ca, cb], axis=1, keys=["a", "b"]).dropna()
    la, lb = np.log(j["a"].values), np.log(j["b"].values)
    rows, i = [], KBARS + 50
    n = len(j)
    while i < n - 1:
        A, B = la[i - KBARS + 1:i + 1], lb[i - KBARS + 1:i + 1]
        corr = np.corrcoef(np.diff(A[-FORM:]), np.diff(B[-FORM:]))[0, 1]
        if corr < 0.75:
            i += STEP; continue
        try:
            p = coint(A[-FORM - 1:-1], B[-FORM - 1:-1])[1]
        except Exception:
            p = 1.0
        if p >= 0.10:
            i += STEP; continue
        beta = kalman_beta_last(A, B, 1e-5)
        if beta <= 0:
            i += STEP; continue
        spread = A[-FORM - 1:] - beta * B[-FORM - 1:]
        df_, loc, sc = stats.t.fit(spread[:-1])
        lo, hi = stats.t.ppf([0.10, 0.90], df_, loc, sc)
        slo, shi = stats.t.ppf([0.01, 0.99], df_, loc, sc)
        cur = spread[-1]
        if cur <= slo or cur >= shi or slo < cur < shi and lo < cur < hi:
            i += STEP; continue
        d = 1 if cur <= lo else -1                       # +1 long spread (long A, short beta B)
        stop = slo if d > 0 else shi
        exit_i, why = None, "time"
        for k in range(i + 1, min(i + 1 + MAX_HOLD, n)):
            s_k = la[k] - beta * lb[k]
            if (s_k - stop) * d <= 0:
                exit_i, why = k, "stop"; break
            if (s_k - loc) * d >= 0:
                exit_i, why = k, "target"; break
        if exit_i is None:
            exit_i = min(i + MAX_HOLD, n - 1)
        ret = d * ((la[exit_i] - la[i]) - beta * (lb[exit_i] - lb[i])) - 2 * COST * (1 + beta)
        rows.append({"pair": f"{a}/{b}", "t": j.index[i], "dir": d, "beta": beta, "coint_p": p, "why": why,
                     "hours": exit_i - i, "ret": ret})
        i = exit_i + 1
    return pd.DataFrame(rows)


def main():
    os.makedirs(OUT, exist_ok=True)
    df = pd.concat([run_pair(a, b) for a, b in PAIRS], ignore_index=True)
    df.to_csv(os.path.join(OUT, "pairs_kalman_trades.csv"), index=False)
    day = df["t"].dt.floor("D")
    m = df.groupby(day)["ret"].mean()
    t = m.mean() / (m.std(ddof=1) / np.sqrt(len(m))) if len(m) > 1 else np.nan
    half = df["t"] < df["t"].quantile(0.5)
    print(f"packages {len(df)}  mean {100 * df.ret.mean():+.3f}% (day-clustered t {t:.2f})  win {100 * (df.ret > 0).mean():.0f}%  "
          f"halves {100 * df.ret[half].mean():+.3f}% / {100 * df.ret[~half].mean():+.3f}%")
    print(df.groupby("pair").ret.agg(["count", "mean"]).assign(mean=lambda x: (100 * x["mean"]).round(3)))
    print(df.groupby("why").ret.agg(["count", "mean"]))
    pd.DataFrame([{"packages": len(df), "mean_pct": 100 * df.ret.mean(), "t": t, "win_pct": 100 * (df.ret > 0).mean(),
                   "half1_pct": 100 * df.ret[half].mean(), "half2_pct": 100 * df.ret[~half].mean()}]).round(4).to_csv(
        os.path.join(OUT, "pairs_kalman_summary.csv"), index=False)


if __name__ == "__main__":
    main()
