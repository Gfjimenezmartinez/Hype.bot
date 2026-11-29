"""Implied-vol timing on BTC and ETH (port of the main bot's factor_study 'timing' test), 2026-11-29.
Read-only. Deribit DVOL (30-day implied vol index, public API) vs realised vol.

Signal at each daily close: spread = DVOL - RV30 (RV30 = sqrt(365 x mean of the last 30 squared
daily log returns)). Its tercile is taken against the previous 365 days only (causal).
Rule, written before looking: the SIGN is chosen on the first half of the sample (top tercile
long and bottom short, or the reverse, whichever made money there) and judged on the second half.
Position: long/short the coin for 7 days from the next day's open, re-checked weekly (Mondays),
flat in the middle tercile. Cost 0.13% per round trip. Reports per-trade mean, NW-style t on
non-overlapping weekly trades, both halves, and the main bot's original statistic (top minus
bottom tercile next-7d return).
"""
import os
import time

import numpy as np
import pandas as pd
import requests

HIST = os.path.join(os.path.expanduser("~"), ".cryptobotslab", "replay_bn", "hist")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")
URL = "https://www.deribit.com/api/v2/public/get_volatility_index_data"
COST = 0.0013


def dvol(currency):
    end, out = int(time.time() * 1000), []
    start = end - 2200 * 86400_000
    while end:
        r = requests.get(URL, params={"currency": currency, "start_timestamp": start, "end_timestamp": end,
                                      "resolution": "1D"}, timeout=30, headers={"User-Agent": "research-client"})
        r.raise_for_status()
        res = r.json()["result"]
        out += res["data"]
        end = res.get("continuation")
        time.sleep(0.3)
    s = pd.DataFrame(out).drop_duplicates(0).set_index(0)[4].sort_index() / 100
    s.index = pd.to_datetime(s.index, unit="ms").floor("D")
    return s


def signal_frame(close, iv):
    r = np.log(close).diff()
    rv30 = np.sqrt((r ** 2).rolling(30).mean() * 365)
    sp = (iv.reindex(close.index) - rv30)
    lo = sp.rolling(365, min_periods=180).quantile(1 / 3).shift(1)
    hi = sp.rolling(365, min_periods=180).quantile(2 / 3).shift(1)
    terc = np.where(sp >= hi, 1, np.where(sp <= lo, -1, 0))
    return pd.DataFrame({"c": close, "o": None, "spread": sp, "terc": terc}, index=close.index)


def main():
    os.makedirs(OUT, exist_ok=True)
    rows = []
    for coin in ("BTC", "ETH"):
        d = pd.read_pickle(os.path.join(HIST, f"{coin}_1d.pkl"))
        iv = dvol(coin)
        iv.to_csv(os.path.join(OUT, f"dvol_{coin}.csv"))
        f = signal_frame(d["c"], iv).dropna(subset=["spread"])
        f = f[f.index >= iv.index[0] + pd.Timedelta(days=200)]
        for t in f.index[f.index.weekday == 0]:            # Monday's close decides the next week
            i = d.index.get_loc(t)
            if i + 8 >= len(d) or f.at[t, "terc"] == 0:
                continue
            ret = d["o"].iloc[i + 8] / d["o"].iloc[i + 1] - 1
            rows.append({"coin": coin, "t": t, "terc": int(f.at[t, "terc"]), "ret7": ret})
    df = pd.DataFrame(rows).sort_values("t")
    mid = df.t.quantile(0.5)
    first, second = df[df.t < mid], df[df.t >= mid]
    sign = 1 if (first.terc * first.ret7).mean() > 0 else -1          # chosen on the first half only
    df["pnl"] = sign * df.terc * df.ret7 - COST
    out = {}
    for name, x in (("first_half (sign chosen)", df[df.t < mid]), ("second_half (judged)", df[df.t >= mid]), ("all", df)):
        tstat = x.pnl.mean() / (x.pnl.std(ddof=1) / np.sqrt(len(x)))
        out[name] = {"trades": len(x), "mean_%": round(100 * x.pnl.mean(), 3), "t": round(tstat, 2),
                     "win_%": round(100 * (x.pnl > 0).mean(), 1)}
    orig = {c: round(100 * (x[x.terc == 1].ret7.mean() - x[x.terc == -1].ret7.mean()), 2) for c, x in df.groupby("coin")}
    print("sign:", "LONG when IV-RV is HIGH" if sign > 0 else "LONG when IV-RV is LOW")
    print(pd.DataFrame(out).T.to_string())
    print("main bot's statistic (top minus bottom tercile next-7d return, %):", orig)
    pd.DataFrame(out).T.assign(sign=sign).to_csv(os.path.join(OUT, "iv_timing_summary.csv"))


if __name__ == "__main__":
    main()
