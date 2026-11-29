"""Replay of b101 (Hawkes cascade) on Binance 1h bars 2023+, 10 most liquid coins, decisions at
00 UTC daily as the bot. Read-only. Entry at the 00 UTC open, 5-day hold, 2 x daily ATR disaster
stop checked on 1h bars, 0.13% round trip. One position per coin. Reports mean R, day-clustered t,
win rate, both halves, longs vs shorts.
"""
import glob
import importlib.util
import os

import numpy as np
import pandas as pd

LAB = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
spec = importlib.util.spec_from_file_location("b101", os.path.join(LAB, "bots", "b101_hawkes_cascade", "bot.py"))
B = importlib.util.module_from_spec(spec); spec.loader.exec_module(B)
HIST = os.path.join(os.path.expanduser("~"), ".cryptobotslab", "replay_bn", "hist")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")
COST = 0.0013


def main():
    os.makedirs(OUT, exist_ok=True)
    cfg = B.CONFIG
    vol = []
    for p in glob.glob(os.path.join(HIST, "*_1h.pkl")):
        x = pd.read_pickle(p)
        vol.append((float((x["c"] * x["v"]).tail(24 * 90).mean()), p))
    vol.sort(reverse=True)
    rows = []
    for _, p in vol[:10]:
        coin = os.path.basename(p)[:-7]
        h = pd.read_pickle(p)
        h = h[h.index >= "2022-10-01"]
        d = h.resample("1D").agg({"h": "max", "l": "min", "c": "last"})
        tr = pd.concat([d.h - d.l, (d.h - d.c.shift()).abs(), (d.l - d.c.shift()).abs()], axis=1).max(axis=1)
        atr = tr.rolling(14).mean().shift(1)                         # known at the day's open
        c, o, hi, lo = h["c"].values, h["o"].values, h["h"].values, h["l"].values
        busy = pd.Timestamp.min
        for day in d.index[d.index >= "2023-01-01"]:
            if day <= busy:
                continue
            i = h.index.searchsorted(day)
            if i < cfg["fit_hours"] + 1 or i + cfg["hold_h"] >= len(h) or not np.isfinite(atr.get(day, np.nan)):
                continue
            side, ru, rd = B.cascade_side(c[:i], cfg)
            if not side:
                continue
            e = o[i]
            sd = cfg["atr_mult"] * atr[day]
            stop = e - side * sd
            exit_px = None
            for j in range(i, i + cfg["hold_h"]):
                if (side > 0 and lo[j] <= stop) or (side < 0 and hi[j] >= stop):
                    exit_px = stop; break
            if exit_px is None:
                exit_px = c[i + cfg["hold_h"] - 1]
            R = (side * (exit_px - e) - COST * e) / sd
            rows.append({"coin": coin, "t": day, "side": side, "R": R, "ru": ru, "rd": rd})
            busy = day + pd.Timedelta(hours=cfg["hold_h"])
        print(coin, len([r for r in rows if r["coin"] == coin]), flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "hawkes_trades.csv"), index=False)
    dm = df.groupby(df.t.dt.floor("D")).R.mean()
    t = dm.mean() / (dm.std(ddof=1) / np.sqrt(len(dm)))
    half = df.t < df.t.quantile(0.5)
    S = {"trades": len(df), "mean_R": df.R.mean(), "t": t, "win_%": 100 * (df.R > 0).mean(),
         "half1_R": df.R[half].mean(), "half2_R": df.R[~half].mean(),
         "long_R": df.R[df.side > 0].mean(), "short_R": df.R[df.side < 0].mean(), "long_n": int((df.side > 0).sum())}
    pd.DataFrame([S]).round(4).to_csv(os.path.join(OUT, "hawkes_summary.csv"), index=False)
    print({k: round(float(v), 3) for k, v in S.items()})


if __name__ == "__main__":
    main()
