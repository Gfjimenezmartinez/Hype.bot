"""Robustness for pyramid.py: is adding to winners better than just trading bigger, does it
survive without the single best trade, and what drives b1's clear winners (direction, entry
volatility, clustering in time)?
  python research/replay/pyramid_robust.py <run_dir> <hist_dir> [bot]"""
import json, os, sys
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from pyramid import load, bars, addon

def curve(tr, col):
    s = tr.sort_values("exit_time")[col].cumsum()
    return s.iloc[-1], (s - s.cummax()).min()

def main(run_dir, hist, bot="b1_trend_donchian"):
    tr = load(run_dir, bot)
    T0, D0 = curve(tr, "r_multiple")
    top = tr.r_multiple.idxmax()
    print(f"base: total {T0:+.0f}R, worst drawdown {D0:+.1f}R, return/drawdown {T0 / -D0:.2f}  "
          f"(biggest trade: {tr.coin[top]} {tr.entry_time[top].date()} {tr.r_multiple[top]:+.1f}R)")
    tr_x = tr.drop(top); Tx, Dx = curve(tr_x, "r_multiple")
    print(f"base without it: total {Tx:+.0f}R, drawdown {Dx:+.1f}R, ratio {Tx / -Dx:.2f}\n")
    rows = []
    for N in (3, 5, 7, 10):
        for thr in (0.5, 1.0, 1.5, 2.0):
            add = pd.Series(0.0, index=tr.index)
            for i, t in tr.iterrows():
                a = addon(t, bars(hist, t.coin), N, thr)
                if a and a[1] is not None:
                    add[i] = a[1]
            tr["R2"] = tr.r_multiple + add
            T, D = curve(tr, "R2"); Tn, Dn = curve(tr.drop(top), "R2")
            rows.append({"day": N, "thr": thr, "total": round(T), "drawdown": round(D, 1), "ratio": round(T / -D, 2),
                         "base_ratio": round(T0 / -D0, 2), "add_R_from_top_trade": round(add[top], 1),
                         "ratio_without_top": round(Tn / -Dn, 2), "base_ratio_without_top": round(Tx / -Dx, 2)})
    g = pd.DataFrame(rows); print(g.to_string(index=False))
    print(f"\ncells with a better return/drawdown than the base: {(g.ratio > g.base_ratio).sum()}/{len(g)}; "
          f"without the top trade: {(g.ratio_without_top > g.base_ratio_without_top).sum()}/{len(g)}")
    # what drives the winners
    w = tr.r_multiple >= 3
    print("\nby direction:")
    print(tr.groupby("direction").r_multiple.agg(trades="size", mean_R="mean", total_R="sum", winners=lambda s: (s >= 3).sum()).round(3).to_string())
    print("\nby year and direction (total R):")
    print(tr.pivot_table(index=tr.entry_time.dt.year, columns="direction", values="r_multiple", aggfunc="sum").round(0).to_string())
    meta = pd.DataFrame([json.loads(m) if isinstance(m, str) else {} for m in tr.meta], index=tr.index)
    tr["atr_pct"] = pd.to_numeric(meta.get("atr_pct"), errors="coerce")
    q = pd.qcut(tr.atr_pct, 5, labels=["Q1 calmest", "Q2", "Q3", "Q4", "Q5 wildest"])
    print("\nby entry volatility (ATR % of price, quintiles):")
    print(tr.groupby(q, observed=True).agg(atr_pct=("atr_pct", "median"), trades=("r_multiple", "size"), mean_R=("r_multiple", "mean"),
          total_R=("r_multiple", "sum"), winners=("r_multiple", lambda s: (s >= 3).sum())).round(3).to_string())
    # clustering: winners entered within 30 days of each other count as one episode
    e = tr[w].sort_values("entry_time").entry_time
    episodes = (e.diff() > pd.Timedelta(days=30)).cumsum()
    ep = tr[w].sort_values("entry_time").groupby(episodes.values).agg(start=("entry_time", "min"), n=("coin", "size"),
          R=("r_multiple", "sum"), coins=("coin", lambda s: ",".join(s)))
    ep["start"] = ep.start.dt.date
    print(f"\nthe {w.sum()} winners fall into {len(ep)} episodes (entries within 30 days of each other):")
    print(ep.round(1).to_string(index=False))

if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], *(sys.argv[3:4]))
