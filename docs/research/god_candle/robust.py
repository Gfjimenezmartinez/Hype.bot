"""Stress-test the daily-long ride result: later entry, 2x slippage, 1h sub-bars, by year, by coin."""
import io, os, contextlib
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(HERE, "analyze.py"), encoding="utf-8").read()
src = src.split("rows, allt = [], {}")[0]
g = {"__file__": os.path.join(HERE, "analyze.py")}
with contextlib.redirect_stdout(io.StringIO()):
    exec(src, g)
sim, stats, ASSETS = g["simulate"], g["stats"], g["ASSETS"]

rows = []
for label, mode, sm, sub in [("base (4h sub, fill at level)", "level", 1, "4h"),
                             ("fill at trigger-bar CLOSE", "close", 1, "4h"),
                             ("2x slippage", "level", 2, "4h"),
                             ("close fill + 2x slippage", "close", 2, "4h"),
                             ("1h sub-bars (~209d only)", "level", 1, "1h"),
                             ("1h sub-bars, close fill", "close", 1, "1h")]:
    g["ENTRY_MODE"], g["SLIP_MULT"] = mode, sm
    for m in (1.5, 2.0, 2.5):
        tr = []
        for c in ASSETS:
            tr += sim(c, "1d", sub, m, 1, "trail")
        df = pd.DataFrame(tr)
        s = stats(df)
        rows.append({"test": label, "m": m, **{k: s[k] for k in ("n", "win%", "avgR", "t", "medR", "totR", "top5R", "avg%", "1st_half", "2nd_half")}})
        if label.startswith("base") and m == 2.0:
            base = df
print(pd.DataFrame(rows).to_string(index=False))

base = base.assign(dt=pd.to_datetime(base.t, unit="ms"))
print("\nbase m=2.0 by half-year:")
print(base.groupby(base.dt.dt.to_period("Q").astype(str).str[:4] + np.where(base.dt.dt.month <= 6, "H1", "H2")).R.agg(["count", "mean", "sum"]).round(2).to_string())
print("\nbase m=2.0, without the top 5 winners: avgR",
      round(base.R.sort_values().iloc[:-5].mean(), 3))
print("\nexit reasons:", base.why.value_counts().to_dict())
print("hold (days) median:", "n/a (trail)")
print("\nlast 15 trades:")
print(base.sort_values("t").tail(15)[["coin", "dt", "R", "ret"]].round(3).to_string(index=False))
