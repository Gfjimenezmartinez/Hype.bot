"""b102 vs b73 vs every breakout: the 30-bar 4h breakout (research/volbreak/vol_breakout.py) with
b102's GARCH quiet test. Binance 4h bars 2022+, 40 coins. GARCH is fitted only at breakout bars
(on the closes before the breakout bar), exactly as the bot does. Read-only."""
import importlib.util
import os
import sys

import numpy as np
import pandas as pd

LAB = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(LAB, "research", "volbreak"))
import vol_breakout as V  # noqa: E402
spec = importlib.util.spec_from_file_location("b102", os.path.join(LAB, "bots", "b102_garch_quiet_breakout", "bot.py"))
B = importlib.util.module_from_spec(spec); spec.loader.exec_module(B)
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")


def main():
    import glob
    root = V.HIST["binance"]
    vol = []
    for p in glob.glob(os.path.join(root, "*_1h.pkl")):
        x = pd.read_pickle(p)
        vol.append((float((x["c"] * x["v"]).tail(24 * 90).mean()), p))
    vol.sort(reverse=True)
    rows = []
    for _, p in vol[:V.N_COINS]:
        d = V.bars4h(p)
        if len(d) < V.N_HIST // 2 + V.N_RANGE + 5:
            continue
        side, hi, lo = V.signals(d)
        q73 = V.quiet_flag(d["c"]).shift(1).astype("boolean").fillna(False).astype(bool)
        busy = {"CTRL": -1, "VB": -1, "GARCH": -1}
        for i in np.where(side.values != 0)[0]:
            if i < V.N_HIST // 2:
                continue
            s = int(side.iloc[i])
            e_px = d["c"].iloc[i]
            level = lo.iloc[i] if s > 0 else hi.iloc[i]
            sp = float(np.clip(abs(e_px / level - 1), *V.STOP_BAND))
            rank = B.garch_rank(d["c"].values[:i], 1000, 180)
            for var, ok in (("CTRL", True), ("VB", bool(q73.iloc[i])), ("GARCH", rank is not None and rank <= 0.10)):
                if not ok or i <= busy[var]:
                    continue
                R, j = V.walk(d, i, s, sp)
                if R is None:
                    continue
                busy[var] = j
                rows.append({"variant": var, "coin": os.path.basename(p)[:-7], "t": d.index[i + 1], "side": s, "R": R})
        print(os.path.basename(p), flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "garch_quiet_trades.csv"), index=False)
    out = []
    for v, x in df.groupby("variant"):
        dm = x.groupby(x.t.dt.floor("D")).R.mean()
        half = x.t < x.t.quantile(0.5)
        out.append({"variant": v, "trades": len(x), "mean_R": x.R.mean(), "t": dm.mean() / (dm.std(ddof=1) / np.sqrt(len(dm))),
                    "half1": x.R[half].mean(), "half2": x.R[~half].mean(), "win%": 100 * (x.R > 0).mean()})
    S = pd.DataFrame(out).round(3)
    S.to_csv(os.path.join(OUT, "garch_quiet_summary.csv"), index=False)
    print(S.to_string(index=False))


if __name__ == "__main__":
    main()
