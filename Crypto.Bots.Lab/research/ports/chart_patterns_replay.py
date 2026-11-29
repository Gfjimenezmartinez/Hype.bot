"""Replay of b98's chart-pattern rules (the main bot's chart_pattern_study) on Binance 1h bars 2022+,
40 most liquid coins, using the bot's own detector. Read-only. Per pattern: mean R net of
0.065%/side, day-clustered t, edge vs 5 random same-coin same-direction same-stop entries (the
study's baseline), both halves. 9 pattern/direction pairs -> Bonferroni 0.05/9 noted.
"""
import glob
import importlib.util
import os

import numpy as np
import pandas as pd

LAB = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
spec = importlib.util.spec_from_file_location("b98", os.path.join(LAB, "bots", "b98_chart_patterns", "bot.py"))
B = importlib.util.module_from_spec(spec); spec.loader.exec_module(B)
HIST = os.path.join(os.path.expanduser("~"), ".cryptobotslab", "replay_bn", "hist")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")
COST, HOLD, TP = 0.00065, 48, 2.0


def sim(o, h, l, c, t, side, sp):
    if t + 2 >= len(c):
        return None, None
    e = o[t + 1]
    st, tp = e * (1 - side * sp), e * (1 + side * TP * sp)
    cr = 2 * COST / sp
    end = min(t + 1 + HOLD, len(c) - 1)
    for j in range(t + 1, end + 1):
        if (side > 0 and l[j] <= st) or (side < 0 and h[j] >= st):
            return -1 - cr, j
        if (side > 0 and h[j] >= tp) or (side < 0 and l[j] <= tp):
            return TP - cr, j
    return side * (c[end] / e - 1) / sp - cr, end


def main():
    os.makedirs(OUT, exist_ok=True)
    vol = []
    for p in glob.glob(os.path.join(HIST, "*_1h.pkl")):
        x = pd.read_pickle(p)
        vol.append((float((x["c"] * x["v"]).tail(24 * 90).mean()), p))
    vol.sort(reverse=True)
    rng = np.random.default_rng(0)
    rows = []
    for _, p in vol[:40]:
        df = pd.read_pickle(p)
        o, h, l, c, v = (df[k].values.astype(float) for k in ("o", "h", "l", "c", "v"))
        ph, pl = B.pivots(h, l)
        va = pd.Series(v).rolling(720, min_periods=240).mean().values
        busy = -1
        for t in range(300, len(c) - 2):
            if t <= busy:
                continue
            for name, side, stop in B.detect_at(h, l, c, v, t, ph, pl, va):
                e = o[t + 1]
                sp = abs(e - stop) / e
                if not (0.005 <= sp <= 0.08) or (side > 0) != (stop < e):
                    continue
                R, j = sim(o, h, l, c, t, side, sp)
                if R is None:
                    continue
                busy = j
                base = [sim(o, h, l, c, int(b), side, sp)[0] for b in rng.integers(300, len(c) - HOLD - 2, 5)]
                rows.append({"coin": os.path.basename(p)[:-7], "t": df.index[t], "pattern": name, "side": side, "R": R,
                             "base_R": float(np.nanmean([x for x in base if x is not None]))})
                break
    d = pd.DataFrame(rows)
    d.to_csv(os.path.join(OUT, "chart_patterns_trades.csv"), index=False)
    out = []
    for (pat, side), x in d.groupby(["pattern", "side"]):
        dm = (x.R - x.base_R).groupby(x.t.dt.floor("D")).mean()
        rm = x.R.groupby(x.t.dt.floor("D")).mean()
        half = x.t < x.t.quantile(0.5)
        tt = lambda s: s.mean() / (s.std(ddof=1) / np.sqrt(len(s))) if len(s) > 2 and s.std() > 0 else np.nan
        out.append({"pattern": pat, "side": "LONG" if side > 0 else "SHORT", "n": len(x), "mean_R": x.R.mean(),
                    "t_R": tt(rm), "edge_vs_random": (x.R - x.base_R).mean(), "t_edge": tt(dm),
                    "R_half1": x.R[half].mean(), "R_half2": x.R[~half].mean(), "win%": 100 * (x.R > 0).mean()})
    S = pd.DataFrame(out).round(3)
    S.to_csv(os.path.join(OUT, "chart_patterns_summary.csv"), index=False)
    pd.set_option("display.width", 200)
    print(S.to_string(index=False))
    print(f"ALL: n={len(d)} mean R {d.R.mean():+.3f}, edge vs random {(d.R - d.base_R).mean():+.3f}")


if __name__ == "__main__":
    main()
