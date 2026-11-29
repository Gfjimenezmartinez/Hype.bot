"""Walk-forward replay of b99 (confidence-gated logistic direction model) on Binance daily bars,
20 most liquid coins, 2021+ (the model needs >= 365 rows first). Read-only.

Each month, per coin: b99.train() on all days BEFORE the month (70/30 split, CV threshold,
permutation gate) -> FLAT or a model; trade every day of that month when confident: next day's
close-to-close return x side, net of 0.13% round trip (the 2xATR disaster stop is ignored; a
daily close-to-close move rarely reaches it). Reports trades, mean return, day-clustered t,
hit rate, share of coin-months that passed the gate, and both halves.
"""
import glob
import importlib.util
import os

import numpy as np
import pandas as pd

LAB = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
spec = importlib.util.spec_from_file_location("b99", os.path.join(LAB, "bots", "b99_ml_direction", "bot.py"))
B = importlib.util.module_from_spec(spec); spec.loader.exec_module(B)
HIST = os.path.join(os.path.expanduser("~"), ".cryptobotslab", "replay_bn", "hist")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")
COST = 0.0013


def main():
    os.makedirs(OUT, exist_ok=True)
    vol = []
    for p in glob.glob(os.path.join(HIST, "*_1d.pkl")):
        x = pd.read_pickle(p)
        vol.append((float((x["c"] * x["v"]).tail(90).mean()), p))
    vol.sort(reverse=True)
    cfg = dict(B.CONFIG, perm_n=1000)
    rows, gates = [], []
    for _, p in vol[:20]:
        coin = os.path.basename(p)[:-7]
        d = pd.read_pickle(p)
        X, y = B.features(d)
        r_next = np.log(d["c"]).diff().shift(-1).reindex(X.index)
        months = pd.period_range(X.index[0].to_period("M") + 13, X.index[-1].to_period("M"), freq="M")
        rng = np.random.default_rng(42)
        for mth in months:
            start = mth.to_timestamp()
            past = X.index < start
            res = B.train(X[past].iloc[:-1], y[past].iloc[:-1], cfg, rng)
            gates.append({"coin": coin, "month": str(mth), "trades": res is not None})
            if res is None:
                continue
            m, t = res
            cur = (X.index >= start) & (X.index < (mth + 1).to_timestamp())
            if not cur.any():
                continue
            pu = B._p_up(m, X[cur])
            side = np.where(pu >= t, 1, np.where(pu <= 1 - t, -1, 0))
            for ts, s, rn, pp in zip(X.index[cur], side, r_next[cur].values, pu):
                if s and np.isfinite(rn):
                    rows.append({"coin": coin, "t": ts, "side": int(s), "p_up": pp, "ret": s * rn - COST})
        print(coin, "done", flush=True)
    d = pd.DataFrame(rows)
    g = pd.DataFrame(gates)
    d.to_csv(os.path.join(OUT, "ml_direction_trades.csv"), index=False)
    dm = d.groupby(d.t.dt.floor("D")).ret.mean()
    t = dm.mean() / (dm.std(ddof=1) / np.sqrt(len(dm)))
    half = d.t < d.t.quantile(0.5)
    S = {"trades": len(d), "coin_months_trading_%": 100 * g.trades.mean(), "mean_ret_%": 100 * d.ret.mean(),
         "t_day_clustered": t, "hit_%": 100 * (d.ret > 0).mean(),
         "half1_%": 100 * d.ret[half].mean(), "half2_%": 100 * d.ret[~half].mean(),
         "long_%": 100 * (d.side > 0).mean()}
    pd.DataFrame([S]).round(4).to_csv(os.path.join(OUT, "ml_direction_summary.csv"), index=False)
    print({k: round(v, 3) for k, v in S.items()})
    print(d.groupby("coin").ret.agg(["count", "mean"]).assign(mean=lambda x: (100 * x["mean"]).round(3)).to_string())


if __name__ == "__main__":
    main()
