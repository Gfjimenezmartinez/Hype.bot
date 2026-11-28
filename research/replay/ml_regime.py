"""ml_variants.py with slow REGIME features added from daily bars closed before each signal:
BTC distance from its 200d mean, BTC 30d/90d return, the coin's 30d return and distance from
its 200d mean. Tests whether the fat-tailed bots' winners are predictable from the regime.
  python research/replay/ml_regime.py <run_dir> <hist_dir> bot [bot ...]"""
import os, sys
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from ml_walkforward import graded
from ml_variants import run

def daily(hist, coin, cache={}):
    if coin not in cache:
        p = os.path.join(hist, f"{coin}_1d.pkl")
        cache[coin] = pd.read_pickle(p)["c"] if os.path.exists(p) else None
    return cache[coin]

def regime(c, t):
    s = c[c.index + pd.Timedelta("1D") <= t]            # closed daily bars only
    if len(s) < 200: return dict(dist200=np.nan, r30=np.nan, r90=np.nan)
    x = s.iloc[-1]
    return dict(dist200=x / s.iloc[-200:].mean() - 1, r30=x / s.iloc[-31] - 1, r90=x / s.iloc[-91] - 1)


if __name__ == "__main__":
    run_dir, hist = sys.argv[1], sys.argv[2]
    for b in sys.argv[3:]:
        d = os.path.join(run_dir, b); df = graded(d)
        sig = pd.read_csv(os.path.join(d, "signals.csv"), parse_dates=["time"])
        coin_at = sig.drop_duplicates("time").set_index("time")["coin"]
        btc = daily(hist, "BTC"); extra = []
        for t, side in zip(df["time"], df["side"]):
            g = regime(btc, t); c = daily(hist, coin_at.get(t)) if t in coin_at.index else None
            k = regime(c, t) if c is not None else dict(dist200=np.nan, r30=np.nan, r90=np.nan)
            extra.append({"btc_dist200": g["dist200"], "btc_r30": g["r30"], "btc_r90": g["r90"],
                          "side_btc_dist200": side * g["dist200"], "side_coin_r30": side * k["r30"],
                          "side_coin_dist200": side * k["dist200"]})
        df = pd.concat([df, pd.DataFrame(extra, index=df.index)], axis=1)
        top = df["R"].sort_values(ascending=False); n = max(1, len(top) // 10)
        print(f"\n{b}: top 10% of trades = {top.iloc[:n].sum() / df['R'].sum() * 100:.0f}% of total R; "
              f"without them mean R {top.iloc[n:].mean():+.3f}")
        t, n = run(df); print(f"{b} + regime features ({n} OOS trades)"); print(t.to_string(index=False), flush=True)
