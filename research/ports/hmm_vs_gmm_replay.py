"""b103 (HMM) vs b14 (Gaussian mixture): the same regime-switching allocation on BTC/ETH, refit
daily on the trailing 730 days, Binance daily 2022+. Daily book return = sum of target weights
(set at day t's close) x day t+1 returns, minus 0.065% per unit of turnover (the band is ignored).
Read-only."""
import importlib.util
import os

import numpy as np
import pandas as pd

LAB = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
HIST = os.path.join(os.path.expanduser("~"), ".cryptobotslab", "replay_bn", "hist")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")


def load(name, path):
    s = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m


def main():
    b14 = load("b14", os.path.join(LAB, "bots", "b14_regime_switching", "bot.py"))
    b103 = load("b103", os.path.join(LAB, "bots", "b103_hmm_regime", "bot.py"))
    px = pd.DataFrame({c: pd.read_pickle(os.path.join(HIST, f"{c}_1d.pkl"))["c"] for c in ("BTC", "ETH")}).dropna()
    r = np.log(px).diff()
    vol = r.rolling(20).std() * np.sqrt(365)
    days = px.index[px.index >= "2022-01-01"][:-1]
    res = {}
    for name, fn, cfg in (("GMM (b14)", b14.regime, b14.CONFIG), ("HMM (b103)", b103.regime, b103.CONFIG)):
        w_prev, rets, states = np.zeros(2), [], []
        for t in days:
            lab, post, _ = fn(px["BTC"][px.index <= t], cfg)
            st = lab if post >= cfg["min_post"] else "NEUTRAL"
            w = np.zeros(2)
            if st in ("RISK-ON", "RISK-OFF"):
                base = cfg["long_w"] if st == "RISK-ON" else -cfg["short_w"]
                w = np.array([base * min(1.0, cfg["vol_cap"] / vol.at[t, c]) for c in ("BTC", "ETH")])
            nxt = px.index[px.index.get_loc(t) + 1]
            ret = float((w * (np.exp(r.loc[nxt].values) - 1)).sum() - 0.00065 * np.abs(w - w_prev).sum())
            rets.append(ret); states.append(st); w_prev = w
        s = pd.Series(rets, index=days)
        half = s.index < s.index[len(s) // 2]
        res[name] = {"days": len(s), "ann_ret_%": 100 * 365 * s.mean(), "sharpe": s.mean() / s.std() * np.sqrt(365),
                     "maxdd_%": 100 * float(((1 + s).cumprod() / (1 + s).cumprod().cummax() - 1).min()),
                     "half1_sharpe": s[half].mean() / s[half].std() * np.sqrt(365),
                     "half2_sharpe": s[~half].mean() / s[~half].std() * np.sqrt(365),
                     "in_market_%": 100 * np.mean([x != "NEUTRAL" for x in states])}
        print(name, {k: round(v, 2) for k, v in res[name].items()}, flush=True)
    pd.DataFrame(res).T.round(3).to_csv(os.path.join(OUT, "hmm_vs_gmm_summary.csv"))


if __name__ == "__main__":
    main()
