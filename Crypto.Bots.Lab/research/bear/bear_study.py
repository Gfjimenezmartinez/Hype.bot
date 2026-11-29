"""What earns in a BEAR market, beyond BTC falling? (2026-11-29, firm_map: the alpha book makes
+7.5%/yr, t 0.46, on bear days vs +28% in chop.) Read-only.

BEAR day: BTC's close is > 10% below its close 30 days earlier (known at that close).
Rules, fixed before any result; signals on a coin's daily close t, entry at the next open,
stop 1.5 x ATR(14) (clipped 2-25%), time stop 5 days, no target; exits walked on 1h bars with
the lab's fees and slippage (research/evt/evt_stops.walk); funding not booked; one position per
coin per rule at a time. Universe: the 40 coins with the most dollar volume (last 90 days).
  RALLY_FADE     3-day return >= +8% while the close is below the 50-day average -> SHORT
                 (sell the relief rally in a downtrend)
  BREAKDOWN      close below the prior 10 days' lowest low -> SHORT (bear continuation)
  SQUEEZE_LONG   mean funding over the prior 3 days <= -0.01% per 8h (shorts paying to stay
                 short) -> LONG (the crowded short gets squeezed)
Each rule runs on BEAR days (the test) and on all other days (the contrast).

The test statistic is BTC-HEDGED alpha per trade (R regressed on side x BTC's move over the
trade / stop, day-clustered), because a short in a bear market makes money from BTC alone.
One-sided p from its t; Benjamini-Hochberg over the 3 bear tests. A bot needs: q < 0.10, mean
R > 0, hedged alpha > 0 in both halves of the bear days, and the same sign on Hyperliquid
(if it has >= 20 bear trades there).

    python research/bear/bear_study.py
"""
import glob
import os
import sys

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
LAB = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(LAB, "research", "evt"))
import evt_stops as E  # noqa: E402

HIST = {"binance": os.path.join(os.path.expanduser("~"), ".cryptobotslab", "replay_bn", "hist"),
        "hyperliquid": os.path.join(os.path.expanduser("~"), ".cryptobotslab", "replay", "hist")}
OUT = os.path.join(HERE, "out")
BEAR_TH, ATR_N, ATR_K, STOP_BAND, HOLD_H, N_COINS = -0.10, 14, 1.5, (0.02, 0.25), 120, 40
RULES = ["RALLY_FADE", "BREAKDOWN", "SQUEEZE_LONG"]


def funding_8h(path, venue):
    """Daily series: mean funding per 8h over each UTC day."""
    if not os.path.exists(path):
        return None
    f = pd.read_pickle(path)
    t = pd.to_datetime(f["t_ms"], unit="ms")
    rate = f["rate"].astype(float) * (8.0 if venue == "hyperliquid" else 1.0)   # HL pays hourly
    return pd.Series(rate.values, t).resample("1D").mean()


def signals(d, fund):
    c, h, l = d["c"], d["h"], d["l"]
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    atr = tr.rolling(ATR_N).mean()
    s = {"RALLY_FADE": ((c / c.shift(3) - 1 >= 0.08) & (c < c.rolling(50).mean())).map({True: -1, False: 0}),
         "BREAKDOWN": (c < l.shift(1).rolling(10).min()).map({True: -1, False: 0})}
    if fund is not None:
        f3 = fund.reindex(d.index).rolling(3, min_periods=2).mean()
        s["SQUEEZE_LONG"] = (f3 <= -0.0001).map({True: 1, False: 0})
    else:
        s["SQUEEZE_LONG"] = pd.Series(0, d.index)
    return s, (ATR_K * atr / c).clip(*STOP_BAND)


def run(venue):
    root = HIST[venue]
    btc_d = pd.read_pickle(os.path.join(root, "BTC_1d.pkl"))
    btc_c = btc_d["c"]
    bear = (btc_c / btc_c.shift(30) - 1) < BEAR_TH
    btc_h = pd.read_pickle(os.path.join(root, "BTC_1h.pkl"))["c"]
    vol = []
    for p in glob.glob(os.path.join(root, "*_1d.pkl")):
        coin = os.path.basename(p)[:-7]
        if not os.path.exists(os.path.join(root, f"{coin}_1h.pkl")):
            continue
        x = pd.read_pickle(p)
        vol.append((float((x["c"] * x["v"]).tail(90).mean()), coin))
    vol.sort(reverse=True)
    rows = []
    for _, coin in vol[:N_COINS]:
        d = pd.read_pickle(os.path.join(root, f"{coin}_1d.pkl"))
        h1 = pd.read_pickle(os.path.join(root, f"{coin}_1h.pkl"))
        sig, stop_pct = signals(d, funding_8h(os.path.join(root, f"{coin}_funding.pkl"), venue))
        for rule in RULES:
            busy = pd.Timestamp.min
            s = sig[rule]
            for t in s.index[s != 0]:
                entry_t = t + pd.Timedelta(days=1)                 # daily bar t closes at t+1 00:00
                if entry_t <= busy or entry_t not in h1.index or stop_pct.get(t) != stop_pct.get(t):
                    continue
                side, sp = int(s[t]), float(stop_pct[t])
                px = float(h1.loc[entry_t, "o"])
                R = E.walk(h1, side, entry_t, px, px * (1 - side * sp), None, HOLD_H)
                if R is None:
                    continue
                busy = entry_t + pd.Timedelta(hours=HOLD_H)
                b0, b1 = btc_h.asof(entry_t), btc_h.asof(entry_t + pd.Timedelta(hours=HOLD_H))
                rows.append({"venue": venue, "rule": rule, "coin": coin, "side": side, "t": entry_t, "R": R,
                             "stop%": 100 * sp, "bear": bool(bear.get(t, False)),
                             "btc_r": side * (b1 / b0 - 1) / sp})
    return pd.DataFrame(rows)


def alpha(x):
    x = x.dropna(subset=["R", "btc_r"])
    if len(x) < 15:
        return np.nan, np.nan
    m = sm.OLS(x["R"], sm.add_constant(x[["btc_r"]])).fit(
        cov_type="cluster", cov_kwds={"groups": x["t"].dt.floor("D").factorize()[0]})
    return float(m.params["const"]), float(m.tvalues["const"])


def summarise(df):
    out = []
    for (venue, rule, bear), x in df.groupby(["venue", "rule", "bear"]):
        a, at = alpha(x)
        half = x["t"] < x["t"].quantile(0.5)
        a1, _ = alpha(x[half])
        a2, _ = alpha(x[~half])
        out.append({"venue": venue, "rule": rule, "regime": "BEAR" if bear else "other", "trades": len(x),
                    "mean_R": round(x.R.mean(), 3), "win%": round(100 * (x.R > 0).mean(), 1),
                    "med_stop%": round(x["stop%"].median(), 1), "alpha_R": round(a, 3), "alpha_t": round(at, 2),
                    "alpha_half1": round(a1, 3), "alpha_half2": round(a2, 3),
                    "p_one_sided": float(stats.norm.sf(at)) if at == at else np.nan})
    S = pd.DataFrame(out)
    m = (S.venue == "binance") & (S.regime == "BEAR")
    from statsmodels.stats.multitest import multipletests
    S.loc[m, "q"] = multipletests(S.loc[m, "p_one_sided"].fillna(1).values, method="fdr_bh")[1]
    return S


def main():
    os.makedirs(OUT, exist_ok=True)
    df = pd.concat([run(v) for v in HIST], ignore_index=True)
    df.to_csv(os.path.join(OUT, "bear_trades.csv"), index=False)
    S = summarise(df)
    S.round(4).to_csv(os.path.join(OUT, "bear_summary.csv"), index=False)
    pd.set_option("display.width", 250)
    print(S.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
