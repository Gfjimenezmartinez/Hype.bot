"""Volatility-compression breakout on 4h bars: does a range formed while a coin is unusually
QUIET (for that coin) break with more follow-through? 2026-11-29, for a crash/squeeze bot.
Read-only. Binance 1h -> 4h bars 2022+ (~/.cryptobotslab/replay_bn/hist), and Hyperliquid
(~/.cryptobotslab/replay/hist, 163 days) out of venue.

Rules, fixed before any result (4h bars, decisions on closed bars):
  quiet     realised vol of the last 30 bars (5 days) is in the bottom QUIET_PCT of that same
            statistic over the coin's previous 1,080 bars (180 days) -- quiet FOR THIS COIN.
  breakout  close above the highest high of the prior 30 bars -> LONG; below the lowest low
            -> SHORT. VB requires the quiet flag on the bar BEFORE the breakout (the range
            formed in quiet); CTRL takes every breakout (the control).
  stop      the other side of the 30-bar range, clipped to 1-15% from entry (1R).
  exit      stop (checked on bar high/low first), else move the stop to entry once +1R, else
            close after 30 bars (5 days). Entry at the next bar's open. One position per coin.
  costs     round trip 2 x (0.045% + 0.02%) on notional, in R units.
Universe: the 40 coins with the most dollar volume over the last 90 days of each venue's data.

Judged on: mean R (day-clustered t), VB minus CTRL, both halves, BTC-hedged alpha per trade
(R on side x BTC's move over the trade / stop, as firm/promotion.py), and CONVEXITY -- mean R of
trades entered when BTC then moved > 10% in the next 5 days (crash or squeeze), the payoff the
firm lacks. A bot needs VB mean R > 0 (t > 1.65) and > CTRL on Binance, the same sign on
Hyperliquid, both halves > 0, and hedged alpha > 0.

    python research/volbreak/vol_breakout.py
"""
import glob
import os

import numpy as np
import pandas as pd
import statsmodels.api as sm

HIST = {"binance": os.path.join(os.path.expanduser("~"), ".cryptobotslab", "replay_bn", "hist"),
        "hyperliquid": os.path.join(os.path.expanduser("~"), ".cryptobotslab", "replay", "hist")}
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")
N_RANGE, N_VOL, N_HIST, QUIET_PCT, HOLD = 30, 30, 1080, 0.10, 30
STOP_BAND = (0.01, 0.15)
COST = 2 * (0.00045 + 0.0002)
N_COINS = 40


def bars4h(p):
    h = pd.read_pickle(p)
    return h.resample("4h").agg({"o": "first", "h": "max", "l": "min", "c": "last", "v": "sum"}).dropna()


def quiet_flag(c, n_vol=N_VOL, n_hist=N_HIST, pct=QUIET_PCT):
    r = np.log(c).diff()
    rv = r.rolling(n_vol).std()
    # percentile of today's rv within the previous n_hist values (causal)
    rank = rv.rolling(n_hist, min_periods=n_hist // 2).apply(lambda x: (x[:-1] < x[-1]).mean(), raw=True)
    return rank <= pct


def signals(d, n_range=N_RANGE):
    hi = d["h"].shift(1).rolling(n_range).max()
    lo = d["l"].shift(1).rolling(n_range).min()
    side = np.where(d["c"] > hi, 1, np.where(d["c"] < lo, -1, 0))
    return pd.Series(side, d.index), hi, lo


def walk(d, i, side, stop_pct):
    """Enter at bar i+1 open; returns (R, exit_index)."""
    o, h, l, c = d["o"].values, d["h"].values, d["l"].values, d["c"].values
    if i + 1 >= len(d):
        return None, None
    e = o[i + 1]
    stop = e * (1 - side * stop_pct)
    risk = e * stop_pct
    for j in range(i + 1, min(i + 1 + HOLD, len(d))):
        adv = l[j] if side > 0 else h[j]
        if (adv - stop) * side <= 0:
            x = o[j] if (o[j] - stop) * side < 0 else stop
            return (side * (x - e) - COST * e) / risk, j
        fav = h[j] if side > 0 else l[j]
        if side * (fav - e) >= risk and (stop - e) * side < 0:
            stop = e                                         # break-even once +1R
    j = min(i + HOLD, len(d) - 1)
    return (side * (c[j] - e) - COST * e) / risk, j


def run(venue):
    root = HIST[venue]
    files = [p for p in glob.glob(os.path.join(root, "*_1h.pkl")) if not os.path.basename(p).startswith("BTCUSDC")]
    vol = []
    for p in files:
        x = pd.read_pickle(p)
        vol.append((float((x["c"] * x["v"]).tail(24 * 90).mean()), p))
    vol.sort(reverse=True)
    btc = bars4h(os.path.join(root, "BTC_1h.pkl"))["c"]
    rows = []
    for _, p in vol[:N_COINS]:
        coin = os.path.basename(p)[:-7]
        d = bars4h(p)
        if len(d) < N_HIST // 2 + N_RANGE + 5:
            continue
        side, hi, lo = signals(d)
        q = quiet_flag(d["c"]).shift(1).fillna(False).astype(bool)
        for variant, mask in (("CTRL", side != 0), ("VB", (side != 0) & q)):
            busy_until = -1
            for i in np.where(mask.values)[0]:
                if i <= busy_until or i < N_HIST // 2:
                    continue
                s = int(side.iloc[i])
                e_px = d["c"].iloc[i]
                level = lo.iloc[i] if s > 0 else hi.iloc[i]
                sp = float(np.clip(abs(e_px / level - 1), *STOP_BAND))
                R, j = walk(d, i, s, sp)
                if R is None:
                    continue
                busy_until = j
                t0, t1 = d.index[i + 1], d.index[j]
                b0, b1 = btc.asof(t0), btc.asof(t1)
                b5 = btc.asof(t0 + pd.Timedelta(days=5))
                rows.append({"venue": venue, "variant": variant, "coin": coin, "side": s, "t": t0, "R": R,
                             "stop%": 100 * sp, "btc_r": s * (b1 / b0 - 1) / sp, "btc_5d": b5 / b0 - 1})
    return pd.DataFrame(rows)


def summarise(df):
    out = []
    for (venue, v), x in df.groupby(["venue", "variant"]):
        x = x.dropna(subset=["R"])
        day = x["t"].dt.floor("D").factorize()[0]
        m = sm.OLS(x["R"], np.ones(len(x))).fit(cov_type="cluster", cov_kwds={"groups": day})
        xx = x.dropna(subset=["btc_r"])
        a = sm.OLS(xx["R"], sm.add_constant(xx[["btc_r"]])).fit(
            cov_type="cluster", cov_kwds={"groups": xx["t"].dt.floor("D").factorize()[0]})
        half = x["t"] < x["t"].quantile(0.5)
        big = x["btc_5d"].abs() > 0.10
        out.append({"venue": venue, "variant": v, "trades": len(x), "long%": round(100 * (x.side > 0).mean(), 1),
                    "med_stop%": round(x["stop%"].median(), 2), "mean_R": round(x.R.mean(), 3),
                    "t": round(float(m.tvalues.iloc[0]), 2), "R_half1": round(x.R[half].mean(), 3),
                    "R_half2": round(x.R[~half].mean(), 3), "alpha_R": round(float(a.params["const"]), 3),
                    "alpha_t": round(float(a.tvalues["const"]), 2), "win%": round(100 * (x.R > 0).mean(), 1),
                    "R_when_BTC_moves>10%": round(x.R[big].mean(), 3), "n_big": int(big.sum()),
                    "R_other": round(x.R[~big].mean(), 3)})
    return pd.DataFrame(out)


def main():
    os.makedirs(OUT, exist_ok=True)
    df = pd.concat([run(v) for v in HIST], ignore_index=True)
    df.to_csv(os.path.join(OUT, "vol_breakout_trades.csv"), index=False)
    S = summarise(df)
    S.to_csv(os.path.join(OUT, "vol_breakout_summary.csv"), index=False)
    pd.set_option("display.width", 250)
    print(S.to_string(index=False))
    for venue, x in df.groupby("venue"):
        v, c = x[x.variant == "VB"], x[x.variant == "CTRL"]
        dv = v.groupby(v.t.dt.floor("D")).R.mean()
        dc = c.groupby(c.t.dt.floor("D")).R.mean()
        diff = v.R.mean() - c.R.mean()
        se = np.sqrt(dv.var() / len(dv) + dc.var() / len(dc))
        print(f"{venue}: VB - CTRL = {diff:+.3f}R (approx t {diff / se:.2f}, day-clustered)")


if __name__ == "__main__":
    main()
