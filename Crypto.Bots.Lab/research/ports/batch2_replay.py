"""Replays for b120-b123 on Binance history (2026-11-29), each using the bot's own functions. Read-only.

  b120 risk parity    weekly ERC weights (Mondays), daily book return net of 0.065% x turnover;
                      vs equal weight (1x) and BTC buy-and-hold. PAXG joins once it has 180 days.
  b121 squeeze combo  1h bars, 34 coins, Binance 8h funding spread over its hours; COMP+CROWD only.
  b122 S/R bounce     daily bars, 40 coins; entry next open; stop/target/10d on daily bars.
  b123 SPRT trend     1h bars, 20 coins; detect_last() every hour; entry next open, 2xATR stop, 24h.
Costs 0.065% per side. Results per trade in R (b121-b123), day-clustered t, both halves.
    python research/ports/batch2_replay.py [b120|b121|b122|b123 ...]
"""
import glob
import importlib.util
import os
import sys

import numpy as np
import pandas as pd

LAB = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
HIST = os.path.join(os.path.expanduser("~"), ".cryptobotslab", "replay_bn", "hist")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")
SIDE_COST = 0.00065


def bot(name):
    s = importlib.util.spec_from_file_location(name, os.path.join(LAB, "bots", name, "bot.py"))
    m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m


def top(n, kind="1h"):
    vol = []
    for p in glob.glob(os.path.join(HIST, f"*_{kind}.pkl")):
        x = pd.read_pickle(p)
        vol.append((float((x["c"] * x["v"]).tail(90 if kind == "1d" else 24 * 90).mean()), os.path.basename(p)[:-len(kind) - 5]))
    vol.sort(reverse=True)
    return [c for _, c in vol[:n]]


def summarise(name, df):
    if df.empty:
        print(name, "no trades"); return {}
    dm = df.groupby(df.t.dt.floor("D")).R.mean()
    t = dm.mean() / (dm.std(ddof=1) / np.sqrt(len(dm))) if len(dm) > 2 else np.nan
    half = df.t < df.t.quantile(0.5)
    S = {"bot": name, "trades": len(df), "mean_R": df.R.mean(), "t": t, "win_%": 100 * (df.R > 0).mean(),
         "half1_R": df.R[half].mean(), "half2_R": df.R[~half].mean(),
         "long_R": df.R[df.side > 0].mean(), "short_R": df.R[df.side < 0].mean()}
    print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in S.items()}, flush=True)
    df.to_csv(os.path.join(OUT, f"{name}_trades.csv"), index=False)
    return S


def walk(o, h, l, c, i, side, stop, target, hold):
    """Enter at bar i's open; stop first, then target, else close at the time limit. Returns (R, exit)."""
    e = o[i]
    risk = abs(e - stop)
    if risk <= 0:
        return None, None
    for j in range(i, min(i + hold, len(c))):
        if (side > 0 and l[j] <= stop) or (side < 0 and h[j] >= stop):
            x = o[j] if (o[j] - stop) * side < 0 else stop
            return (side * (x - e) - SIDE_COST * (e + x)) / risk, j
        if target is not None and ((side > 0 and h[j] >= target) or (side < 0 and l[j] <= target)):
            x = o[j] if (o[j] - target) * side > 0 else target
            return (side * (x - e) - SIDE_COST * (e + x)) / risk, j
    j = min(i + hold, len(c)) - 1
    return (side * (c[j] - e) - SIDE_COST * (e + c[j])) / risk, j


def run_b120():
    m = bot("b120_risk_parity")
    px = pd.DataFrame({c: pd.read_pickle(os.path.join(HIST, f"{c}_1d.pkl"))["c"] for c in m.CONFIG["coins"]})
    px = px[px.index >= "2021-06-01"]
    r = np.log(px).diff()
    simple = px.pct_change()
    w, rets, eqw = {}, [], []
    for t in px.index[px.index >= "2022-01-03"][:-1]:
        if t.weekday() == 0 or not w:
            hist = r[r.index <= t].iloc[-m.CONFIG["lookback_d"]:]
            cols = [c for c in hist.columns if hist[c].notna().sum() >= m.CONFIG["lookback_d"] - 2]
            new = m.weights(hist[cols], m.CONFIG)
            turn = sum(abs(new.get(c, 0) - w.get(c, 0)) for c in set(new) | set(w))
            w = new
        else:
            turn = 0.0
        nxt = simple.loc[simple.index > t].iloc[0]
        rets.append((nxt.name, sum(w[c] * nxt[c] for c in w) - SIDE_COST * turn))
        avail = [c for c in px.columns if np.isfinite(nxt[c])]
        eqw.append(float(np.mean([nxt[c] for c in avail])))
    s = pd.Series(dict(rets))
    e = pd.Series(eqw, index=s.index)
    b = simple["BTC"].reindex(s.index)
    def st(x):
        return {"ann_ret_%": 100 * 365 * x.mean(), "ann_vol_%": 100 * np.sqrt(365) * x.std(),
                "sharpe": x.mean() / x.std() * np.sqrt(365), "maxdd_%": 100 * float(((1 + x).cumprod() / (1 + x).cumprod().cummax() - 1).min())}
    out = pd.DataFrame({"risk_parity (b120)": st(s), "equal_weight_1x": st(e), "BTC_hold": st(b)}).T
    half = s.index < s.index[len(s) // 2]
    out.loc["risk_parity (b120)", "half1_sharpe"] = s[half].mean() / s[half].std() * np.sqrt(365)
    out.loc["risk_parity (b120)", "half2_sharpe"] = s[~half].mean() / s[~half].std() * np.sqrt(365)
    print(out.round(2).to_string(), flush=True)
    out.round(3).to_csv(os.path.join(OUT, "b120_summary.csv"))


def run_b121():
    m = bot("b121_squeeze_combo")
    cfg = m.CONFIG
    coins = top(34)
    H, F = {}, {}
    for c in coins:
        H[c] = pd.read_pickle(os.path.join(HIST, f"{c}_1h.pkl"))
        p = os.path.join(HIST, f"{c}_funding.pkl")
        if os.path.exists(p):
            f = pd.read_pickle(p)
            s = pd.Series(f["rate"].astype(float).values / 8.0, pd.to_datetime(f["t_ms"], unit="ms").dt.floor("h"))
            F[c] = s[~s.index.duplicated()].reindex(H[c].index).ffill()
    fund = pd.DataFrame(F).rolling(24, min_periods=20).mean()
    lo = fund.quantile(cfg["crowd_q"], axis=1)
    hi = fund.quantile(1 - cfg["crowd_q"], axis=1)
    shorts_crowded = fund.le(lo, axis=0) & (fund < 0)
    longs_crowded = fund.ge(hi, axis=0) & (fund > 0)
    rows = []
    for c in F:
        d = H[c]
        o, h, l, cl = (d[k].values.astype(float) for k in ("o", "h", "l", "c"))
        r = np.diff(np.log(cl), prepend=np.nan)
        prev = pd.Series(r).rolling(cfg["rv_bars"]).std().shift(1)
        thr = prev.rolling(cfg["rv_hist"], min_periods=cfg["rv_hist"] // 2).quantile(cfg["rv_q"])
        comp = (prev <= thr).values
        rh = pd.Series(h).rolling(cfg["range_bars"]).max().shift(1).values
        rl = pd.Series(l).rolling(cfg["range_bars"]).min().shift(1).values
        sc = shorts_crowded[c].reindex(d.index).fillna(False).values
        lc = longs_crowded[c].reindex(d.index).fillna(False).values
        busy = -1
        for i in np.where(comp & ((sc & (cl > rh)) | (lc & (cl < rl))))[0]:
            if i <= busy or i + 1 >= len(cl) or d.index[i] < pd.Timestamp("2022-01-01"):
                continue
            side = 1 if sc[i] else -1
            stop = (rh[i] + rl[i]) / 2
            e = o[i + 1]
            if (e - stop) * side <= 0:
                continue
            R, j = walk(o, h, l, cl, i + 1, side, stop, e + side * cfg["tp_r"] * abs(e - stop), cfg["hold_h"])
            if R is None:
                continue
            busy = j
            rows.append({"coin": c, "t": d.index[i + 1], "side": side, "R": R})
    return summarise("b121", pd.DataFrame(rows))


def run_b122():
    m = bot("b122_sr_bounce")
    cfg = m.CONFIG
    rows = []
    for c in top(40, "1d"):
        d = pd.read_pickle(os.path.join(HIST, f"{c}_1d.pkl"))
        o, h, l, cl = (d[k].values.astype(float) for k in ("o", "h", "l", "c"))
        busy = -1
        start = max(cfg["history_d"], int(np.searchsorted(d.index, pd.Timestamp("2022-01-01"))))
        for t in range(start, len(cl) - 1):
            if t <= busy:
                continue
            w = slice(t - cfg["history_d"] + 1, t + 1)
            b = m.bounce(h[w], l[w], cl[w], cfg)
            if b is None:
                continue
            side, lvl = b
            stop = lvl * (1 - side * cfg["stop_beyond"])
            e = o[t + 1]
            if (e - stop) * side <= 0:
                continue
            R, j = walk(o, h, l, cl, t + 1, side, stop, e + side * cfg["tp_r"] * abs(e - stop), cfg["hold_d"])
            if R is None:
                continue
            busy = j
            rows.append({"coin": c, "t": d.index[t + 1], "side": side, "R": R})
    return summarise("b122", pd.DataFrame(rows))


def run_b123():
    m = bot("b123_sprt_trend")
    cfg = m.CONFIG
    rows = []
    for c in top(20):
        d = pd.read_pickle(os.path.join(HIST, f"{c}_1h.pkl"))
        d = d[d.index >= "2021-11-01"]
        o, h, l, cl = (d[k].values.astype(float) for k in ("o", "h", "l", "c"))
        tr = pd.concat([d.h - d.l, (d.h - d.c.shift()).abs(), (d.l - d.c.shift()).abs()], axis=1).max(axis=1)
        atr = tr.rolling(14).mean().values
        r = np.diff(np.log(cl))
        sig = pd.Series(r).rolling(cfg["sigma_h"]).std().values      # sig[k] = std of r[k-719..k]
        n, busy = cfg["rebuild_h"], -1
        A, B = m.thresholds(cfg)
        for t in range(cfg["sigma_h"] + n + 1, len(cl) - 1):
            if t <= busy:
                continue
            s = sig[t - 1 - n]                                          # the 720 returns before the last 72
            if not np.isfinite(s) or s <= 0:
                continue
            hits = m.sprt_path(r[t - n:t], s, cfg)
            if not (hits and hits[-1][0] == n - 1):
                continue
            side = hits[-1][1]
            e = o[t + 1]
            R, j = walk(o, h, l, cl, t + 1, side, e - side * cfg["atr_mult"] * atr[t], None, cfg["hold_h"])
            if R is None:
                continue
            busy = j
            rows.append({"coin": c, "t": d.index[t + 1], "side": side, "R": R})
        print(c, len([x for x in rows if x["coin"] == c]), flush=True)
    return summarise("b123", pd.DataFrame(rows))


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    todo = sys.argv[1:] or ["b120", "b121", "b122", "b123"]
    res = []
    for name in todo:
        print("=====", name, flush=True)
        out = globals()[f"run_{name}"]()
        if isinstance(out, dict) and out:
            res.append(out)
    if res:
        pd.DataFrame(res).round(4).to_csv(os.path.join(OUT, "batch2_summary_" + "_".join(todo) + ".csv"), index=False)
