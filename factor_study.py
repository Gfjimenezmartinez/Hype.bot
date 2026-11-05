"""
Factor + implied-vol study (2026-10-31) -- read-only research, public Hyperliquid
and Deribit APIs, no orders.

Question (user): add low-volatility anomaly, CAPM, Fama-French, implied vol.
Hyperliquid has no options, so the book's only usable routes are cross-sectional
perp factors and implied vol as an input signal.

Pre-declared design (fixed before looking at results, to avoid forking):
  Data: daily bars, full Hyperliquid history (2023+), every perp INCLUDING
    delisted ones. Eligibility is point-in-time: trailing 30-day mean dollar
    volume >= $3M (the bot's entry floor) and >= 60 days listed. A delisted
    coin's final missing return counts as 0 (slightly flatters shorts of dying
    coins). Cost 0.065% per side on turnover. FUNDING IS EXCLUDED; only a factor
    that passes earns the extra funding check.

  Factors: long the top K=5, short the bottom K=5, 1x gross, rebalanced daily
  with cross_section_study's turnover buffer. Signal at day d's close trades
  d -> d+1.
    low_vol   -30d realized vol                 (low-volatility anomaly)
    ivol      -30d residual vol vs the market   (idiosyncratic vol)
    max       -largest daily return in 30d      (lottery demand)
    bab       -60d CAPM beta, dollar-neutral    (betting against beta)
    bab_bn    same, legs scaled to equal beta   (Frazzini-Pedersen form)
    size      -log 30d dollar volume            (FF SMB; volume is a proxy,
                                                 no point-in-time market cap)
    mom30     30d return skipping the last day  (Carhart UMD)
  FF value (HML) has no crypto book-value analogue and is not tested.

  Market = equal-weight eligible universe. CAPM alpha/beta per factor with
  Newey-West (5 lags) t. Hypotheses: 7 -> Bonferroni. A factor passes only if
  its bootstrap CI of net return clears zero at 0.05/7, both halves agree in
  sign, and its CAPM alpha is positive.

  Implied vol (BTC, ETH; Deribit DVOL, 30-day IV index):
    vrp      mean DVOL minus realized vol over the next 30 days
    forecast next-7d log RV from trailing RV7+RV30, with vs without log DVOL;
             fit on the first half, MAE on the second half
    timing   next-7d return, top minus bottom tercile of (DVOL - RV30), NW t

Usage: python factor_study.py [--cache-dir DIR]
"""
import argparse
import os
import tempfile
import time

import numpy as np
import pandas as pd
import requests

from chart_pattern_study import MIN_DAY_VLM, _post, boot
from cross_section_study import COST, K, rotation_net, rotation_weights

HYPOTHESES = 7
ALPHA_B = 0.05 / HYPOTHESES
DERIBIT_URL = "https://www.deribit.com/api/v2/public/get_volatility_index_data"


def load_daily(coin, cache_dir):
    path = os.path.join(cache_dir, f"fac_{coin}_1d.pkl")
    if os.path.exists(path) and time.time() - os.path.getmtime(path) < 24 * 3600:
        return pd.read_pickle(path)
    end = int(time.time() * 1000)
    raw = _post({"type": "candleSnapshot", "req": {"coin": coin, "interval": "1d",
                                                   "startTime": end - 5000 * 86400_000, "endTime": end}})
    df = pd.DataFrame(raw)
    if not df.empty:
        df = df.assign(t=pd.to_datetime(df.t, unit="ms"), c=df.c.astype(float), v=df.v.astype(float)).set_index("t")
        df = df[["c", "v"]].iloc[:-1]      # drop the still-forming bar
        df.index = df.index.floor("D")
    df.to_pickle(path)
    return df


def panel(cache_dir):
    meta = _post({"type": "meta"})
    closes, dollars = {}, {}
    for u in meta["universe"]:
        coin = u["name"]
        try:
            df = load_daily(coin, cache_dir)
        except Exception as e:
            print(f"  {coin}: skipped ({e})")
            continue
        if len(df) >= 60:
            closes[coin], dollars[coin] = df.c, df.c * df.v
    c = pd.DataFrame(closes).sort_index().asfreq("1D")
    return c, pd.DataFrame(dollars).reindex(c.index)


def signals(c, dollars):
    r = c.pct_change(fill_method=None)
    adv = dollars.rolling(30, min_periods=20).mean()
    ok = (adv >= MIN_DAY_VLM) & (c.notna().cumsum() >= 60) & c.notna()
    mkt = r.where(ok.shift(1, fill_value=False)).mean(axis=1)
    var = mkt.rolling(60, min_periods=30).var()
    beta = r.rolling(60, min_periods=30).cov(mkt).div(var, axis=0)
    beta30 = r.rolling(30, min_periods=20).cov(mkt).div(mkt.rolling(30, min_periods=20).var(), axis=0)
    resid = r.sub(beta30.mul(mkt, axis=0))
    sig = {"low_vol": -r.rolling(30, min_periods=20).std(),
           "ivol": -resid.rolling(30, min_periods=20).std(),
           "max": -r.rolling(30, min_periods=20).max(),
           "bab": -beta,
           "size": -np.log(adv),
           "mom30": c.shift(1) / c.shift(31) - 1}
    return {k: v.where(ok) for k, v in sig.items()}, mkt, beta


def beta_neutral(w, beta):
    b = beta.clip(lower=0.2)
    longs, shorts = w.clip(lower=0), w.clip(upper=0)
    lb = (longs * b).sum(axis=1).replace(0, np.nan)
    sb = (-shorts * b).sum(axis=1).replace(0, np.nan)
    out = longs.div(lb, axis=0).add(shorts.div(sb, axis=0), fill_value=0)
    return out.div(out.abs().sum(axis=1), axis=0).fillna(0.0)


def nw_ols(y, x, lags):
    """OLS with an intercept; returns coefs and Newey-West t-stats."""
    X = np.column_stack([np.ones(len(x)), x])
    XtXi = np.linalg.inv(X.T @ X)
    b = XtXi @ X.T @ y
    u = (y - X @ b)[:, None] * X
    S = u.T @ u
    for l in range(1, lags + 1):
        G = u[l:].T @ u[:-l]
        S += (1 - l / (lags + 1)) * (G + G.T)
    return b, b / np.sqrt(np.diag(XtXi @ S @ XtXi))


def study_factors(c, dollars):
    sig, mkt, beta = signals(c, dollars)
    fwd = c.pct_change(fill_method=None).shift(-1)
    mkt_fwd = mkt.shift(-1)
    weights = {k: rotation_weights(s, True) for k, s in sig.items()}
    weights["bab_bn"] = beta_neutral(weights["bab"], beta)
    rows = []
    for name in ("low_vol", "ivol", "max", "bab", "bab_bn", "size", "mom30"):
        net, to = rotation_net(weights[name], fwd)
        net = net.dropna()
        df = pd.DataFrame({"t": net.index, "x": net.values})
        mid = len(df) // 2
        ok = mkt_fwd.reindex(net.index).notna().values
        (alpha, b), (t_a, _) = nw_ols(net.values[ok], mkt_fwd.reindex(net.index).values[ok], 5)
        ci = boot(df, "x", alpha=ALPHA_B)
        h1, h2 = df.x[:mid].mean(), df.x[mid:].mean()
        rows.append({"factor": name, "days": len(df), "start": f"{net.index[0]:%Y-%m}",
                     "net_%/d": 100 * net.mean(), "bonf_lo": 100 * ci[0], "bonf_hi": 100 * ci[1],
                     "h1": 100 * h1, "h2": 100 * h2, "sharpe": net.mean() / net.std() * np.sqrt(365),
                     "alpha_%/d": 100 * alpha, "alpha_t": t_a, "mkt_beta": b, "turnover": to,
                     "PASS": bool(ci[0] > 0 and h1 > 0 and h2 > 0 and alpha > 0)})
    return pd.DataFrame(rows)


def dvol(currency):
    end, out = int(time.time() * 1000), []
    start = end - 2000 * 86400_000
    while end:
        r = requests.get(DERIBIT_URL, params={"currency": currency, "start_timestamp": start,
                                              "end_timestamp": end, "resolution": "1D"}, timeout=30)
        r.raise_for_status()
        res = r.json()["result"]
        out += res["data"]
        end = res.get("continuation")
        time.sleep(0.3)
    s = pd.DataFrame(out).drop_duplicates(0).set_index(0)[4].sort_index() / 100
    s.index = pd.to_datetime(s.index, unit="ms").floor("D")
    return s


def study_iv(c):
    for coin in ("BTC", "ETH"):
        px = c[coin].dropna()
        iv = dvol(coin).reindex(px.index)
        r = np.log(px).diff()
        rv = lambda n: np.sqrt((r ** 2).rolling(n).mean() * 365)
        d = pd.DataFrame({"iv": iv, "rv7": rv(7), "rv30": rv(30), "fwd7": rv(7).shift(-7),
                          "fwd30": rv(30).shift(-30), "ret7": px.shift(-7) / px - 1}).dropna()
        print(f"\n{coin}: {len(d)} days, {d.index[0]:%Y-%m-%d} -> {d.index[-1]:%Y-%m-%d}")
        print(f"  vrp: DVOL {100 * d.iv.mean():.1f} vs next-30d RV {100 * d.fwd30.mean():.1f} "
              f"-> premium {100 * (d.iv - d.fwd30).mean():+.1f} vol pts; IV > RV on {100 * (d.iv > d.fwd30).mean():.0f}% of days")
        mid = len(d) // 2
        y = np.log(d.fwd7.values)
        base = np.log(d[["rv7", "rv30"]].values)
        full = np.log(d[["rv7", "rv30", "iv"]].values)
        maes = []
        for X in (base, full):
            A = np.column_stack([np.ones(len(X)), X])
            coef = np.linalg.lstsq(A[:mid], y[:mid], rcond=None)[0]
            maes.append(np.abs(y[mid:] - A[mid:] @ coef).mean())
        print(f"  forecast of next-7d log RV, out-of-sample MAE: RV only {maes[0]:.3f}, RV+DVOL {maes[1]:.3f} "
              f"({100 * (maes[0] - maes[1]) / maes[0]:+.1f}%)")
        spread = d.iv - d.rv30
        lo, hi = spread.quantile([1 / 3, 2 / 3])
        x = (spread >= hi).astype(float).values - (spread <= lo).astype(float).values
        keep = x != 0
        (a, b), (_, t) = nw_ols(d.ret7.values[keep], x[keep], 7)
        print(f"  timing: next-7d return top minus bottom IV-RV tercile {200 * b:+.2f}% (NW t {t:.2f})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", default=os.path.join(tempfile.gettempdir(), "factor_study_cache"))
    args = ap.parse_args()
    os.makedirs(args.cache_dir, exist_ok=True)
    c, dollars = panel(args.cache_dir)
    print(f"panel: {c.shape[1]} perps incl. delisted, {c.index[0]:%Y-%m-%d} -> {c.index[-1]:%Y-%m-%d}, K={K}, cost {COST:.4%}/side")
    res = study_factors(c, dollars)
    pd.set_option("display.width", 220, "display.max_columns", 30)
    print(res.round(3).to_string(index=False))
    study_iv(c)


if __name__ == "__main__":
    main()
