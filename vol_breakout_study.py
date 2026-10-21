"""
Volatility-breakout (VBO) study (2026-10-20) -- read-only research, public
Hyperliquid info API, no orders.

Question: does a LOW volatility forecast (vs the coin's own recent history)
make a two-sided breakout trade worth taking? Prior evidence says be
skeptical: density-distribution compression alone showed ~zero correlation
with the size of the next move (r=0.02, 120 obs, 2026-09-14; see
daily_structure.py). This tests the vol-FORECAST version of the idea.

Pre-declared design (fixed before looking at results, to avoid forking):
  - 1h bars, ~200 days (API limit), the 24-asset reference universe.
  - Vol forecast: EWMA (lambda 0.94, RiskMetrics) and GARCH(1,1) refit daily
    on the trailing 1000 bars. Compressed = forecast <= 10th percentile of
    the coin's own trailing 720 bars (30 days).
  - Trade: box = high/low of the last 24 bars. Buy stop at box high, sell
    stop at box low, valid 24 bars (whichever triggers first). SL = box mid,
    TP = 2R, time-stop 48 bars after fill. Same bar hits SL and TP -> SL.
    Both stops in the fill bar -> -1R (whipsaw). Cost: 0.045% taker each
    side + 0.02% slippage each side, expressed in R.
  - Baseline: the identical trade at non-compressed bars (pctile > 0.5).
  - One event per coin at a time (no overlapping trades), events spaced by
    their own resolution.
  - Stats: mean R with a day-clustered bootstrap CI, first-half vs
    second-half split.

Usage: python vol_breakout_study.py [--no-garch]
"""
import argparse
import os
import pickle
import time

import numpy as np
import pandas as pd
import requests

SUITE_DIR = os.path.dirname(os.path.abspath(__file__))
INFO_URL = "https://api.hyperliquid.xyz/info"
UNIVERSE = ['AAVE', 'ADA', 'APT', 'ATOM', 'AVAX', 'BNB', 'BTC', 'CRV', 'DOGE', 'DOT', 'ETH', 'FIL',
            'INJ', 'JUP', 'LINK', 'NEAR', 'ONDO', 'SOL', 'SUI', 'TRX', 'UNI', 'WLD', 'XPL', 'XRP']
BOX_BARS, ENTRY_VALID_BARS, HOLD_BARS = 24, 24, 48
PCTILE_WINDOW, COMPRESSED_PCTILE, BASELINE_MIN_PCTILE = 720, 0.10, 0.50
TP_R = 2.0
COST_PER_SIDE = 0.00045 + 0.0002
EWMA_LAMBDA = 0.94


def _post(body, attempts=10):
    # The live bot shares this IP's rate-limit budget -- back off hard on 429.
    for i in range(attempts):
        try:
            r = requests.post(INFO_URL, json=body, timeout=30)
        except requests.exceptions.RequestException:
            time.sleep(min(60, 5 * 2 ** i))
            continue
        if r.status_code != 429:
            r.raise_for_status()
            time.sleep(1.0)
            return r.json()
        time.sleep(min(60, 5 * 2 ** i))
    raise RuntimeError("rate limited")


def load_candles(coin, cache_dir):
    path = os.path.join(cache_dir, f"vbo_{coin}_1h.pkl")
    if os.path.exists(path) and time.time() - os.path.getmtime(path) < 6 * 3600:
        return pd.read_pickle(path)
    end = int(time.time() * 1000)
    raw = _post({"type": "candleSnapshot", "req": {"coin": coin, "interval": "1h",
                                                   "startTime": end - 5000 * 3600_000, "endTime": end}})
    df = pd.DataFrame(raw)
    df = df.assign(t=pd.to_datetime(df.t, unit="ms"), o=df.o.astype(float), h=df.h.astype(float),
                   l=df.l.astype(float), c=df.c.astype(float)).set_index("t")[["o", "h", "l", "c"]]
    df.to_pickle(path)
    return df


def ewma_vol(r):
    var = r.pow(2).ewm(alpha=1 - EWMA_LAMBDA, adjust=False).mean()
    return np.sqrt(var)   # forecast for the NEXT bar, known at bar close


def garch_vol(r, refit_every=24, window=1000):
    from arch import arch_model
    out = pd.Series(np.nan, index=r.index)
    scaled = r * 100
    for end in range(window, len(r), refit_every):
        try:
            res = arch_model(scaled.iloc[end - window:end], vol="GARCH", p=1, q=1,
                             mean="Zero", rescale=False).fit(disp="off")
            # forecast horizon covers the next refit block
            f = res.forecast(horizon=refit_every, reindex=False).variance.values[-1]
            idx = r.index[end:end + refit_every]
            out.loc[idx] = np.sqrt(f[:len(idx)]) / 100
        except Exception:
            continue
    return out


def rolling_pctile(s, window):
    return s.rolling(window, min_periods=window // 2).apply(lambda x: (x[:-1] < x[-1]).mean(), raw=True)


def simulate(df, i):
    """OCO breakout trade armed at the close of bar i. Returns (R, outcome) or None."""
    box_hi = df.h.iloc[i - BOX_BARS + 1:i + 1].max()
    box_lo = df.l.iloc[i - BOX_BARS + 1:i + 1].min()
    mid = (box_hi + box_lo) / 2
    if box_hi <= box_lo:
        return None
    n = len(df)
    for j in range(i + 1, min(i + 1 + ENTRY_VALID_BARS, n)):
        up, dn = df.h.iloc[j] >= box_hi, df.l.iloc[j] <= box_lo
        if up and dn:
            return -1.0 - 2 * COST_PER_SIDE * box_hi / (box_hi - mid), "whipsaw", j
        if not (up or dn):
            continue
        sign = 1 if up else -1
        entry = max(box_hi, df.o.iloc[j]) if up else min(box_lo, df.o.iloc[j])   # gap-through fills at open
        risk = abs(entry - mid)
        if risk <= 0:
            return None
        tp = entry + sign * TP_R * risk
        cost_r = 2 * COST_PER_SIDE * entry / risk
        # fill bar: only the stop side can be judged honestly (we don't know the intrabar path)
        for k in range(j, min(j + 1 + HOLD_BARS, n)):
            hit_sl = df.l.iloc[k] <= mid if sign > 0 else df.h.iloc[k] >= mid
            hit_tp = df.h.iloc[k] >= tp if sign > 0 else df.l.iloc[k] <= tp
            if hit_sl:
                return -1.0 - cost_r, "SL", k
            if hit_tp and k > j:
                return TP_R - cost_r, "TP", k
        k = min(j + HOLD_BARS, n - 1)
        return sign * (df.c.iloc[k] - entry) / risk - cost_r, "time", k
    return None   # never triggered


def run_events(df, mask, label):
    rows, i = [], PCTILE_WINDOW
    while i < len(df) - 2:
        if not mask.iloc[i]:
            i += 1
            continue
        res = simulate(df, i)
        if res is None:
            i += 1
            continue
        r, outcome, k = res
        rows.append({"t": df.index[i], "R": r, "outcome": outcome, "group": label})
        i = k + 1
    return rows


def boot_ci(events, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    days = events.t.dt.floor("D")
    groups = [g.R.values for _, g in events.groupby(days)]
    if len(groups) < 5:
        return (np.nan, np.nan)
    means = [np.concatenate([groups[j] for j in rng.integers(0, len(groups), len(groups))]).mean()
             for _ in range(n)]
    return tuple(np.percentile(means, [2.5, 97.5]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-garch", action="store_true")
    ap.add_argument("--cache-dir", default=os.path.join(SUITE_DIR, "cache"))
    args = ap.parse_args()
    os.makedirs(args.cache_dir, exist_ok=True)

    all_rows = []
    for coin in UNIVERSE:
        try:
            df = load_candles(coin, args.cache_dir)
        except Exception as e:
            print(f"  {coin}: fetch failed ({e})")
            continue
        r = np.log(df.c).diff()
        models = {"ewma": ewma_vol(r)}
        if not args.no_garch:
            models["garch"] = garch_vol(r.fillna(0))
        for name, vol in models.items():
            p = rolling_pctile(vol, PCTILE_WINDOW)
            for label, mask in ((f"{name}_compressed", p <= COMPRESSED_PCTILE),
                                (f"{name}_baseline", p > BASELINE_MIN_PCTILE)):
                for row in run_events(df, mask.fillna(False), label):
                    row["coin"] = coin
                    all_rows.append(row)
        print(f"  {coin}: {len(df)} bars")

    ev = pd.DataFrame(all_rows)
    ev.to_csv(os.path.join(SUITE_DIR, "vol_breakout_study_events.csv"), index=False)
    mid_t = ev.t.min() + (ev.t.max() - ev.t.min()) / 2
    print(f"\n{ev.t.min():%Y-%m-%d} -> {ev.t.max():%Y-%m-%d}, split at {mid_t:%Y-%m-%d}\n")
    for g, e in ev.groupby("group"):
        lo, hi = boot_ci(e)
        h1, h2 = e[e.t < mid_t].R.mean(), e[e.t >= mid_t].R.mean()
        oc = e.outcome.value_counts(normalize=True).round(2).to_dict()
        print(f"{g:18s} n={len(e):4d}  meanR={e.R.mean():+.3f}  95%CI[{lo:+.3f},{hi:+.3f}]  "
              f"half1={h1:+.3f} half2={h2:+.3f}  win={(e.R > 0).mean():.2f}  {oc}")


if __name__ == "__main__":
    main()
