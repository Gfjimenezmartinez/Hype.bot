"""
Short-squeeze study (2026-10-27) -- read-only research, public Hyperliquid
info API, no orders.

Question: does a breakout on a coin whose shorts are CROWDED (most-negative
funding in the universe) pay better than the same breakout on a coin whose
funding is ordinary? The bot today only uses crowding defensively (squeeze
guard / crowded-short veto) and as 15% of the EXPLOSIVE score; this tests
whether it deserves to be an entry signal of its own.

Open interest is NOT tested: Hyperliquid's public API has no OI history.
oi_snapshot_log.csv (live, every cycle) is collecting it for a later pass.

Pre-declared design (fixed before looking at results):
  - 1h bars, ~208 days (API limit), the 24-asset reference universe from
    vol_breakout_study.py plus 10 high-beta alts the bot actually trades.
  - Crowding: 24h mean hourly funding. Crowded = funding24 < 0 AND in the
    top 15% most-negative across the universe that hour (same 0.85
    percentile the live squeeze guard uses).
  - Trigger: bar close above the previous 24 bars' high (range breakout).
  - Trade: long at the next bar's open. SL = midpoint of the prior 24-bar
    range, TP = 2R, time-stop 48 bars. Same bar hits SL and TP -> SL.
    Cost 0.045% taker + 0.02% slippage per side. Funding actually paid or
    received while holding is added (a crowded-short long RECEIVES it).
  - Baseline: the identical breakout trade when the coin's funding is NOT
    crowded (cross-sectional percentile < 0.50).
  - One trade per coin at a time.
  - Stats: mean R with a day-clustered bootstrap CI, first/second-half split.

Usage: python short_squeeze_study.py
"""
import argparse
import os
import time

import numpy as np
import pandas as pd

from vol_breakout_study import _post, boot_ci

SUITE_DIR = os.path.dirname(os.path.abspath(__file__))
UNIVERSE = ['AAVE', 'ADA', 'APT', 'ATOM', 'AVAX', 'BNB', 'BTC', 'CRV', 'DOGE', 'DOT', 'ETH', 'FIL',
            'INJ', 'JUP', 'LINK', 'NEAR', 'ONDO', 'SOL', 'SUI', 'TRX', 'UNI', 'WLD', 'XPL', 'XRP',
            'HYPE', 'ZEC', 'FARTCOIN', 'PUMP', 'ENA', 'TAO', 'kPEPE', 'GRASS', 'PENGU', 'BCH']
BOX_BARS, HOLD_BARS, TP_R = 24, 48, 2.0
FUNDING_MEAN_BARS = 24
CROWDED_PCTILE, BASELINE_MAX_PCTILE = 0.85, 0.50
COST_PER_SIDE = 0.00045 + 0.0002
HISTORY_HOURS = 5000


def _cached(path, fetch):
    if os.path.exists(path) and time.time() - os.path.getmtime(path) < 6 * 3600:
        return pd.read_pickle(path)
    obj = fetch()
    obj.to_pickle(path)
    return obj


def load_candles(coin, cache_dir):
    def fetch():
        end = int(time.time() * 1000)
        raw = _post({"type": "candleSnapshot", "req": {"coin": coin, "interval": "1h",
                                                       "startTime": end - HISTORY_HOURS * 3600_000,
                                                       "endTime": end}})
        df = pd.DataFrame(raw)
        return df.assign(t=pd.to_datetime(df.t, unit="ms"), o=df.o.astype(float), h=df.h.astype(float),
                         l=df.l.astype(float), c=df.c.astype(float)).set_index("t")[["o", "h", "l", "c"]]
    return _cached(os.path.join(cache_dir, f"sq_{coin}_1h.pkl"), fetch)


def load_funding(coin, cache_dir, field="fundingRate"):
    """Hourly funding rate (or the raw premium, field="premium"), paginated
    forward (500 rows per call)."""
    def fetch():
        end = int(time.time() * 1000)
        start = end - HISTORY_HOURS * 3600_000
        rows = []
        while start < end:
            page = _post({"type": "fundingHistory", "coin": coin, "startTime": start, "endTime": end})
            if not page:
                break
            rows += page
            nxt = page[-1]["time"] + 1
            if nxt <= start or len(page) < 2:
                break
            start = nxt
        s = pd.Series({pd.to_datetime(r["time"], unit="ms").floor("h"): float(r[field])
                       for r in rows}, name=coin).sort_index()
        return s
    name = "funding" if field == "fundingRate" else field
    return _cached(os.path.join(cache_dir, f"sq_{coin}_{name}.pkl"), fetch)


def simulate(df, funding, i):
    """Long armed at the close of breakout bar i, filled at bar i+1's open.
    Returns (R, outcome, exit_bar) or None."""
    n = len(df)
    if i + 1 >= n:
        return None
    box_hi = df.h.iloc[i - BOX_BARS:i].max()
    box_lo = df.l.iloc[i - BOX_BARS:i].min()
    sl = (box_hi + box_lo) / 2
    entry = df.o.iloc[i + 1]
    risk = entry - sl
    if risk <= 0:
        return None
    tp = entry + TP_R * risk
    cost_r = 2 * COST_PER_SIDE * entry / risk
    for k in range(i + 1, min(i + 2 + HOLD_BARS, n)):
        if df.l.iloc[k] <= sl:
            px, outcome = sl, "SL"
            break
        if df.h.iloc[k] >= tp and k > i + 1:
            px, outcome = tp, "TP"
            break
    else:
        k = min(i + 1 + HOLD_BARS, n - 1)
        px, outcome = df.c.iloc[k], "time"
    # Funding over the hold: a long PAYS positive funding and RECEIVES negative.
    held = funding.reindex(df.index[i + 1:k + 1]).fillna(0.0)
    funding_r = -held.sum() * entry / risk
    return (px - entry) / risk - cost_r + funding_r, outcome, k


def run_events(df, funding, mask, label):
    rows, i = [], max(BOX_BARS, FUNDING_MEAN_BARS) + 1
    while i < len(df) - 2:
        if not mask.iloc[i]:
            i += 1
            continue
        res = simulate(df, funding, i)
        if res is None:
            i += 1
            continue
        r, outcome, k = res
        rows.append({"t": df.index[i], "R": r, "outcome": outcome, "group": label})
        i = k + 1
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", default=os.path.join(SUITE_DIR, "cache"))
    ap.add_argument("--crowding", choices=("funding", "premium"), default="funding",
                    help="rank crowding on fundingRate (clamped to the baseline in calm "
                         "markets) or on the raw premium (2026-10-28, BCH)")
    args = ap.parse_args()
    os.makedirs(args.cache_dir, exist_ok=True)

    candles, funding, crowd_src = {}, {}, {}
    for coin in UNIVERSE:
        try:
            candles[coin] = load_candles(coin, args.cache_dir)
            funding[coin] = load_funding(coin, args.cache_dir)
            crowd_src[coin] = (funding[coin] if args.crowding == "funding"
                               else load_funding(coin, args.cache_dir, "premium"))
            print(f"  {coin}: {len(candles[coin])} bars, {len(funding[coin])} funding rows")
        except Exception as e:
            print(f"  {coin}: fetch failed ({e})")

    # Cross-sectional crowding percentile per hour: 1.0 = most-negative funding
    # (or premium). Funding paid/received over the hold is always the real rate.
    f24 = pd.DataFrame({c: s.rolling(FUNDING_MEAN_BARS, min_periods=FUNDING_MEAN_BARS).mean()
                        for c, s in crowd_src.items()})
    crowd_pctile = (-f24).rank(axis=1, pct=True)

    all_rows = []
    for coin, df in candles.items():
        breakout = df.c > df.h.shift(1).rolling(BOX_BARS).max()
        p = crowd_pctile[coin].reindex(df.index)
        f = f24[coin].reindex(df.index)
        groups = {"squeeze": breakout & (p >= CROWDED_PCTILE) & (f < 0),
                  "baseline": breakout & (p < BASELINE_MAX_PCTILE)}
        for label, mask in groups.items():
            for row in run_events(df, funding[coin], mask.fillna(False), label):
                row["coin"] = coin
                all_rows.append(row)

    ev = pd.DataFrame(all_rows)
    suffix = "" if args.crowding == "funding" else f"_{args.crowding}"
    ev.to_csv(os.path.join(SUITE_DIR, f"short_squeeze_study_events{suffix}.csv"), index=False)
    mid_t = ev.t.min() + (ev.t.max() - ev.t.min()) / 2
    print(f"\n{ev.t.min():%Y-%m-%d} -> {ev.t.max():%Y-%m-%d}, split at {mid_t:%Y-%m-%d}\n")
    for g, e in ev.groupby("group"):
        lo, hi = boot_ci(e)
        h1, h2 = e[e.t < mid_t].R.mean(), e[e.t >= mid_t].R.mean()
        oc = e.outcome.value_counts(normalize=True).round(2).to_dict()
        print(f"{g:9s} n={len(e):4d}  meanR={e.R.mean():+.3f}  95%CI[{lo:+.3f},{hi:+.3f}]  "
              f"half1={h1:+.3f} half2={h2:+.3f}  win={(e.R > 0).mean():.2f}  coins={e.coin.nunique()}  {oc}")


if __name__ == "__main__":
    main()
