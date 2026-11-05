"""
Crash-candle study (2026-11-01) -- read-only research, public Hyperliquid info
API, no orders.

Question (user): XPL fell ~18% in one minute on 11/1 04:32 UTC with BTC flat and
we caught it; how do we catch more like it?

Pre-declared design (fixed before looking at results, to avoid forking):
  Data: 1h bars (~208 days), hourly funding for the last 90 days, perps with
    >= $3M 24h volume now (survivorship caveat: today's liquid set). Cost
    0.065% per side.

  Crash: bar's low <= 90% of its open while BTC's same-bar low-to-open fall is
    < 3%, so the move is coin-specific. Crashes within 24h of one on the same
    coin are merged.

  A. Base rate: crashes per coin-year; share of crash bars that closed the
     move out (close nearer the low than the open).

  B. The XPL setup (short), the state before 11/1 04:00: 24h mean funding >=
     5e-5 AND 72h return >= +10%. First trigger per coin per 72h, entered at the
     trigger bar's close. Lift = P(crash within 24h | setup) / P(crash within 24h
     | any bar). Trade: stop +4%, no target, exit after 24h, stop-first if a bar
     spans both. Baseline: 5 random entries on the same coin, same rule.

  C. Rebound after a crash (long): enter at the crash bar's close, stop at the
     crash low, exit after 24h. Same baseline form.

  Hypotheses: B, C -> Bonferroni. An edge counts only if the day-clustered CI of
  (trade minus its baseline) clears zero at 0.05/2 and both halves agree.

Usage: python crash_candle_study.py [--cache-dir DIR]
"""
import argparse
import os
import tempfile
import time

import numpy as np
import pandas as pd

from chart_pattern_study import _post, boot, load, universe

COST = 0.00045 + 0.0002
CRASH, BTC_MAX, HOLD = 0.10, 0.03, 24
FUND_MIN, RET_MIN, STOP = 5e-5, 0.10, 0.04
N_BASELINE = 5
ALPHA_B = 0.05 / 2
FUNDING_DAYS = 90
PACE = 4.0     # seconds between funding pages; this IP also runs the live bot, which logged 429s


def load_funding(coin, cache_dir):
    path = os.path.join(cache_dir, f"fund_{coin}.pkl")
    if os.path.exists(path) and time.time() - os.path.getmtime(path) < 24 * 3600:
        return pd.read_pickle(path)
    start, rows = int((time.time() - FUNDING_DAYS * 86400) * 1000), []
    while True:
        page = _post({"type": "fundingHistory", "coin": coin, "startTime": start})
        if not page:
            break
        rows += page
        time.sleep(PACE)
        if len(page) < 500:
            break
        start = page[-1]["time"] + 1
    s = pd.Series({pd.Timestamp(r["time"], unit="ms").floor("h"): float(r["fundingRate"]) for r in rows}).sort_index()
    s.to_pickle(path)
    return s


def trade(o, h, l, c, i, side, stop_px):
    """Net return entering at c[i]; side +1 long, -1 short. Stop first within a bar."""
    if i + HOLD >= len(c) or np.isnan(c[i]):
        return None
    for j in range(i + 1, i + HOLD + 1):
        if (side < 0 and h[j] >= stop_px) or (side > 0 and l[j] <= stop_px):
            return side * (stop_px / c[i] - 1) - 2 * COST
    return side * (c[i + HOLD] / c[i] - 1) - 2 * COST


def baseline(d, side, stop_frac, rng):
    n = len(d["c"])
    out = []
    for i in rng.integers(100, max(101, n - HOLD - 1), N_BASELINE):
        px = d["c"][i]
        r = trade(d["o"], d["h"], d["l"], d["c"], i, side, px * (1 - side * stop_frac))
        if r is not None:
            out.append(r)
    return float(np.mean(out)) if out else np.nan


def report(name, rows):
    df = pd.DataFrame(rows).dropna(subset=["x", "base"])
    if df.empty:
        print(f"{name}: no events")
        return
    df["edge"] = df.x - df.base
    df = df.sort_values("t")
    mid = len(df) // 2
    lo, hi = boot(df, "edge", alpha=ALPHA_B)
    print(f"{name}: n={len(df)} net {100 * df.x.mean():+.2f}% baseline {100 * df.base.mean():+.2f}% edge {100 * df.edge.mean():+.2f}% "
          f"bonf CI [{100 * lo:+.2f}, {100 * hi:+.2f}] h1 {100 * df.edge[:mid].mean():+.2f} h2 {100 * df.edge[mid:].mean():+.2f} "
          f"win {100 * (df.x > 0).mean():.0f}%")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", default=os.path.join(tempfile.gettempdir(), "pattern_study_cache"))
    args = ap.parse_args()
    os.makedirs(args.cache_dir, exist_ok=True)
    coins = universe()
    btc = load("BTC", args.cache_dir)
    btc_fall = 1 - btc.l / btc.o
    rng = np.random.default_rng(3)
    crashes, setups, rebounds, bars, setup_bars, setup_hits, any_bars, any_hits, closed_low = [], [], [], 0, 0, 0, 0, 0, 0
    for coin in coins:
        try:
            if not os.path.exists(os.path.join(args.cache_dir, f"pat_{coin}_1h.pkl")):
                time.sleep(PACE)
            df = load(coin, args.cache_dir)
            fund = load_funding(coin, args.cache_dir)
        except Exception as e:
            print(f"  {coin}: skipped ({e})")
            continue
        if len(df) < 200:
            continue
        d = {k: df[k].values for k in "ohlc"}
        fall = (1 - df.l / df.o).values
        bf = btc_fall.reindex(df.index).values
        is_crash = (fall >= CRASH) & (bf < BTC_MAX)
        idx = []
        for i in np.flatnonzero(is_crash):
            if not idx or i - idx[-1] >= HOLD:
                idx.append(i)
        bars += len(df)
        for i in idx:
            crashes.append({"coin": coin, "t": df.index[i], "fall": fall[i]})
            closed_low += (d["c"][i] - d["l"][i]) < (d["o"][i] - d["c"][i])
            stop_frac = 1 - d["l"][i] / d["c"][i]
            if stop_frac <= 0:
                continue
            r = trade(d["o"], d["h"], d["l"], d["c"], i, 1, d["l"][i])
            if r is not None:
                rebounds.append({"t": df.index[i], "x": r, "base": baseline(d, 1, stop_frac, rng)})
        if fund.empty:
            continue
        f24 = fund.reindex(df.index).rolling(24, min_periods=20).mean().values
        ret72 = (df.c / df.c.shift(72) - 1).values
        ahead = np.array([is_crash[i + 1:i + 1 + HOLD].any() for i in range(len(df))])
        covered = ~np.isnan(f24) & ~np.isnan(ret72)
        any_bars += covered.sum()
        any_hits += ahead[covered].sum()
        last = -10 ** 9
        for i in np.flatnonzero(covered & (f24 >= FUND_MIN) & (ret72 >= RET_MIN)):
            setup_bars += 1
            setup_hits += ahead[i]
            if i - last < 72:
                continue
            last = i
            r = trade(d["o"], d["h"], d["l"], d["c"], i, -1, d["c"][i] * (1 + STOP))
            if r is not None:
                setups.append({"t": df.index[i], "coin": coin, "x": r, "base": baseline(d, -1, STOP, rng)})
    cr = pd.DataFrame(crashes)
    print(f"universe {len(coins)} coins, {bars} coin-hours")
    print(f"A. {len(cr)} coin-specific crashes = {len(cr) / (bars / 8760):.1f} per coin-year; close nearer the low on {100 * closed_low / max(len(cr), 1):.0f}%")
    if len(cr):
        print(cr.sort_values("t").tail(25).to_string(index=False))
    p_any = any_hits / max(any_bars, 1)
    p_set = setup_hits / max(setup_bars, 1)
    print(f"B. P(crash in 24h) any bar {100 * p_any:.2f}% ({any_bars} bars); setup bar {100 * p_set:.2f}% ({setup_bars} bars); lift {p_set / p_any if p_any else float('nan'):.2f}x")
    report("B. short the setup", setups)
    report("C. long the rebound", rebounds)


if __name__ == "__main__":
    main()
