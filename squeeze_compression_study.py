"""
Compression + crowding breakout study (2026-10-29) -- read-only research,
public Hyperliquid info API, no orders.

Question (user): the many short squeezes we saw looked like a quiet,
compressed coin with crowded shorts that then ripped. The 10/20 VBO study
tested compression ALONE (worse than baseline); the 10/27 squeeze study
tested crowding ALONE (~0R; it went live anyway at alt-book size). This
tests the COMBINATION, both ways:
  - long:  compressed + crowded shorts (most-negative funding) -> upside break
  - short: compressed + crowded longs (most-positive funding) -> downside break

Pre-declared design (fixed before looking at results, to avoid forking):
  Universe, data, crowding, breakout trigger, trade rules, costs and funding
  accounting all exactly as short_squeeze_study.py (34 coins, 1h, crowded =
  24h mean funding in the 15% most extreme across the universe that hour
  with the right sign; trigger = close beyond the previous 24 bars' range;
  SL = range midpoint, TP 2R, time stop 48 bars).
  Compressed = 24-bar realized vol (std of hourly log returns) <= the 20th
    percentile of the coin's own trailing 720 bars, lagged one bar.
  Shorts are simulated as longs on the inverted price series (o,h,l,c ->
    1/o, 1/l, 1/h, 1/c) with funding sign flipped -- a short RECEIVES
    positive funding.
  Groups per direction:
    COMP+CROWD   compressed and crowded            <- the hypothesis
    COMP_ONLY    compressed, funding pctile < 0.50
    CROWD_ONLY   crowded, vol pctile > 0.50        (the live squeeze rule)
    BASE         neither (funding < 0.50, vol > 0.50)
  Edge = group mean R minus BASE mean R, CI by independent day-clustered
  bootstraps of each. Hypotheses: COMP+CROWD long/short, COMP_ONLY
  long/short = 4 -> Bonferroni 0.05/4.

Usage: python squeeze_compression_study.py
"""
import argparse
import os

import numpy as np
import pandas as pd

from short_squeeze_study import (BOX_BARS, CROWDED_PCTILE, BASELINE_MAX_PCTILE, FUNDING_MEAN_BARS,
                                 SUITE_DIR, UNIVERSE, load_candles, load_funding, run_events)

VOL_BARS, VOL_WINDOW, COMP_PCTILE = 24, 720, 0.20
HYPOTHESES = 4


def invert(df):
    return pd.DataFrame({"o": 1 / df.o, "h": 1 / df.l, "l": 1 / df.h, "c": 1 / df.c}, index=df.index)


def day_boot(rows, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    g = [x.R.values for _, x in rows.groupby(rows.t.dt.floor("D"))]
    return np.array([np.concatenate([g[j] for j in rng.integers(0, len(g), len(g))]).mean() for _ in range(n)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", default=os.path.join(SUITE_DIR, "cache"))
    args = ap.parse_args()
    candles = {c: load_candles(c, args.cache_dir) for c in UNIVERSE}
    funding = {c: load_funding(c, args.cache_dir) for c in UNIVERSE}
    f24 = pd.DataFrame({c: funding[c].rolling(FUNDING_MEAN_BARS).mean() for c in UNIVERSE})
    neg_pct = (-f24).rank(axis=1, pct=True)          # 1.0 = most negative funding
    pos_pct = f24.rank(axis=1, pct=True)             # 1.0 = most positive funding

    rows = []
    for coin in UNIVERSE:
        df = candles[coin]
        lr = np.log(df.c).diff()
        vol = lr.rolling(VOL_BARS).std()
        vpct = vol.rolling(VOL_WINDOW, min_periods=240).rank(pct=True).shift(1)
        comp, loose = vpct <= COMP_PCTILE, vpct > 0.5
        for direction, px, fund, pct, f_sign in (
                ("LONG", df, funding[coin], neg_pct[coin], -1),
                ("SHORT", invert(df), -funding[coin], pos_pct[coin], 1)):
            pct = pct.reindex(df.index)
            f = f24[coin].reindex(df.index)
            crowd = (pct >= CROWDED_PCTILE) & (np.sign(f) == f_sign)   # shorts pay (<0) / longs pay (>0)
            calm = pct < BASELINE_MAX_PCTILE
            brk = px.c > px.h.shift(1).rolling(BOX_BARS).max()
            for label, cond in (("COMP+CROWD", comp & crowd), ("COMP_ONLY", comp & calm),
                                ("CROWD_ONLY", crowd & loose), ("BASE", calm & loose)):
                for r in run_events(px, fund, (brk & cond).fillna(False), label):
                    rows.append({**r, "coin": coin, "dir": direction})
    ev = pd.DataFrame(rows)
    print(f"{len(ev)} breakout trades, {ev.t.min():%Y-%m-%d} -> {ev.t.max():%Y-%m-%d}; R net of costs and funding")
    print(f"{'dir':5s} {'group':11s} {'n':>5s} {'meanR':>7s} {'win%':>5s} {'TP%':>4s} {'edge':>7s} "
          f"{'95% CI':>17s} {'Bonf CI':>17s} {'1st':>7s} {'2nd':>7s}")
    for d in ("LONG", "SHORT"):
        e = ev[ev.dir == d]
        base = e[e.group == "BASE"]
        bb = day_boot(base, seed=1)
        for label in ("COMP+CROWD", "COMP_ONLY", "CROWD_ONLY", "BASE"):
            g = e[e.group == label]
            if len(g) < 5:
                print(f"{d:5s} {label:11s} {len(g):5d}  too few"); continue
            diff = day_boot(g) - bb
            lo, hi = np.percentile(diff, [2.5, 97.5])
            blo, bhi = np.percentile(diff, [100 * 0.025 / HYPOTHESES, 100 * (1 - 0.025 / HYPOTHESES)])
            mid = g.t.sort_values().iloc[len(g) // 2]
            h1 = g[g.t < mid].R.mean() - base[base.t < mid].R.mean()
            h2 = g[g.t >= mid].R.mean() - base[base.t >= mid].R.mean()
            print(f"{d:5s} {label:11s} {len(g):5d} {g.R.mean():+7.3f} {100 * (g.R > 0).mean():5.0f} "
                  f"{100 * (g.outcome == 'TP').mean():4.0f} {g.R.mean() - base.R.mean():+7.3f} "
                  f"[{lo:+.3f},{hi:+.3f}] [{blo:+.3f},{bhi:+.3f}] {h1:+7.3f} {h2:+7.3f}")
    ev.to_csv(os.path.join(SUITE_DIR, "squeeze_compression_study_events.csv"), index=False)


if __name__ == "__main__":
    main()
