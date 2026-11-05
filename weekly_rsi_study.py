"""
Weekly-RSI study (2026-11-04) -- read-only research, public Hyperliquid
info API (daily candles, cached by vol_bands_study.py), no orders.

Question (user): is weekly RSI a tradeable signal on our perps?

Prior evidence: RSI rotation (cross-sectional, 10/29) was ~0. This tests
the time-series version on each coin's own weekly RSI.

Pre-declared design (fixed before looking at results):
  Weekly bars: daily bars resampled to weeks ending Sunday (UTC); only
    completed weeks are used. RSI = Wilder RSI(14) on weekly closes.
  Signals (on the week's close, entered at Monday's daily open):
    oversold_reversal   LONG   RSI crosses up through 30
    overbought_reversal SHORT  RSI crosses down through 70
    trend_up            LONG   RSI crosses up through 50
    trend_down          SHORT  RSI crosses down through 50
  Trade (simulated on daily bars): stop 2.5 x daily ATR14 (2-35% allowed),
    target 2R, time stop 28 days, stop before target inside a bar, cost
    0.065% per side in R, one open trade per coin per rule.
  Universe: every perp with >= $3M 24h volume now, full listing history.
  Baseline: 5 random daily bars per event, same coin/direction/stop/rules.
  4 hypotheses -> Bonferroni on the day-clustered bootstrap CI of the edge.

Usage: python weekly_rsi_study.py [--cache-dir DIR]
"""
import argparse
import os
import tempfile

import numpy as np
import pandas as pd

import chart_pattern_study as cps
import vol_bands_study as vbs

RSI_N, STOP_ATR, TARGET_R, HOLD = 14, 2.5, 2.0, 28
RISK = (0.02, 0.35)
N_BASELINE = 5
WARMUP = 30
RULES = {"oversold_reversal": (30, 1), "overbought_reversal": (70, -1), "trend_up": (50, 1), "trend_down": (50, -1)}


def wilder_rsi(close, n=RSI_N):
    d = close.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    return 100 - 100 / (1 + up / dn)


def weekly_signals(df):
    """Yields (daily index of the week's last bar, rule)."""
    wk = df.c.resample("W-SUN").last()
    counts = df.c.resample("W-SUN").count()
    wk = wk[counts == 7]                       # completed weeks only
    rsi = wilder_rsi(wk)
    for k in range(1, len(rsi)):
        a, b = rsi.iloc[k - 1], rsi.iloc[k]
        if np.isnan(a) or np.isnan(b):
            continue
        t = df.index.get_loc(rsi.index[k])
        for rule, (lvl, side) in RULES.items():
            if (side == 1 and a < lvl <= b) or (side == -1 and a > lvl >= b):
                yield t, rule


def run_coin(coin, df, rng):
    o, h, l, c = df.o.values, df.h.values, df.l.values, df.c.values
    atr = vbs._atr(df, 14).values
    busy = {r: -1 for r in RULES}
    rows = []
    for t, rule in weekly_signals(df):
        side = RULES[rule][1]
        if t <= busy[rule] or t + 1 >= len(o) or np.isnan(atr[t]) or t < WARMUP:
            continue
        stop_pct = STOP_ATR * atr[t] / o[t + 1]
        if not (RISK[0] <= stop_pct <= RISK[1]):
            continue
        R, j = vbs.simulate(o, h, l, c, t, side, stop_pct, TARGET_R, HOLD)
        if R is None or len(c) - HOLD - 2 <= WARMUP:
            continue
        busy[rule] = j
        base = [vbs.simulate(o, h, l, c, int(b), side, stop_pct, TARGET_R, HOLD)[0]
                for b in rng.integers(WARMUP, len(c) - HOLD - 2, N_BASELINE)]
        base = [x for x in base if x is not None]
        rows.append({"coin": coin, "t": df.index[t], "rule": rule, "R": R,
                     "base_R": float(np.mean(base)) if base else np.nan})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", default=os.path.join(tempfile.gettempdir(), "pattern_study_cache"))
    args = ap.parse_args()
    os.makedirs(args.cache_dir, exist_ok=True)
    coins = cps.universe()
    rng = np.random.default_rng(0)
    rows = []
    for coin in coins:
        try:
            df = vbs.load_daily(coin, args.cache_dir)
        except Exception as e:
            print(f"  {coin}: skipped ({e})")
            continue
        if len(df) >= 200:
            rows += run_coin(coin, df, rng)
    ev = pd.DataFrame(rows).dropna(subset=["base_R"])
    if ev.empty:
        print("no events"); return
    ev["edge"] = ev.R - ev.base_R
    print(f"{len(coins)} perps, {len(ev)} events, {ev.t.min():%Y-%m-%d} -> {ev.t.max():%Y-%m-%d}. "
          f"Bonferroni over {len(RULES)}.")
    print(f"{'rule':20s} {'n':>4s} {'meanR':>7s} {'win%':>5s} {'baseR':>7s} {'edge':>7s} "
          f"{'95% CI':>17s} {'Bonf CI':>17s} {'1st half':>8s} {'2nd half':>8s}")
    for rule, g in ev.groupby("rule"):
        ci, bci = cps.boot(g, "edge"), cps.boot(g, "edge", alpha=0.05 / len(RULES))
        mid = g.t.sort_values().iloc[len(g) // 2]
        h1, h2 = g[g.t < mid].edge.mean(), g[g.t >= mid].edge.mean()
        flag = "  PASS" if bci[0] > 0 else ("  NEG" if bci[1] < 0 else "")
        print(f"{rule:20s} {len(g):4d} {g.R.mean():+7.3f} {100 * (g.R > 0).mean():5.0f} {g.base_R.mean():+7.3f} "
              f"{g.edge.mean():+7.3f} [{ci[0]:+.3f},{ci[1]:+.3f}] [{bci[0]:+.3f},{bci[1]:+.3f}] "
              f"{h1:+8.3f} {h2:+8.3f}{flag}")
    ev.to_csv(os.path.join(args.cache_dir, "weekly_rsi_events.csv"), index=False)


if __name__ == "__main__":
    main()
