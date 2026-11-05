"""
Peer-pairs divergence study (2026-10-29) -- read-only research, public
Hyperliquid info API, no orders.

Question (user): trade divergence between economically linked pairs --
BTC/ETH and Layer-1 peers (SOL/ETH, AVAX/SOL, ...). The 10/20 pairs study
picked pairs by cointegration p-value out of 276 and found them no better
than random pairs. This tests the other approach: a SMALL, FIXED list of
pairs chosen in advance for economic reasons, with no statistical selection.

Pre-declared design (fixed before looking at results, to avoid forking):
  Pairs (A/B): BTC/ETH, ETH/SOL, SOL/AVAX, SOL/SUI, SUI/APT, SOL/NEAR,
    AVAX/NEAR, ADA/DOT.
  Hedge: beta = OLS slope of A's hourly log returns on B's over the trailing
    720 bars, refit every 24 bars, past data only. Clipped to [0.3, 3].
  Spread: cumulative beta-hedged residual return, r_A - beta*r_B summed.
    z = (spread - its 168-bar mean) / its 168-bar std, both lagged one bar.
  Trade (reversion): on a fresh cross of |z| >= 2, short the rich leg / long
    the cheap leg (legs $1 and $beta). Exit when z crosses 0, stop at
    |z| >= 4, time stop 72 bars. One position per pair at a time.
    P&L per $ gross = (side*(r_A - beta*r_B)) / (1 + beta), minus 4 fills x
    0.065% (taker + slippage).
  Baseline: for every trade, 5 random bars on the same pair, same direction,
    held for the same number of bars. Edge = trade minus its baselines.
  Stats: day-clustered bootstrap CI, first/second-half split. Hypotheses: 8
    pairs + pooled = 9 -> Bonferroni 0.05/9.

Usage: python pairs_peers_study.py [--cache-dir DIR]
"""
import argparse
import os
import tempfile

import numpy as np
import pandas as pd

from chart_pattern_study import boot, load

PAIRS = [("BTC", "ETH"), ("ETH", "SOL"), ("SOL", "AVAX"), ("SOL", "SUI"), ("SUI", "APT"),
         ("SOL", "NEAR"), ("AVAX", "NEAR"), ("ADA", "DOT")]
BETA_BARS, REFIT, Z_BARS = 720, 24, 168
ENTRY_Z, STOP_Z, HOLD = 2.0, 4.0, 72
COST = 4 * (0.00045 + 0.0002)
N_BASELINE = 5
HYPOTHESES = 9


def rolling_beta(ra, rb):
    beta = pd.Series(np.nan, index=ra.index)
    for i in range(BETA_BARS, len(ra), REFIT):
        a, b = ra.iloc[i - BETA_BARS:i], rb.iloc[i - BETA_BARS:i]
        ok = a.notna() & b.notna()
        if ok.sum() < BETA_BARS // 2:
            continue
        beta.iloc[i] = np.clip(np.cov(a[ok], b[ok])[0, 1] / b[ok].var(), 0.3, 3.0)
    return beta.ffill()


def pnl(ra, rb, beta, i, j, side):
    """Return per $ gross from the close of bar i to the close of bar j, beta fixed at entry."""
    b = beta[i]
    return side * (ra[i + 1:j + 1].sum() - b * rb[i + 1:j + 1].sum()) / (1 + b) - COST


def study_pair(a, b, cache_dir, rng):
    pa, pb = load(a, cache_dir).c, load(b, cache_dir).c
    px = pd.concat([pa, pb], axis=1, keys=[a, b]).dropna()
    r = np.log(px).diff()
    beta = rolling_beta(r[a], r[b])
    resid = (r[a] - beta * r[b]).fillna(0.0)
    spread = resid.cumsum()
    m, s = spread.rolling(Z_BARS).mean().shift(1), spread.rolling(Z_BARS).std().shift(1)
    z = ((spread - m) / s).values
    ra, rb, bv = np.nan_to_num(r[a].values), np.nan_to_num(r[b].values), beta.values
    n, rows, i = len(z), [], BETA_BARS + Z_BARS
    valid = np.flatnonzero(~np.isnan(z) & ~np.isnan(bv))
    valid = valid[valid < n - HOLD - 1]
    while i < n - 2:
        if np.isnan(z[i]) or np.isnan(z[i - 1]) or np.isnan(bv[i]) or not (abs(z[i]) >= ENTRY_Z > abs(z[i - 1])):
            i += 1
            continue
        side = -np.sign(z[i])                     # z high = A rich vs B -> short the spread
        j = i + 1
        while j < min(i + HOLD, n - 1):
            if np.sign(z[j]) != np.sign(z[i]) or abs(z[j]) >= STOP_Z:
                break
            j += 1
        x = pnl(ra, rb, bv, i, j, side)
        base = [pnl(ra, rb, bv, k, k + (j - i), side) for k in rng.choice(valid, N_BASELINE, replace=False)]
        rows.append({"pair": f"{a}/{b}", "t": px.index[i], "side": side, "bars": j - i, "x": x,
                     "base": float(np.mean(base)), "stopped": abs(z[j]) >= STOP_Z})
        i = j + 1
    return rows


def _fmt(ci):
    return f"[{ci[0]:+.3f},{ci[1]:+.3f}]"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", default=os.path.join(tempfile.gettempdir(), "pattern_study_cache"))
    args = ap.parse_args()
    os.makedirs(args.cache_dir, exist_ok=True)
    rng = np.random.default_rng(3)
    rows = []
    for a, b in PAIRS:
        try:
            rows += study_pair(a, b, args.cache_dir, rng)
        except Exception as e:
            print(f"  {a}/{b}: skipped ({e})")
    ev = pd.DataFrame(rows)
    ev["x"], ev["base"] = 100 * ev.x, 100 * ev.base
    ev["edge"] = ev.x - ev.base
    print(f"{len(ev)} trades, {ev.t.min():%Y-%m-%d} -> {ev.t.max():%Y-%m-%d}; % per $ gross per trade, net of 4 fills")
    print(f"{'pair':10s} {'n':>4s} {'mean':>7s} {'win%':>5s} {'stop%':>5s} {'bars':>5s} {'base':>7s} {'edge':>7s} "
          f"{'95% CI':>17s} {'Bonf CI':>17s} {'1st':>7s} {'2nd':>7s}")
    groups = list(ev.groupby("pair")) + [("POOLED", ev)]
    for name, g in groups:
        mid = g.t.sort_values().iloc[len(g) // 2]
        print(f"{name:10s} {len(g):4d} {g.x.mean():+7.3f} {100 * (g.x > 0).mean():5.0f} {100 * g.stopped.mean():5.0f} "
              f"{g.bars.mean():5.1f} {g.base.mean():+7.3f} {g.edge.mean():+7.3f} {_fmt(boot(g, 'edge')):>17s} "
              f"{_fmt(boot(g, 'edge', alpha=0.05 / HYPOTHESES)):>17s} "
              f"{g[g.t < mid].edge.mean():+7.3f} {g[g.t >= mid].edge.mean():+7.3f}")
    ev.to_csv(os.path.join(args.cache_dir, "pairs_peers_events.csv"), index=False)


if __name__ == "__main__":
    main()
