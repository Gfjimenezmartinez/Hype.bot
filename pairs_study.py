"""
Pairs / stat-arb walk-forward study (2026-10-20) -- read-only research,
public Hyperliquid candles via vol_breakout_study.load_candles, no orders.

Question: do cointegrated pairs, selected out-of-sample, mean-revert enough
to pay for 4 taker fills? 28_pairs_trading.py exists but was never
walk-forward tested or wired live.

Pre-declared design (fixed before looking at results):
  - 1h bars, ~200 days, the 24-asset reference universe (276 pairs).
  - Every 168 bars (7d): Engle-Granger test on log prices over the trailing
    720 bars (30d). Trade the 5 lowest-p pairs with p < 0.05 and OLS hedge
    ratio beta > 0, for the NEXT 168 bars only (strictly out-of-sample).
  - spread = log A - beta*log B. Entry when it crosses the formation
    window's 10th/90th percentile (long spread below q10, short above q90),
    exit at the formation median, stop if it moves a further
    |entry_q - median| beyond the entry quantile, forced exit at window end.
    One position per pair at a time.
  - P&L per $ gross (legs $1 and $beta): d_spread / (1+beta) minus 4 fills
    x (0.045% taker + 0.02% slippage).
  - Baseline: 5 random beta>0 pairs per window, same rules (multiple-testing
    control: ~14 of 276 pairs pass p<0.05 by chance alone each window).
  - Stats: mean per-trade return, week-clustered bootstrap CI, half split.

Usage: python pairs_study.py --cache-dir <dir used by vol_breakout_study>
"""
import argparse
import itertools
import os

import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import coint

import vol_breakout_study as vbs

SUITE_DIR = os.path.dirname(os.path.abspath(__file__))
FORM_BARS, TRADE_BARS, TOP_K, P_MAX = 720, 168, 5, 0.05
ENTRY_Q, COST_PER_FILL = 0.10, 0.00045 + 0.0002


def trade_window(sa, sb, beta, form, trade):
    """Simulate one pair over one trading window. Returns list of trade returns."""
    s_form = sa.loc[form] - beta * sb.loc[form]
    lo, med, hi = s_form.quantile([ENTRY_Q, 0.5, 1 - ENTRY_Q])
    s = sa.loc[trade] - beta * sb.loc[trade]
    out, pos, entry = [], 0, None
    for t, v in s.items():
        if pos == 0:
            if v <= lo:
                pos, entry, stop = 1, v, lo - (med - lo)
            elif v >= hi:
                pos, entry, stop = -1, v, hi + (hi - med)
            continue
        exit_now = (pos == 1 and (v >= med or v <= stop)) or (pos == -1 and (v <= med or v >= stop))
        if exit_now:
            out.append((t, pos * (v - entry) / (1 + beta) - 4 * COST_PER_FILL))
            pos = 0
    if pos != 0:
        out.append((s.index[-1], pos * (s.iloc[-1] - entry) / (1 + beta) - 4 * COST_PER_FILL))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", default=os.path.join(SUITE_DIR, "cache"))
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    os.makedirs(args.cache_dir, exist_ok=True)
    px = pd.DataFrame({c: vbs.load_candles(c, args.cache_dir).c for c in vbs.UNIVERSE}).dropna()
    logp = np.log(px)
    rng = np.random.default_rng(args.seed)
    pairs = list(itertools.combinations(logp.columns, 2))
    rows = []
    for start in range(FORM_BARS, len(logp) - 1, TRADE_BARS):
        form = logp.index[start - FORM_BARS:start]
        trade = logp.index[start:start + TRADE_BARS]
        tested = []
        for a, b in pairs:
            ya, yb = logp[a].loc[form], logp[b].loc[form]
            beta = np.polyfit(yb.values, ya.values, 1)[0]
            if beta <= 0:
                continue
            try:
                p = coint(ya, yb)[1]
            except Exception:
                continue
            tested.append((p, a, b, beta))
        chosen = sorted([x for x in tested if x[0] < P_MAX])[:TOP_K]
        rand = [tested[i] for i in rng.choice(len(tested), size=min(TOP_K, len(tested)), replace=False)]
        for group, sel in (("cointegrated", chosen), ("random", rand)):
            for p, a, b, beta in sel:
                for t, r in trade_window(logp[a], logp[b], beta, form, trade):
                    rows.append({"window": trade[0], "t": t, "pair": f"{a}/{b}", "p": p,
                                 "beta": beta, "ret": r, "group": group})
        print(f"  {trade[0]:%Y-%m-%d}: {sum(x[0] < P_MAX for x in tested)}/{len(tested)} pairs p<{P_MAX}"
              f"  picked {[f'{a}/{b}' for _, a, b, _ in chosen]}")

    ev = pd.DataFrame(rows)
    ev.to_csv(os.path.join(SUITE_DIR, "pairs_study_events.csv"), index=False)
    mid = ev.window.min() + (ev.window.max() - ev.window.min()) / 2
    print()
    for g, e in ev.groupby("group"):
        weeks = [w.ret.values for _, w in e.groupby("window")]
        boots = [np.concatenate([weeks[j] for j in rng.integers(0, len(weeks), len(weeks))]).mean()
                 for _ in range(2000)]
        lo, hi = np.percentile(boots, [2.5, 97.5])
        print(f"{g:13s} trades={len(e):4d}  mean={e.ret.mean() * 100:+.3f}%/trade  "
              f"95%CI[{lo * 100:+.3f},{hi * 100:+.3f}]  half1={e[e.window < mid].ret.mean() * 100:+.3f} "
              f"half2={e[e.window >= mid].ret.mean() * 100:+.3f}  win={(e.ret > 0).mean():.2f}  "
              f"gross_mean={(e.ret + 4 * COST_PER_FILL).mean() * 100:+.3f}%")


if __name__ == "__main__":
    main()
