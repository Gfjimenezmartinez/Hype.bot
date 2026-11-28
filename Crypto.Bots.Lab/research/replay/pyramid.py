"""Add to clear winners: does pyramiding at day N pay for a fat-tailed bot (b1)?

For each replayed trade (shadow book) still open N days after entry: if its open R on the
last CLOSED 1h bar at entry+N days is >= THR, add one more unit of the SAME quantity at that
close (+slippage). The add-on:
  - exits with the original (same exit time and price: channel exit / stop), or
  - earlier at the original ENTRY price if price comes back there first (its protective stop,
    walked on raw 1h bars, stop assumed filled at the level; gap-through uses the bar open).
Costs: taker 4.5bp + slippage 2bp on each side of the add, plus the original trade's funding
rate per hour pro-rated. R is in units of the ORIGINAL trade's risk, so add-on R adds
directly to the trade's R.  Grid over N and THR (robustness: one lucky cell proves nothing).
Then "the clear winners": what final R >= 3 trades look like at entry and at day N.
  python research/replay/pyramid.py <run_dir> <hist_dir> [bot]
"""
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
from core.paper import PERP_TAKER as TAKER_FEE, SLIPPAGE  # noqa: E402
from core.validation import cluster_t  # noqa: E402

_b = {}


def bars(hist, coin):
    if coin not in _b:
        p = os.path.join(hist, f"{coin}_1h.pkl")
        _b[coin] = pd.read_pickle(p) if os.path.exists(p) else None
    return _b[coin]


def load(run_dir, bot):
    p = os.path.join(run_dir, bot, "shadow", "trades.csv")
    p = p if os.path.exists(p) else os.path.join(run_dir, bot, "trades.csv")
    tr = pd.read_csv(p, parse_dates=["entry_time", "exit_time"])
    tr = tr[tr.exit_reason != "replay end"].reset_index(drop=True)
    tr["side"] = np.where(tr.direction == "LONG", 1, -1)
    tr["risk"] = (tr.entry_px - tr.init_stop).abs()
    tr["hold_d"] = (tr.exit_time - tr.entry_time).dt.total_seconds() / 86400
    return tr


def addon(t, h, N, thr):
    """(open R at day N, add-on R in original-risk units, how it exited) or None if no add."""
    T = t.entry_time + pd.Timedelta(days=N)
    if t.exit_time <= T or h is None:
        return None
    closed = h[h.index + pd.Timedelta("1h") <= T]
    if closed.empty:
        return None
    px = float(closed["c"].iloc[-1])
    r_open = t.side * (px - t.entry_px) / t.risk
    if r_open < thr:
        return r_open, None, None
    add_px = px * (1 + t.side * SLIPPAGE)
    seg = h[(h.index >= T.floor("1h")) & (h.index < t.exit_time)]
    out_px, how, out_t = t.exit_px, "with original", t.exit_time
    for ts, b in seg.iterrows():
        adv = b["l"] if t.side > 0 else b["h"]
        if (adv - t.entry_px) * t.side <= 0:                       # back to the original entry
            out_px = b["o"] if (b["o"] - t.entry_px) * t.side < 0 else t.entry_px
            out_px *= (1 - t.side * SLIPPAGE)
            how, out_t = "breakeven stop", ts
            break
    gross = t.side * (out_px - add_px) / t.risk
    fees = TAKER_FEE * (add_px + out_px) / t.risk
    hrs = max((out_t - T).total_seconds() / 3600, 0)
    fund = (t.funding / t.risk_usd) * (hrs / t.hours) if t.hours else 0.0   # funding $ of the original, pro-rated
    return r_open, gross - fees + fund, how


def main(run_dir, hist, bot="b1_trend_donchian"):
    tr = load(run_dir, bot)
    base = tr.r_multiple.sum()
    print(f"{bot}: {len(tr)} trades, total {base:+.0f}R, mean {tr.r_multiple.mean():+.3f}R "
          f"({tr.entry_time.min().date()} .. {tr.exit_time.max().date()})\n")
    grid, keep = [], {}
    for N in (3, 5, 7, 10):
        for thr in (0.5, 1.0, 1.5, 2.0):
            rows = []
            for i, t in tr.iterrows():
                a = addon(t, bars(hist, t.coin), N, thr)
                if a and a[1] is not None:
                    rows.append({"i": i, "day": (t.entry_time + pd.Timedelta(days=N)).date(),
                                 "year": t.entry_time.year, "r_open": a[0], "add_R": a[1], "how": a[2],
                                 "final_R": t.r_multiple})
            d = pd.DataFrame(rows)
            if d.empty:
                continue
            m, tt, nd = cluster_t(d.add_R.values, d.day.values)
            half = d.day >= d.day.iloc[len(d) // 2]
            grid.append({"day": N, "thr_R": thr, "adds": len(d), "mean_add_R": round(m, 3), "t": round(tt, 2),
                         "added_R": round(d.add_R.sum(), 1), "total_R": f"{base:+.0f} -> {base + d.add_R.sum():+.0f}",
                         "BE_stopped_%": round((d.how == "breakeven stop").mean() * 100),
                         "1st_half": round(d.add_R[~half].mean(), 3), "2nd_half": round(d.add_R[half].mean(), 3)})
            keep[(N, thr)] = d
    g = pd.DataFrame(grid)
    print("Add one unit at day N if open R >= thr (add-on R in original-risk units, net of costs):")
    print(g.to_string(index=False))
    pos = (g.mean_add_R > 0).mean()
    print(f"\n{pos:.0%} of the {len(g)} grid cells add R; median cell {g.mean_add_R.median():+.3f}R per add")
    c = keep.get((5, 1.0))
    if c is not None:
        print("\nCentral cell (day 5, +1R) by year:")
        print(c.groupby("year")["add_R"].agg(adds="size", mean="mean", total="sum").round(3).to_string())
        # max drawdown effect on the R curve, trade-ordered by exit
        tr2 = tr.copy()
        tr2["R2"] = tr2.r_multiple + tr2.index.map(c.set_index("i")["add_R"]).fillna(0)
        for col in ("r_multiple", "R2"):
            s = tr2.sort_values("exit_time")[col].cumsum()
            print(f"  {'without' if col == 'r_multiple' else 'with   '} adds: total {s.iloc[-1]:+.0f}R, "
                  f"worst peak-to-trough {(s - s.cummax()).min():+.1f}R")
    winners(run_dir, bot, tr, hist)


def winners(run_dir, bot, tr, hist):
    """What the clear winners (final R >= 3) look like."""
    w = tr.r_multiple >= 3
    print(f"\n=== The clear winners: {w.sum()} trades with final R >= 3 ({w.mean():.1%} of trades) ===")
    print(f"they made {tr.r_multiple[w].sum():+.0f}R; all other {(~w).sum()} trades {tr.r_multiple[~w].sum():+.0f}R")
    print(f"median hold: winners {tr.hold_d[w].median():.0f}d vs others {tr.hold_d[~w].median():.0f}d")
    print("by direction:", tr[w].direction.value_counts().to_dict(), " | all trades:", tr.direction.value_counts().to_dict())
    print("by year:", tr[w].entry_time.dt.year.value_counts().sort_index().to_dict())
    print("coins (top 12):", tr[w].coin.value_counts().head(12).to_dict())
    print("largest:", tr[w].nlargest(8, "r_multiple")[["coin", "direction", "entry_time", "hold_d", "r_multiple"]]
          .assign(entry_time=lambda x: x.entry_time.dt.date, hold_d=lambda x: x.hold_d.round(0), r_multiple=lambda x: x.r_multiple.round(1))
          .to_string(index=False))
    # open R path: when do winners separate?
    for N in (1, 3, 5, 10, 20):
        r = []
        for _, t in tr.iterrows():
            h = bars(hist, t.coin)
            T = t.entry_time + pd.Timedelta(days=N)
            if h is None or t.exit_time <= T:
                r.append(np.nan)
                continue
            s = h[h.index + pd.Timedelta("1h") <= T]["c"]
            r.append(t.side * (s.iloc[-1] - t.entry_px) / t.risk if len(s) else np.nan)
        tr[f"r{N}"] = r
        a = tr[f"r{N}"]
        print(f"  day {N:>2}: winners median open R {a[w].median():+.2f} (all still open: {a[w].notna().sum()}/{w.sum()}); "
              f"others {a[~w].median():+.2f} ({a[~w].notna().sum()} open); "
              f"P(final R >= 3 | open R >= 1) = {(w & (a >= 1)).sum() / max((a >= 1).sum(), 1):.0%}")
    # entry features: standardised difference, winners vs the rest
    sig = pd.read_csv(os.path.join(run_dir, bot, "signals.csv"))
    f = {r["shadow_trade_id"]: json.loads(r["features"]) for _, r in sig.iterrows() if isinstance(r.get("shadow_trade_id"), str)}
    F = pd.DataFrame([f.get(t, {}) for t in tr.trade_id], index=tr.index)
    meta = pd.DataFrame([json.loads(m) if isinstance(m, str) else {} for m in tr.meta], index=tr.index)
    F = pd.concat([F, meta[[c for c in ("atr_pct", "breakout_pct") if c in meta]]], axis=1).apply(pd.to_numeric, errors="coerce")
    d = ((F[w].mean() - F[~w].mean()) / F.std()).dropna().sort_values(key=abs, ascending=False)
    print("\nentry features, winners vs others (standardised mean difference; |d| < 0.2 = negligible):")
    print("  " + ", ".join(f"{k} {v:+.2f}" for k, v in d.head(10).items()))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], *(sys.argv[3:4]))
