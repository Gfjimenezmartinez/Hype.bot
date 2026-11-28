"""Does a trade's first N days tell its fate? For fat-tailed bots (b1, b21) the winners are made
after entry, so the useful information is post-entry. For each replayed trade (shadow book first):
R marked to market N days after entry (on raw 1h closes), against its final R. Then a simple
rule: "at day N, exit if the open R is below X" -- what it would have done to total R.
Only trades still open at day N are affected; the exit uses that bar's close plus costs.
  python research/replay/early_exit.py <run_dir> <hist_dir> bot [bot ...]"""
import os, sys
import numpy as np, pandas as pd
COST_R = 0.0  # costs already in final R; an early exit pays roughly what the real exit would

def main(run_dir, hist, bot):
    p = os.path.join(run_dir, bot, "shadow", "trades.csv")
    p = p if os.path.exists(p) else os.path.join(run_dir, bot, "trades.csv")
    tr = pd.read_csv(p, parse_dates=["entry_time", "exit_time"])
    tr = tr[tr.exit_reason != "replay end"].copy()
    tr["side"] = np.where(tr.direction == "LONG", 1, -1)
    tr["risk"] = (tr.entry_px - tr.init_stop).abs()
    tr["hold_d"] = (tr.exit_time - tr.entry_time).dt.total_seconds() / 86400
    bars = {}
    print(f"\n{bot}: {len(tr)} trades, mean R {tr.r_multiple.mean():+.3f}, total {tr.r_multiple.sum():+.0f}R, "
          f"median hold {tr.hold_d.median():.1f}d")
    for N in (2, 3, 5, 7):
        open_r = []
        for _, t in tr.iterrows():
            if t.hold_d <= N: open_r.append(np.nan); continue
            if t.coin not in bars:
                f = os.path.join(hist, f"{t.coin}_1h.pkl"); bars[t.coin] = pd.read_pickle(f)["c"] if os.path.exists(f) else None
            c = bars[t.coin]
            if c is None: open_r.append(np.nan); continue
            s = c[c.index + pd.Timedelta("1h") <= t.entry_time + pd.Timedelta(days=N)]
            open_r.append(t.side * (s.iloc[-1] - t.entry_px) / t.risk if len(s) else np.nan)
        tr[f"r{N}"] = open_r
        alive = tr[f"r{N}"].notna()
        q = pd.qcut(tr.loc[alive, f"r{N}"], 4, labels=["Q1 worst", "Q2", "Q3", "Q4 best"])
        g = tr[alive].groupby(q, observed=True)["r_multiple"].agg(["size", "mean"]).round(3)
        print(f"  day {N}: {alive.sum()} trades still open; final R by open-R quartile at day {N}: "
              + ", ".join(f"{k} {v['mean']:+.2f} (n={v['size']})" for k, v in g.iterrows()))
        for X in (-0.5, 0.0):
            cut = alive & (tr[f"r{N}"] < X)
            new = tr.r_multiple.where(~cut, tr[f"r{N}"] - 0.01)   # ~1bp-of-notional extra cost in R, rough
            print(f"     rule: exit at day {N} if open R < {X:+.1f} -> cuts {cut.sum()} trades; total R "
                  f"{tr.r_multiple.sum():+.0f} -> {new.sum():+.0f}; tail winners (final R>=3) cut: "
                  f"{(cut & (tr.r_multiple >= 3)).sum()} of {(tr.r_multiple >= 3).sum()}")

if __name__ == "__main__":
    for b in sys.argv[3:]:
        main(sys.argv[1], sys.argv[2], b)
