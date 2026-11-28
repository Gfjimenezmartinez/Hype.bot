"""Independent look-ahead audit of replayed trades (does not use engine.py).

For every trade of a replayed bot, straight from the raw history pickles:
  1  KNOWN ENTRY   entry_px / (1 +- slippage) must equal the close of a raw bar that had
                   already CLOSED at entry_time (else the replay traded on a future price).
  2  RE-WALK       outcome re-derived on raw 1h bars from the entry: stop first on ties,
                   target, time stop; R gross of costs. Compared with the engine's gross R.
  3  DELAY         the same stop/target levels, but entering 1h and 2h LATER at that bar's
                   close. A real edge decays smoothly; a look-ahead artifact vanishes at once.
  python research/replay/audit.py b2_pullback_in_trend [run_dir]
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
LAB = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, LAB)
from core.paper import SLIPPAGE                                 # noqa: E402
from core.validation import cluster_t                           # noqa: E402

HIST = os.path.join(os.path.expanduser("~"), ".cryptobotslab", "replay", "hist")
RUNS = os.path.join(os.path.expanduser("~"), ".cryptobotslab", "replay", "runs")
_bars = {}


def bars(coin, iv):
    if (coin, iv) not in _bars:
        p = os.path.join(HIST, f"{coin}_{iv}.pkl")
        _bars[(coin, iv)] = pd.read_pickle(p) if os.path.exists(p) else None
    return _bars[(coin, iv)]


def walk(h, side, entry, stop, target, t0, hold_h):
    """Gross R of a trade entered at `entry` at time t0, on raw 1h bars opening at/after t0."""
    risk = abs(entry - stop)
    seg = h[(h.index >= t0) & (h.index < t0 + pd.Timedelta(hours=hold_h))]
    for _, b in seg.iterrows():
        adv, fav = (b["l"], b["h"]) if side > 0 else (b["h"], b["l"])
        if (adv - stop) * side <= 0:
            px = b["o"] if (b["o"] - stop) * side < 0 else stop
            return side * (px - entry) / risk, "stop"
        if target and (fav - target) * side >= 0:
            px = b["o"] if (b["o"] - target) * side > 0 else target
            return side * (px - entry) / risk, "target"
    if seg.empty:
        return np.nan, "no data"
    return side * (seg["c"].iloc[-1] - entry) / risk, "time"


def main(bot, run_dir=None):
    run_dir = run_dir or sorted(d for d in os.listdir(RUNS) if d[:2] == "20")[-1]
    run_dir = run_dir if os.path.isabs(run_dir) else os.path.join(RUNS, run_dir)
    global HIST
    HIST = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(run_dir))), "hist")  # <root>/runs/<stamp> -> <root>/hist
    sys.path.insert(0, os.path.join(LAB, "bots", bot))
    import importlib.util
    spec = importlib.util.spec_from_file_location("b", os.path.join(LAB, "bots", bot, "bot.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    hold = m.CONFIG.get("hold_h", 72)
    out = []
    for book in ("", "shadow"):
        p = os.path.join(run_dir, bot, book, "trades.csv")
        if not os.path.exists(p):
            continue
        tr = pd.read_csv(p, parse_dates=["entry_time", "exit_time"])
        tr = tr[tr["exit_reason"] != "replay end"]
        for _, t in tr.iterrows():
            side = 1 if t["direction"] == "LONG" else -1
            raw_px = t["entry_px"] / (1 + side * SLIPPAGE)
            E = t["entry_time"]
            known = False
            for iv, step in (("15m", "15min"), ("1h", "1h")):
                b = bars(t["coin"], iv)
                if b is None:
                    continue
                closed = b[b.index + pd.Timedelta(step) <= E]
                if len(closed) and abs(closed["c"].iloc[-1] / raw_px - 1) < 1e-9:
                    known = True
                    break
            h = bars(t["coin"], "1h")
            stop, tgt = float(t["init_stop"]), (float(t["target"]) if pd.notna(t["target"]) else None)
            t0 = E.floor("1h")
            r0, why = walk(h, side, t["entry_px"], stop, tgt, t0, hold)
            row = {"book": book or "main", "coin": t["coin"], "E": E, "known_entry": known,
                   "engine_gross_R": t["gross_pnl"] / t["risk_usd"], "rewalk_R": r0, "rewalk_exit": why,
                   "engine_exit": t["exit_reason"]}
            for d in (1, 2):
                k = h[h.index + pd.Timedelta("1h") <= t0 + pd.Timedelta(hours=d)]
                if len(k):
                    e2 = float(k["c"].iloc[-1]) * (1 + side * SLIPPAGE)
                    if (e2 - stop) * side > 0 and (tgt is None or (tgt - e2) * side > 0):
                        row[f"delay{d}h_R"] = walk(h, side, e2, stop, tgt, t0 + pd.Timedelta(hours=d),
                                                   hold - d)[0] * abs(e2 - stop) / abs(t["entry_px"] - stop)
                    else:
                        row[f"delay{d}h_R"] = np.nan        # already stopped or at target before the late entry
            out.append(row)
    df = pd.DataFrame(out)
    print(f"{bot}: {len(df)} closed trades audited ({run_dir})")
    print(f"  1 entry price already known at entry time: {df['known_entry'].mean():.1%}")
    agree = (df["rewalk_exit"].str[:4] == df["engine_exit"].str[:4]).mean()
    print(f"  2 re-walk on raw 1h bars: exit type agrees {agree:.1%}; mean gross R engine "
          f"{df['engine_gross_R'].mean():+.3f} vs re-walk {df['rewalk_R'].mean():+.3f}")
    days = df["E"].dt.date
    for c in ("engine_gross_R", "rewalk_R", "delay1h_R", "delay2h_R"):
        mR, t, n = cluster_t(df[c].values, days.values)
        print(f"  {c:>15}: mean {mR:+.3f}R  t={t:5.2f}  (n={df[c].notna().sum()}, {n} days)")
    if df["E"].dt.year.nunique() > 1:
        for y, g in df.groupby(df["E"].dt.year):
            mR, t, n = cluster_t(g["engine_gross_R"].values, g["E"].dt.date.values)
            print(f"  {y}: {len(g)} trades, mean {mR:+.3f}R t={t:5.2f}, win {(g['engine_gross_R'] > 0).mean():.0%}")
    by = df.groupby(df["E"].dt.to_period("M"))["engine_gross_R"].agg(["size", "mean"]).round(3)
    print("  by month (engine gross R):", by.to_dict("index"))
    return df


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
