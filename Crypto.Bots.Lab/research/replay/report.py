"""Ranked report for one replay run (research/replay/run_replay.py).

Per book (main and shadow): daily equity returns -> Sharpe (per day and annualised), PSR,
DEFLATED Sharpe against the best of N useless strategies (N = every book in the run), max
drawdown, trade count, mean R with a day-clustered t. Benjamini-Hochberg across all books.

  EDGE      deflated Sharpe >= 0.95 (survives the multiple-testing haircut)
  MAYBE     PSR >= 0.90 but not deflated -- keep running live, do not trust yet
  NO EDGE   neither
  LOSES     PSR <= 0.10 (reliably negative) -- retirement candidate, user decides

Fidelity: over the days where the bot also ran LIVE, replayed signals are matched to live
signals (same coin and direction within one cycle). A low match rate means the replay is
not reproducing the bot and its row should not be trusted.
"""
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
LAB = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, LAB)
from core.validation import (benjamini_hochberg, cluster_t, deflated_sharpe,  # noqa: E402
                             probabilistic_sharpe, sharpe, two_sided_p)

LIVE = os.path.join(os.path.expanduser("~"), ".cryptobotslab", "data")
OUT = os.path.join(HERE, "out")
CYCLE_S = {"5m": 300, "15m": 900, "1h": 3600, "4h": 14400, "1d": 86400}


def book_stats(d):
    eq_p, tr_p = os.path.join(d, "equity.csv"), os.path.join(d, "trades.csv")
    if not os.path.exists(eq_p):
        return None
    eq = pd.read_csv(eq_p, parse_dates=["time"]).set_index("time")["equity"]
    daily = eq.resample("1D").last().dropna()
    r = daily.pct_change().dropna().values
    tr = pd.read_csv(tr_p, parse_dates=["entry_time"]) if os.path.exists(tr_p) else pd.DataFrame()
    R = pd.to_numeric(tr["r_multiple"], errors="coerce") if len(tr) else pd.Series(dtype=float)
    mR, tR, _ = cluster_t(R.values, tr["entry_time"].dt.date.values) if R.notna().sum() >= 3 else (np.nan, np.nan, 0)
    peak = daily.cummax()
    sr = sharpe(r)
    return {"days": len(r), "ret_pct": round((daily.iloc[-1] / daily.iloc[0] - 1) * 100, 2) if len(daily) else np.nan,
            "sharpe_ann": round(sr * np.sqrt(365), 2), "psr": probabilistic_sharpe(r), "_r": r,
            "max_dd_pct": round(((daily / peak) - 1).min() * 100, 2) if len(daily) else np.nan,
            "trades": len(tr), "win_pct": round((R > 0).mean() * 100, 1) if len(tr) else np.nan,
            "mean_R": round(mR, 3) if np.isfinite(mR) else np.nan, "t_R": round(tR, 2) if np.isfinite(tR) else np.nan,
            "p": two_sided_p(sr * np.sqrt(len(r)), len(r) - 1) if len(r) > 2 else 1.0}


def fidelity(name, run_dir):
    """(matched, replay_n, live_n) over the overlap of the live record and the replay."""
    lp, rp = os.path.join(LIVE, name, "signals.csv"), os.path.join(run_dir, name, "signals.csv")
    if not (os.path.exists(lp) and os.path.exists(rp)):
        return None
    live, rep = pd.read_csv(lp, parse_dates=["time"]), pd.read_csv(rp, parse_dates=["time"])
    live = live[~live["coin"].astype(str).str.startswith("@")]
    if live.empty or rep.empty:
        return None
    try:
        import importlib.util
        spec = importlib.util.spec_from_file_location("b", os.path.join(LAB, "bots", name, "bot.py"))
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        tol = pd.Timedelta(seconds=CYCLE_S[m.CONFIG["cycle"]])
    except Exception:
        tol = pd.Timedelta("1h")
    # live runs seconds-to-minutes after the bar close the replay uses, so allow one cycle
    lo, hi = live["time"].min() - tol, rep["time"].max() + tol
    live, rep = live[live["time"].between(lo, hi)], rep[rep["time"].between(lo, hi)]
    if live.empty:
        return None
    used, hit = set(), 0
    for _, s in live.iterrows():
        c = rep[(rep["coin"] == s["coin"]) & (rep["direction"] == s["direction"]) &
                ((rep["time"] - s["time"]).abs() <= tol)]
        c = c[~c.index.isin(used)]
        if len(c):
            used.add(c.index[0])
            hit += 1
    return hit, len(rep), len(live)


def verdict(row):
    if row["dsr"] >= 0.95:
        return "EDGE"
    if row["psr"] >= 0.90:
        return "MAYBE"
    if row["psr"] <= 0.10:
        return "LOSES"
    return "NO EDGE"


def main(run_dir):
    with open(os.path.join(run_dir, "run.json"), encoding="utf-8") as f:
        run = json.load(f)
    rows = []
    for b in run["bots"]:
        name = b["bot"]
        for book, d in (("main", os.path.join(run_dir, name)), ("shadow", os.path.join(run_dir, name, "shadow"))):
            s = book_stats(d)
            if s is None or s["days"] < 10:
                continue
            rows.append({"bot": name, "book": book, **s})
    if not rows:
        print("no books with >= 10 days")
        return
    n_trials = len(rows)
    for r in rows:
        r["dsr"] = deflated_sharpe(r.pop("_r"), n_trials)
    disc = benjamini_hochberg([r["p"] for r in rows], q=0.10)
    for r, ok in zip(rows, disc):
        r["bh_10"] = "yes" if ok else ""
        r["verdict"] = verdict(r)
    df = pd.DataFrame(rows).sort_values("dsr", ascending=False)
    fid = {}
    for name in df["bot"].unique():
        f = fidelity(name, run_dir)
        fid[name] = f"{f[0]}/{f[2]} live ({f[1]} replayed)" if f else "no live overlap"
    df["fidelity"] = df["bot"].map(fid)
    for c in ("psr", "dsr"):
        df[c] = df[c].round(3)
    df["p"] = df["p"].round(4)
    stamp = os.path.basename(run_dir.rstrip("/\\"))
    os.makedirs(OUT, exist_ok=True)
    lines = [f"# Replay report {stamp}", "",
             f"{len(run['bots'])} bots replayed, {n_trials} books graded (deflated Sharpe uses N = {n_trials}).",
             "Frozen rules, live paper broker (taker 4.5bp + 2bp slippage, real funding), no tuning.",
             "Caveats: today's universe (survivorship); exits on 15m/1h bars (stop wins ties -> conservative);",
             "no OI history; ML off. Fidelity = live signals the replay reproduced over the overlap.", "",
             "| bot | book | days | return % | Sharpe (ann.) | PSR | deflated | max DD % | trades | win % | mean R | t(R) | BH 10% | verdict | fidelity |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(str(r[c]) for c in ("bot", "book", "days", "ret_pct", "sharpe_ann", "psr", "dsr",
                                                          "max_dd_pct", "trades", "win_pct", "mean_R", "t_R", "bh_10",
                                                          "verdict", "fidelity")) + " |")
    errs = [(b["bot"], b["errors"]) for b in run["bots"] if b.get("errors")]
    if errs:
        lines += ["", "## Replay errors (first of each bot)"] + [f"- {n}: {e[0]}" for n, e in errs]
    lines += ["", "## Not replayable"] + [f"- {k}: {v}" for k, v in run["skipped"].items()]
    text = "\n".join(lines)
    with open(os.path.join(OUT, f"report_{stamp}.md"), "w", encoding="utf-8") as f:
        f.write(text)
    print(text)


if __name__ == "__main__":
    runs = os.path.join(os.path.expanduser("~"), ".cryptobotslab", "replay", "runs")
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(runs, sorted(os.listdir(runs))[-1]))
