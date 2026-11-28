"""Leader vs depositor vs copy, for every copy bot (b34-b43). Read-only.

For each leader, since its copy bot's first equity row:
  leader %     the leader's own perp P&L over the period / its equity at the start
               (P&L-based, so deposits and withdrawals into the account don't count)
  deposit %    what $10k deposited in the vault would have made: leader % less the
               vault leader's 10% profit share on gains (vaults only; accounts can't
               take deposits)
  copy %       our copy bot's equity change (lag, taker fees, the lab's leverage caps)
  copy gap     copy % - leader %: the cost of copying instead of being the leader
               (or depositing), plus the effect of the 1x/3x leverage caps

Run:  python research/copytrade/compare.py           (writes research/copytrade/out/compare_<date>.md)
"""
import os
import time
from datetime import datetime

import pandas as pd
import requests

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA = os.path.join(os.path.expanduser("~"), ".cryptobotslab", "data")
URL = "https://api.hyperliquid.xyz/info"
PROFIT_SHARE = 0.10


def leader_return(addr, start):
    """Leader perp P&L since `start` / account value at start, from the `portfolio` histories."""
    p = dict(requests.post(URL, json={"type": "portfolio", "user": addr}, timeout=60).json())
    days = (pd.Timestamp.utcnow().tz_localize(None) - start).days
    for window in (("perpDay", "day") if days < 1 else ("perpWeek", "week") if days < 7 else
                   ("perpMonth", "month") if days < 30 else ("perpAllTime", "allTime")):
        h = p.get(window) or {}
        if h.get("pnlHistory"):
            break
    pnl = pd.Series({pd.Timestamp(t, unit="ms"): float(v) for t, v in h["pnlHistory"]}).sort_index()
    av = pd.Series({pd.Timestamp(t, unit="ms"): float(v) for t, v in h["accountValueHistory"]}).sort_index()
    before = pnl[pnl.index <= start]
    if before.empty:                      # window starts after our start: use its first point
        before = pnl.iloc[:1]
    p0, a0 = float(before.iloc[-1]), float(av[av.index <= before.index[-1]].iloc[-1])
    return (float(pnl.iloc[-1]) - p0) / a0 if a0 > 0 else None


def main():
    sel = pd.read_csv(os.path.join(ROOT, "research", "copytrade", "selected_2026-11-28.csv"))
    rows = []
    for bot, addr, label in zip(sel.bot, sel.leader, sel.label):
        eq_path = os.path.join(DATA, bot, "equity.csv")
        if not os.path.exists(eq_path):
            continue
        eq = pd.read_csv(eq_path, parse_dates=["time"])
        start, e1 = eq.time.iloc[0], float(eq.equity.iloc[-1])
        try:
            lr = leader_return(addr, start)
        except Exception as e:
            lr = None
            print(f"{bot}: leader history failed: {e}")
        time.sleep(12)                    # study budget: ~20 weight per call
        vault = label.startswith("vault")
        dep = None if (lr is None or not vault) else (lr * (1 - PROFIT_SHARE) if lr > 0 else lr)
        cp = e1 / 10_000 - 1
        rows.append({"bot": bot, "leader": label, "since": f"{start:%m-%d %H:%M}",
                     "days": round((eq.time.iloc[-1] - start).total_seconds() / 86400, 1),
                     "leader_%": None if lr is None else round(100 * lr, 2),
                     "deposit_%": None if dep is None else round(100 * dep, 2),
                     "copy_%": round(100 * cp, 2),
                     "copy_gap_pp": None if lr is None else round(100 * (cp - lr), 2)})
    df = pd.DataFrame(rows)
    pd.set_option("display.width", 200)
    print(df.to_string(index=False))
    out = os.path.join(ROOT, "research", "copytrade", "out")
    os.makedirs(out, exist_ok=True)
    path = os.path.join(out, f"compare_{datetime.now():%Y-%m-%d_%H%M}.md")
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"# Leader vs depositor vs copy — {datetime.now():%Y-%m-%d %H:%M}\n\n")
        cols = list(df.columns)
        f.write("| " + " | ".join(cols) + " |\n|" + "---|" * len(cols) + "\n")
        for _, r in df.iterrows():
            f.write("| " + " | ".join("" if pd.isna(v) else str(v) for v in r.values) + " |\n")
        f.write("\nleader % = leader's own perp P&L / its equity at the start; deposit % = leader % less the "
                "10% profit share (vaults only); copy % = our bot; copy gap = copy - leader.\n")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
