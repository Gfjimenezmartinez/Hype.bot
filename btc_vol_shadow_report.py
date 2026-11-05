"""
Grades shadow_btc_vol_log.csv (2026-11-04) -- read-only, public Hyperliquid
info API, no orders.

Each logged entry is matched to its exchange round trip (same matching as
er_shadow_report.py); positions with manual adds are excluded as `mixed`.
Then: net P&L by BTC-vol tercile, and actual vs vol-targeted total
(net x would_size_mult, multipliers renormalized to mean 1 so the test is
allocation across trades, not just more or less total size).

Usage: python btc_vol_shadow_report.py [--profile main]
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

from er_shadow_report import SUITE_DIR, _round_trips


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", default="main")
    args = ap.parse_args()
    cfg = "config.json" if args.profile == "main" else f"config.{args.profile}.json"
    address = json.load(open(os.path.join(SUITE_DIR, cfg)))["account_address"]
    log_name = ("shadow_btc_vol_log.csv" if args.profile == "main"
                else f"{args.profile}_shadow_btc_vol_log.csv")
    log = pd.read_csv(os.path.join(SUITE_DIR, log_name))
    log["ts_ms"] = pd.to_datetime(log["timestamp"]).astype("int64") // 10**6

    trips = _round_trips(address, int(log["ts_ms"].min()) - 60_000)
    nets, kinds = [], []
    for _, r in log.iterrows():
        m = trips[(trips["coin"] == r["coin"]) & (trips["t0"] >= r["ts_ms"] - 60_000)
                  & (trips["t0"] <= r["ts_ms"] + 600_000)] if not trips.empty else trips
        if m.empty:
            nets.append(None); kinds.append("unfilled/open")
        else:
            t = m.iloc[0]
            nets.append(t["net"]); kinds.append("mixed" if t["manual"] else "bot")
    log["net"], log["kind"] = nets, kinds
    g = log[log["kind"] == "bot"].copy()
    print(f"{len(log)} logged entries -> {len(g)} graded bot-only round trips "
          f"({(log['kind'] == 'mixed').sum()} mixed w/ manual adds, "
          f"{(log['kind'] == 'unfilled/open').sum()} unfilled or still open)\n")
    if len(g) < 6:
        print("too few graded trades yet")
        return
    g["vol"] = pd.qcut(g["btc_vol_ratio"], 3, labels=["calm", "mid", "high vol"])
    print(g.groupby("vol", observed=True).net
          .agg(n="count", total="sum", mean="mean", win=lambda s: (s > 0).mean()).round(2).to_string())
    w = g["would_size_mult"] / g["would_size_mult"].mean()
    diff = (w * g["net"] - g["net"]).values
    rng = np.random.default_rng(0)
    boots = [diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(4000)]
    print(f"\nactual total {g['net'].sum():+.2f}  vol-targeted {(w * g['net']).sum():+.2f}  "
          f"per-trade diff {diff.mean():+.3f} 90% CI [{np.percentile(boots, 5):+.3f},{np.percentile(boots, 95):+.3f}]")
    h = len(diff) // 2
    print(f"halves {diff[:h].mean():+.3f} / {diff[h:].mean():+.3f}  (promote only if both > 0 and CI excludes 0)")


if __name__ == "__main__":
    main()
