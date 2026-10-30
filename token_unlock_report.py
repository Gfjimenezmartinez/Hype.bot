"""
Grades shadow_token_unlock_log.csv (2026-10-22) -- read-only, public
Hyperliquid info API, no orders. Written 2026-10-28: the shadow log had no
reader, though it was due to be graded at the 11/3 review.

Two views:
  1. Real fills: each logged entry matched to its exchange round trip (same
     matching as er_shadow_report.py), net P&L (closedPnl - fees) split by
     would_dampen (LONG into a big cliff) / would_favor (SHORT into one) /
     neither. Positions with manual adds are excluded as `mixed`.
  2. The hypothesis itself: signed price move from the logged entry to the
     unlock date's daily close, for rows with a qualifying cliff. The study
     behind the shadow found -2% to -4% pre-unlock drift for >= 2% cliffs, so
     LONGs should lose and SHORTs gain here if it holds.

Usage: python token_unlock_report.py [--profile main]
"""
import argparse
import json
import os

import pandas as pd

from er_shadow_report import SUITE_DIR, _post, _round_trips


def _close_on(coin, day):
    """Daily close for `coin` on `day` (YYYY-MM-DD), or None if not yet closed."""
    start = int(pd.Timestamp(day).timestamp() * 1000)
    rows = _post({"type": "candleSnapshot",
                  "req": {"coin": coin, "interval": "1d", "startTime": start, "endTime": start + 86_400_000}})
    if not rows or pd.Timestamp(day) + pd.Timedelta(days=1) > pd.Timestamp.utcnow().tz_localize(None):
        return None
    return float(rows[0]["c"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", default="main")
    args = ap.parse_args()
    cfg = "config.json" if args.profile == "main" else f"config.{args.profile}.json"
    address = json.load(open(os.path.join(SUITE_DIR, cfg)))["account_address"]
    log_name = ("shadow_token_unlock_log.csv" if args.profile == "main"
                else f"{args.profile}_shadow_token_unlock_log.csv")
    log = pd.read_csv(os.path.join(SUITE_DIR, log_name))
    log["ts_ms"] = pd.to_datetime(log["timestamp"]).astype("int64") // 10**6
    log["flag"] = ["dampen" if d is True or d == "True" else "favor" if f is True or f == "True" else "none"
                   for d, f in zip(log["would_dampen"], log["would_favor"])]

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
    graded = log[log["kind"] == "bot"]
    print(f"{len(log)} logged entries -> {len(graded)} graded bot-only round trips "
          f"({(log['kind'] == 'mixed').sum()} mixed w/ manual adds, "
          f"{(log['kind'] == 'unfilled/open').sum()} unfilled or still open)\n")
    if not graded.empty:
        print(graded.groupby(["flag", "direction"]).net
              .agg(n="count", total="sum", mean="mean", win=lambda s: (s > 0).mean()).round(2).to_string())
        damp = graded[graded["flag"] == "dampen"]
        print(f"\ndampen rule would have touched {len(damp)} LONGs: net {damp.net.sum():+.2f} "
              f"(negative = losses it would have reduced)")

    cliffs = log[log["flag"] != "none"].dropna(subset=["unlock_date"]).drop_duplicates(["coin", "unlock_date"])
    print(f"\nPre-unlock drift, {len(cliffs)} distinct qualifying cliffs (entry -> unlock-day close):")
    for _, r in cliffs.iterrows():
        close = _close_on(r["coin"], r["unlock_date"])
        if close is None:
            print(f"  {r['coin']:8s} {r['unlock_date']}  not reached yet")
            continue
        move = close / float(r["entry"]) - 1
        print(f"  {r['coin']:8s} {r['unlock_date']}  {r['pct_supply']:.1f}% supply  move {move:+.2%}  "
              f"({'supports' if move < 0 else 'against'} the drift)")


if __name__ == "__main__":
    main()
