"""
Real P&L of the live alt-strategy packages (alt_executor.py), 2026-10-20 --
read-only, public Hyperliquid info API, no orders.

Attribution: alt_executor never shares a coin with the main book (see
owned_coins()), so every fill on a package's coins inside its
[opened_at, closed_at] window belongs to that package. That keeps alt
results out of the main bot's record and out of manual-trade attribution
(the 10/20 review's FIFO lot method would otherwise count alt IOC fills as
"bot"). Perp legs: closedPnl - fees. Spot legs: sell proceeds - buy cost -
fees (spot fills carry no closedPnl). Funding-carry packages also add the
funding received on the perp leg.

Usage: python alt_pnl_report.py [--profile main]
"""
import argparse
import json
import os
import time

import pandas as pd

import alt_executor
import alt_strategy_data as data

SUITE_DIR = os.path.dirname(os.path.abspath(__file__))
WINDOW_PAD_MS = 120_000


def _address(profile):
    cfg = "config.json" if profile == "main" else f"config.{profile}.json"
    with open(os.path.join(SUITE_DIR, cfg)) as f:
        return json.load(f)["account_address"]


def _fills(address, start_ms):
    out, t = [], start_ms
    while True:
        batch = data.info({"type": "userFillsByTime", "user": address, "startTime": t, "aggregateByTime": True})
        out += batch
        if len(batch) < 2000:
            return out
        t = batch[-1]["time"] + 1


def package_pnl(pkg, fills, funding):
    """Pure: realized P&L of one package from the account's fills/funding."""
    t0 = int(pkg["opened_at"] * 1000) - WINDOW_PAD_MS
    t1 = int((pkg.get("closed_at") or time.time()) * 1000) + WINDOW_PAD_MS
    total, fees, fund = 0.0, 0.0, 0.0
    for leg in pkg["legs"]:
        mine = [f for f in fills if f["coin"] == leg["market"] and t0 <= f["time"] <= t1]
        for f in mine:
            fee = float(f.get("fee", 0.0))
            fees += fee
            if leg["kind"] == "perp":
                total += float(f.get("closedPnl", 0.0)) - fee
            else:
                notional = float(f["sz"]) * float(f["px"])
                total += (notional if f["side"] == "A" else -notional) - fee
        if leg["kind"] == "perp" and pkg["strategy"] == "funding_carry":
            fund += sum(float(x["delta"]["usdc"]) for x in funding
                        if x["delta"].get("coin") == leg["market"] and t0 <= x["time"] <= t1)
    return {"pnl": total + fund, "fees": fees, "funding": fund}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", default="main")
    args = ap.parse_args()
    pkgs = alt_executor.load_state(args.profile)["packages"]
    if not pkgs:
        print("No alt packages opened yet.")
        return
    address = _address(args.profile)
    start = int(min(p["opened_at"] for p in pkgs) * 1000) - WINDOW_PAD_MS
    fills = _fills(address, start)
    funding = data.info({"type": "userFunding", "user": address, "startTime": start})
    rows = []
    for p in pkgs:
        r = package_pnl(p, fills, funding)
        rows.append({"opened": pd.Timestamp(p["opened_at"], unit="s").strftime("%m-%d %H:%M"),
                     "strategy": p["strategy"], "type": p.get("signal_type") or "", "key": p["key"],
                     "direction": p["direction"], "status": p["status"],
                     "close_reason": p.get("close_reason", ""), **{k: round(v, 2) for k, v in r.items()}})
    df = pd.DataFrame(rows)
    pd.set_option("display.width", 220)
    print(df.to_string(index=False))
    closed = df[df.status == "CLOSED"]
    if not closed.empty:
        print("\nClosed packages by strategy (real $, net of fees, incl. funding):")
        print(closed.groupby(["strategy", "type"]).pnl.agg(n="count", total="sum", mean="mean",
                                                           win=lambda s: (s > 0).mean()).round(2).to_string())
    still = df[df.status != "CLOSED"]
    if not still.empty:
        print(f"\n{len(still)} package(s) still open/armed -- their P&L so far is realized fills only.")


if __name__ == "__main__":
    main()
