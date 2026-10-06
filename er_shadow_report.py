"""
Grades shadow_efficiency_ratio_log.csv (2026-10-05) against REAL exchange
fills -- read-only, public Hyperliquid info API, no orders.

For each logged entry, finds the matching round trip on the exchange (same
coin, opened within 10 min after the log row, position flat->flat) and
reports net P&L (closedPnl - fees) by ER bucket and strategy, plus what the
low-ER "would_block" rule would have saved/forgone. A position you added to
manually is flagged `mixed` and excluded from the verdict -- its P&L isn't
the bot's.

Usage: python er_shadow_report.py [--profile main]
"""
import argparse
import json
import os
import time

import pandas as pd
import requests

SUITE_DIR = os.path.dirname(os.path.abspath(__file__))
INFO_URL = "https://api.hyperliquid.xyz/info"


def _post(body, attempts=6):
    # Backs off on 429 (the live bot shares this IP's rate-limit budget) and
    # on connection/read timeouts.
    for i in range(attempts):
        try:
            r = requests.post(INFO_URL, json=body, timeout=30)
        except requests.exceptions.RequestException:
            if i == attempts - 1:
                raise
            time.sleep(2 ** i)
            continue
        if r.status_code != 429:
            break
        time.sleep(2 ** i)
    r.raise_for_status()
    return r.json()


def _round_trips(address, start_ms):
    fills, t = [], start_ms
    while True:
        batch = _post({"type": "userFillsByTime", "user": address, "startTime": t, "aggregateByTime": True})
        fills += batch
        if len(batch) < 2000:
            break
        t = batch[-1]["time"] + 1
    fills = sorted({f["tid"]: f for f in fills}.values(), key=lambda f: f["time"])
    tif = {o["order"]["oid"]: o["order"].get("tif")
           for o in _post({"type": "historicalOrders", "user": address})}
    open_eps, done = {}, []
    for f in fills:
        coin, start = f["coin"], float(f["startPosition"])
        signed = float(f["sz"]) * (1 if f["side"] == "B" else -1)
        if coin not in open_eps or abs(start) < 1e-12:
            open_eps[coin] = {"coin": coin, "t0": f["time"], "manual": False, "net": 0.0}
        ep = open_eps[coin]
        if "Open" in f["dir"] and tif.get(f["oid"]) == "FrontendMarket":
            ep["manual"] = True
        ep["net"] += float(f["closedPnl"]) - float(f["fee"])
        if abs(start + signed) < 1e-9:
            done.append(open_eps.pop(coin))
    return pd.DataFrame(done)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", default="main")
    args = ap.parse_args()
    cfg = "config.json" if args.profile == "main" else f"config.{args.profile}.json"
    address = json.load(open(os.path.join(SUITE_DIR, cfg)))["account_address"]
    log_name = ("shadow_efficiency_ratio_log.csv" if args.profile == "main"
                else f"{args.profile}_shadow_efficiency_ratio_log.csv")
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
    graded = log[log["kind"] == "bot"]
    print(f"{len(log)} logged entries -> {len(graded)} graded bot-only round trips "
          f"({(log['kind'] == 'mixed').sum()} mixed w/ manual adds, "
          f"{(log['kind'] == 'unfilled/open').sum()} unfilled or still open)\n")
    if graded.empty:
        return
    print(graded.groupby(["strategy", "er_label_1h_10"]).net
          .agg(n="count", total="sum", mean="mean", win=lambda s: (s > 0).mean()).round(2).to_string())
    blocked = graded[graded["would_block"].astype(bool)]
    print(f"\nlow-ER rule would have blocked {len(blocked)} trades: "
          f"net {blocked.net.sum():+.2f} (negative = losses avoided), "
          f"kept {len(graded) - len(blocked)} trades: net {graded.net.sum() - blocked.net.sum():+.2f}")


if __name__ == "__main__":
    main()
