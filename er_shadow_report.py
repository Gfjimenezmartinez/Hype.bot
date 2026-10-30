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
    # historicalOrders only returns the latest 2000 orders (~7 days here,
    # checked 10/29) and orderStatus answers unknownOid for older ones, so an
    # opening fill past that window has no tif. Those trips are attributed by
    # matching the bot's own entry log instead (_attribute_unknown).
    tif = {o["order"]["oid"]: o["order"].get("tif")
           for o in _post({"type": "historicalOrders", "user": address})}
    open_eps, done = {}, []

    def _new(f):
        return {"coin": f["coin"], "t0": f["time"], "manual": False, "tif_unknown": False,
                "open_sz": 0.0, "net": 0.0}

    for f in fills:
        coin, start = f["coin"], float(f["startPosition"])
        signed = float(f["sz"]) * (1 if f["side"] == "B" else -1)
        end = start + signed
        if coin not in open_eps or abs(start) < 1e-12:
            open_eps[coin] = _new(f)
        ep = open_eps[coin]
        ep["net"] += float(f["closedPnl"]) - float(f["fee"])
        if abs(end) > 1e-9 and abs(start) > 1e-12 and (end > 0) != (start > 0):
            # One fill closed the position AND opened the other side
            # ("Long > Short"): that's two trips, not one.
            done.append(open_eps.pop(coin))
            ep = open_eps[coin] = _new(f)
        if "Open" in f["dir"] or ">" in f["dir"]:
            ep["open_sz"] += abs(end) if ">" in f["dir"] else abs(signed)
            if f["oid"] not in tif:
                ep["tif_unknown"] = True
            elif tif[f["oid"]] == "FrontendMarket":
                ep["manual"] = True
        if abs(end) < 1e-9:
            done.append(open_eps.pop(coin))
    return _attribute_unknown(pd.DataFrame(done))


def _attribute_unknown(trips, size_tol=0.05, window_ms=600_000):
    """For trips whose opening orders fell out of historicalOrders: bot-only
    iff the bot logged an entry on that coin within 10 min whose size matches
    the trip's total opened size within 5%. A manual add on top (the usual
    pattern -- 3-17x the bot's size) breaks the match, so those trips and any
    trip with no logged bot entry count as `manual` (excluded), never bot."""
    if trips.empty or not trips["tif_unknown"].any():
        return trips
    try:
        bot = pd.read_csv(os.path.join(SUITE_DIR, "live_orders_log.csv"), usecols=["timestamp", "coin", "size"])
        bot = bot[bot["size"] > 0]
        bot["ts_ms"] = pd.to_datetime(bot["timestamp"]).astype("int64") // 10**6
    except Exception:
        bot = pd.DataFrame(columns=["coin", "size", "ts_ms"])
    for i, t in trips[trips["tif_unknown"] & ~trips["manual"]].iterrows():
        m = bot[(bot["coin"] == t["coin"]) & ((bot["ts_ms"] - t["t0"]).abs() <= window_ms)]
        if not ((m["size"] - t["open_sz"]).abs() <= size_tol * t["open_sz"]).any():
            trips.at[i, "manual"] = True
    return trips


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
