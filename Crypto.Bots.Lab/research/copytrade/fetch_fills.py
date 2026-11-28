"""Fetch each copy leader's fill history (the last DAYS=365 days;
userFillsByTime pages 2,000 at a time, oldest first). Read-only.

Writes ~/.cryptobotslab/copytrade/fills/<address>.csv. Throttled to the lab's
120-weight/minute study budget (a 2,000-fill page weighs ~120).

Run:  python research/copytrade/fetch_fills.py
"""
import os
import sys
import time

import pandas as pd
import requests

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(os.path.expanduser("~"), ".cryptobotslab", "copytrade", "fills")
URL = "https://api.hyperliquid.xyz/info"
S = requests.Session()
DAYS = 365


def info(body):
    for i in range(8):
        try:
            r = S.post(URL, json=body, timeout=90)
        except requests.RequestException:
            time.sleep(10 * (i + 1))
            continue
        if r.status_code == 429:
            time.sleep(30 * (i + 1))
            continue
        r.raise_for_status()
        return r.json()
    raise RuntimeError("info API kept failing")


def fetch(addr):
    """userFillsByTime returns the OLDEST fills in the window first (2,000 per page), so
    walk forward from DAYS ago (the API serves the full history this way; a year keeps
    the fetch short and reflects how each leader trades now)."""
    rows, start = [], int(time.time() * 1000) - DAYS * 86_400_000
    while True:
        page = info({"type": "userFillsByTime", "user": addr, "startTime": start})
        time.sleep(62)                                  # ~120 weight per full page -> one page a minute
        if not page:
            break
        rows += page
        newest = max(int(f["time"]) for f in page)
        print(f"  {addr[:10]} +{len(page)} (total {len(rows)}), up to {pd.Timestamp(newest, unit='ms')}", flush=True)
        if len(page) < 2000:
            break
        start = newest + 1
    return pd.DataFrame(rows).drop_duplicates(subset=["tid"]) if rows else pd.DataFrame()


def main():
    os.makedirs(OUT, exist_ok=True)
    sel = pd.read_csv(os.path.join(ROOT, "research", "copytrade", "selected_2026-11-28.csv"))
    for bot, addr in zip(sel.bot, sel.leader):
        path = os.path.join(OUT, f"{addr}.csv")
        if os.path.exists(path) and "--refresh" not in sys.argv:
            print(f"{bot}: have {path}")
            continue
        df = fetch(addr)
        df.to_csv(path, index=False)
        print(f"{bot}: {len(df)} fills -> {path}", flush=True)


if __name__ == "__main__":
    main()
