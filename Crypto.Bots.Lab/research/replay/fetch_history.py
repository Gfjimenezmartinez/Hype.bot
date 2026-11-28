"""Download the history the replay engine needs (Hyperliquid public info API, read-only).

Per coin (the TOP_N most liquid live perps right now, plus BTC/ETH):
  1h    the last 5000 bars HL serves (~208 days) -- the replay window
  15m   the last 5000 bars (~52 days)            -- 15m-cycle bots and finer exit checks
  1d    everything since listing                  -- long lookbacks (control.py wants 300 days)
  funding  hourly rate + premium over the 1h window (paginated, 500 rows a call)
4h bars are rebuilt from 1h inside the engine (same UTC alignment as HL's own 4h).

Budget: hl.WEIGHT_BUDGET_PER_MIN = 250 (lab 350 + collectors 250 + this < 1200/IP). Pauses
while an edge study (the 18:30 review) is running so the two never stack. Incremental:
a file fetched less than MAX_AGE_H ago is kept.

Survivorship: the universe is TODAY's liquid perps. Coins delisted during the window are
missing, which flatters long-only bots slightly -- the report says so.
"""
import json
import os
import sys
import time

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
LAB = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, LAB)
from core import hl                                            # noqa: E402

hl.WEIGHT_BUDGET_PER_MIN = 250
HIST = os.path.join(os.path.expanduser("~"), ".cryptobotslab", "replay", "hist")
TOP_N = 60
MAX_AGE_H = 20
BARS = {"1h": 5000, "15m": 5000}


def path(coin, what):
    return os.path.join(HIST, f"{coin}_{what}.pkl")


def fresh(p):
    return os.path.exists(p) and time.time() - os.path.getmtime(p) < MAX_AGE_H * 3600


def study_running():
    try:
        import psutil
    except ImportError:
        return False
    me = os.getpid()
    for p in psutil.process_iter(["pid", "cmdline"]):
        try:
            cl = " ".join(p.info["cmdline"] or [])
        except Exception:
            continue
        if p.info["pid"] != me and "python" in cl.lower() and ("research\\edge" in cl or "research/edge" in cl):
            return True
    return False


def wait_for_studies():
    while study_running():
        print("  edge study running -- pausing 60s", flush=True)
        time.sleep(60)


def save(df, p):
    tmp = p + ".tmp"
    df.to_pickle(tmp)
    os.replace(tmp, p)


def fetch_candles(coin, iv):
    step = hl.INTERVAL_MS[iv]
    end = hl.now_ms()
    start = end - BARS[iv] * step if iv in BARS else 1_546_300_800_000      # 1d: from 2019
    df = hl._fetch_candles(coin, iv, start, end)
    return df[df.index < pd.Timestamp(end // step * step, unit="ms")]       # closed bars only


def fetch_funding(coin, start_ms):
    rows, t = [], int(start_ms)
    while True:
        raw = hl.info({"type": "fundingHistory", "coin": coin, "startTime": t}, weight=45)
        if not raw:
            break
        rows += [(int(r["time"]), float(r["fundingRate"]), float(r.get("premium") or 0.0)) for r in raw]
        nxt = int(raw[-1]["time"]) + 1
        if len(raw) < 500 or nxt <= t:
            break
        t = nxt
    df = pd.DataFrame(rows, columns=["t_ms", "rate", "premium"]).drop_duplicates("t_ms").sort_values("t_ms")
    return df.reset_index(drop=True)


def main():
    os.makedirs(HIST, exist_ok=True)
    ctx = hl.perp_ctx()
    coins = sorted(ctx, key=lambda c: -ctx[c]["day_vlm"])[:TOP_N]
    for c in ("BTC", "ETH"):
        if c not in coins:
            coins.append(c)
    meta = {"fetched": time.strftime("%Y-%m-%dT%H:%M:%S"), "coins": coins,
            "max_lev": {c: ctx[c]["max_lev"] for c in coins}}
    with open(os.path.join(HIST, "universe.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=1)
    t0 = time.time()
    for i, coin in enumerate(coins, 1):
        wait_for_studies()
        for iv in ("1h", "1d", "15m"):
            p = path(coin, iv)
            if not fresh(p):
                save(fetch_candles(coin, iv), p)
        p = path(coin, "funding")
        if not fresh(p):
            h = pd.read_pickle(path(coin, "1h"))
            start = int(h.index[0].value // 1_000_000) if len(h) else hl.now_ms() - 30 * 86_400_000
            save(fetch_funding(coin, start), p)
        print(f"[{i}/{len(coins)}] {coin} done  ({(time.time() - t0) / 60:.1f} min, "
              f"{hl.stats['requests']} requests, {hl.stats['http_429']} x 429)", flush=True)
    print("history complete:", HIST)


if __name__ == "__main__":
    main()
