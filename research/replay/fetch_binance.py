"""Multi-year history from Binance USD-M futures (public data, no account) for the replay engine.

Why: HL serves only 5000 bars per interval (~208 days of 1h) -- one market regime. Binance has
every USDT perp since 2019, INCLUDING delisted ones (status SETTLING), so a multi-year replay
is possible with far less survivorship bias. Prices are Binance's, not HL's (close for liquid
coins); fees stay HL's (the bots would trade on HL).

  universe  every USDT perp (live or delisted) that was in the daily top TOP_DAILY by quote
            volume on at least MIN_DAYS days since START -- the engine then picks each bot's
            top-N by trailing volume AS OF each hour, so membership changes over time.
  1d        since 2020 (control.py's 300-day lookback)     1h  since START
  funding   Binance funding payments (8h, some 4h/1h) -- each row is one payment, which is
            exactly how core/paper.py books funding rows.
Writes the same files as fetch_history.py into ~/.cryptobotslab/replay_bn/hist, so
run_replay.py --hist <that dir> replays on it unchanged. Weight budget 1200/min of Binance's
2400; fundingRate has its own 500 per 5 min limit (kept under 40/min; 80/min drew a 403).
"""
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import requests

BASE = "https://fapi.binance.com"
HIST = os.path.join(os.path.expanduser("~"), ".cryptobotslab", "replay_bn", "hist")
START = pd.Timestamp("2022-01-01")
START_1D = pd.Timestamp("2020-01-01")
TOP_DAILY = 50
MIN_DAYS = 30         # "ever in the top 50" kept 647/658 (every listing-day spike); 30 days -> 373 coins,
                      # covering 96% of all daily top-40 slots since 2022 (checked 2026-11-27)
BUDGET = 1200
_s = requests.Session()
_spent, _fund_calls = [], []
_lock = threading.Lock()
WORKERS = 8           # each request takes ~4.5s here (latency-bound), so fetch in parallel


def _get(path, params, weight, funding=False):
    while True:
        with _lock:
            now = time.time()
            _spent[:] = [(t, w) for t, w in _spent if now - t < 60]
            _fund_calls[:] = [t for t in _fund_calls if now - t < 60]
            if sum(w for _, w in _spent) + weight <= BUDGET and (not funding or len(_fund_calls) < 40):
                _spent.append((now, weight))
                if funding:
                    _fund_calls.append(now)
                break
        time.sleep(0.5)
    for i in range(8):
        try:
            r = requests.get(BASE + path, params=params, timeout=60)
        except requests.RequestException:             # timeouts / resets on a slow link: back off, retry
            time.sleep(min(120, 5 * 2 ** i))
            continue
        if r.status_code in (403, 418, 429):        # 403 = Binance WAF throttle (seen on fundingRate)
            time.sleep(int(r.headers.get("Retry-After", 60 * (i + 1))))
            continue
        if r.status_code >= 500:
            time.sleep(2 ** i)
            continue
        r.raise_for_status()
        return r.json()
    raise RuntimeError(f"{path} failed")


def klines(sym, iv, start, end_ms=None):
    step = {"1h": 3_600_000, "1d": 86_400_000}[iv]
    t, rows = int(start.value // 1_000_000), []
    end_ms = end_ms or int(time.time() * 1000) // step * step          # closed bars only
    while t < end_ms:
        raw = _get("/fapi/v1/klines", {"symbol": sym, "interval": iv, "startTime": t, "limit": 1500}, 10)
        if not raw:
            break
        rows += raw
        nxt = raw[-1][0] + step
        if nxt <= t or len(raw) < 1500:
            break
        t = nxt
    df = pd.DataFrame(rows, columns=list("tohlcv") + ["T", "q", "n", "tb", "tq", "x"])
    if df.empty:
        return pd.DataFrame(columns=["o", "h", "l", "c", "v", "q"])
    df = df[df["t"] < end_ms].drop_duplicates("t")
    df.index = pd.to_datetime(df["t"], unit="ms")
    return df[["o", "h", "l", "c", "v", "q"]].astype(float)


def funding(sym, start):
    t, rows = int(start.value // 1_000_000), []
    while True:
        raw = _get("/fapi/v1/fundingRate", {"symbol": sym, "startTime": t, "limit": 1000}, 1, funding=True)
        if not raw:
            break
        rows += [(int(r["fundingTime"]), float(r["fundingRate"]), 0.0) for r in raw]
        if len(raw) < 1000:
            break
        t = int(raw[-1]["fundingTime"]) + 1
    return pd.DataFrame(rows, columns=["t_ms", "rate", "premium"]).drop_duplicates("t_ms").sort_values("t_ms")


def save(df, p):
    df.to_pickle(p + ".tmp")
    os.replace(p + ".tmp", p)


def main():
    os.makedirs(HIST, exist_ok=True)
    info = _get("/fapi/v1/exchangeInfo", {}, 1)
    syms = [s["symbol"] for s in info["symbols"] if s["contractType"] == "PERPETUAL" and s["quoteAsset"] == "USDT"
            and s["status"] in ("TRADING", "SETTLING")]
    print(f"{len(syms)} USDT perps (live + delisted); daily bars for all...", flush=True)
    def one_daily(s):
        p = os.path.join(HIST, f"{s[:-4]}_1d.pkl")
        if os.path.exists(p):
            return s, pd.read_pickle(p)
        df = klines(s, "1d", START_1D)
        save(df, p)                                                # keeps q (quote volume) for the ranking
        return s, df
    with ThreadPoolExecutor(WORKERS) as ex:
        daily = dict(ex.map(one_daily, syms))
    print("  daily bars done", flush=True)
    q = pd.DataFrame({s: d["q"] for s, d in daily.items() if "q" in d and len(d)})
    q = q[q.index >= START]
    rank = q.rank(axis=1, ascending=False)
    keep = [s for s in q.columns if (rank[s] <= TOP_DAILY).sum() >= MIN_DAYS]
    for s in ("BTCUSDT", "ETHUSDT"):
        if s not in keep:
            keep.insert(0, s)
    keep = sorted(keep, key=lambda s: -q[s].sum())
    print(f"universe: {len(keep)} symbols were in the daily top {TOP_DAILY} on >= {MIN_DAYS} days since {START.date()}", flush=True)
    status = {s["symbol"]: s["status"] for s in info["symbols"]}
    with open(os.path.join(HIST, "universe.json"), "w", encoding="utf-8") as f:
        json.dump({"fetched": time.strftime("%Y-%m-%dT%H:%M:%S"), "source": "binance-usdm",
                   "coins": [s[:-4] for s in keep], "max_lev": {},
                   "delisted": [s[:-4] for s in keep if status.get(s) == "SETTLING"]}, f, indent=1)
    for i, s in enumerate([s for s in daily if s not in keep]):
        try:
            os.remove(os.path.join(HIST, f"{s[:-4]}_1d.pkl"))      # not in the universe
        except OSError:
            pass
    t0, done = time.time(), [0]

    def one(s):
        try:
            _one(s)
        except Exception as e:                        # one bad coin must not stop the download
            print(f"  {s} failed this pass: {type(e).__name__}: {e}", flush=True)

    def _one(s):
        c = s[:-4]
        p1, pf = os.path.join(HIST, f"{c}_1h.pkl"), os.path.join(HIST, f"{c}_funding.pkl")
        if not os.path.exists(p1):
            save(klines(s, "1h", START)[["o", "h", "l", "c", "v"]], p1)
        if not os.path.exists(pf):
            save(funding(s, START).reset_index(drop=True), pf)
        with _lock:
            done[0] += 1
            if done[0] % 10 == 0 or done[0] == len(keep):
                print(f"[{done[0]}/{len(keep)}] ({(time.time() - t0) / 60:.1f} min)", flush=True)
    for attempt in range(3):                          # later passes only fetch what is still missing
        todo = [s for s in keep if not (os.path.exists(os.path.join(HIST, f"{s[:-4]}_1h.pkl")) and
                                        os.path.exists(os.path.join(HIST, f"{s[:-4]}_funding.pkl")))]
        if not todo:
            break
        print(f"pass {attempt + 1}: {len(todo)} coins to fetch", flush=True)
        done[0] = len(keep) - len(todo)
        with ThreadPoolExecutor(WORKERS) as ex:
            list(ex.map(one, todo))
    missing = [s for s in keep if not os.path.exists(os.path.join(HIST, f"{s[:-4]}_1h.pkl"))]
    if missing:
        print(f"WARNING: {len(missing)} coins still missing after 3 passes: {missing[:20]}", flush=True)
    print("history complete:", HIST)


if __name__ == "__main__":
    main()
