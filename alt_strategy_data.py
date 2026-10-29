"""
Shared, read-only market data for the alternative strategies (63-66) and
their router (67), 2026-10-20. Public Hyperliquid info API only -- nothing
here can place, cancel, or modify an order.

Everything is disk-cached with a TTL because the live bot shares this IP's
rate-limit budget (the 429s hit during the 10/20 studies), and every call
backs off hard on 429.
"""
import os
import pickle
import time

import pandas as pd
import requests

SUITE_DIR = os.path.dirname(os.path.abspath(__file__))
CACHE_DIR = os.path.join(SUITE_DIR, "cache", "alt_strategies")
INFO_URL = "https://api.hyperliquid.xyz/info"


def info(body, attempts=8):
    for i in range(attempts):
        try:
            r = requests.post(INFO_URL, json=body, timeout=30)
        except requests.exceptions.RequestException:
            time.sleep(min(60, 3 * 2 ** i))
            continue
        if r.status_code != 429:
            r.raise_for_status()
            time.sleep(0.5)
            return r.json()
        time.sleep(min(60, 3 * 2 ** i))
    raise RuntimeError(f"info API rate-limited: {body.get('type')}")


def _cached(key, ttl_s, fn, not_before=None):
    """not_before (epoch s): also treat a cache written before this as stale."""
    os.makedirs(CACHE_DIR, exist_ok=True)
    path = os.path.join(CACHE_DIR, f"{key}.pkl")
    if (os.path.exists(path) and time.time() - os.path.getmtime(path) < ttl_s
            and (not_before is None or os.path.getmtime(path) >= not_before)):
        try:
            with open(path, "rb") as f:
                return pickle.load(f)
        except Exception:
            pass
    val = fn()
    with open(path, "wb") as f:
        pickle.dump(val, f)
    return val


def candles(coin, interval="1h", bars=1000, ttl_s=55 * 60):
    """OHLC DataFrame indexed by naive-UTC bar open time. `coin` is a perp
    name (ETH) or a spot pair id (@107). The still-forming last bar is
    dropped so signals only ever use closed bars."""
    step = {"1h": 3600_000, "1d": 86400_000, "15m": 900_000}[interval]

    def fetch():
        end = int(time.time() * 1000)
        raw = info({"type": "candleSnapshot",
                    "req": {"coin": coin, "interval": interval, "startTime": end - bars * step, "endTime": end}})
        df = pd.DataFrame(raw)
        if df.empty:
            return df
        df["t"] = pd.to_datetime(df["t"], unit="ms")
        df = df.set_index("t")[["o", "h", "l", "c", "v"]].astype(float)
        return df.iloc[:-1]
    # Refetch once a new bar has closed (2026-10-28): a TTL alone let a cache
    # written at 12:58 serve bars through 11:00 until 13:53, so the VBO/squeeze
    # box could miss the latest closed hour or two.
    last_close_s = (int(time.time() * 1000) // step) * step / 1000
    return _cached(f"candles_{coin.replace('@', 'spot')}_{interval}_{bars}", ttl_s, fetch,
                   not_before=last_close_s)


def perp_ctx(ttl_s=5 * 60):
    """{perp name: ctx dict with float funding/markPx/openInterest/dayNtlVlm}."""
    def fetch():
        meta, ctxs = info({"type": "metaAndAssetCtxs"})
        return {a["name"]: c for a, c in zip(meta["universe"], ctxs)}
    return _cached("perp_ctx", ttl_s, fetch)


def spot_markets(ttl_s=5 * 60):
    """List of dicts: base, quote, pair_id (e.g. @107), mid, day_vlm. Asset
    contexts are matched by their own `coin` field -- the ctx array is NOT
    index-aligned with the universe (found 10/20: 1121 ctxs vs 336 pairs)."""
    def fetch():
        meta, ctxs = info({"type": "spotMetaAndAssetCtxs"})
        tok = {t["index"]: t["name"] for t in meta["tokens"]}
        by_coin = {c["coin"]: c for c in ctxs if "coin" in c}
        out = []
        for u in meta["universe"]:
            c = by_coin.get(u["name"])
            if c is None:
                continue
            mid = c.get("midPx")
            out.append({"base": tok[u["tokens"][0]], "quote": tok[u["tokens"][1]], "pair_id": u["name"],
                        "mid": float(mid) if mid not in (None, "") else None,
                        "day_vlm": float(c.get("dayNtlVlm") or 0.0)})
        return out
    return _cached("spot_markets", ttl_s, fetch)


def funding_history(coin, hours=72, ttl_s=55 * 60, field="fundingRate"):
    """Hourly funding rates (per hour, as a fraction) for the last `hours`.
    field="premium" returns the raw perp-vs-oracle premium instead: funding
    clamps it to the baseline rate whenever it sits inside +-0.05%, so a
    perp can trade persistently under spot while funding reads a flat
    +0.00125%/h (BCH 10/26-10/28)."""
    def fetch():
        start = int((time.time() - hours * 3600) * 1000)
        raw = info({"type": "fundingHistory", "coin": coin, "startTime": start})
        s = pd.Series({pd.Timestamp(r["time"], unit="ms"): float(r[field]) for r in raw})
        return s.sort_index()
    key = f"funding_{coin}_{hours}" if field == "fundingRate" else f"{field}_{coin}_{hours}"
    return _cached(key, ttl_s, fetch)
