"""Read-only Hyperliquid market data (public info API, no keys, no orders).

All bots run in one process (run_all.py), so this module keeps one in-memory
cache shared by every bot: the same coin's candles are fetched once, and
after the first fetch only the newest bars are requested. A weight-based
rate limiter keeps the whole lab well under Hyperliquid's per-IP budget
(1200 weight/min), leaving room for the old bot on the same machine.
"""
import threading
import time
from collections import deque

import pandas as pd
import requests

INFO_URL = "https://api.hyperliquid.xyz/info"
INTERVAL_MS = {"1m": 60_000, "5m": 300_000, "15m": 900_000, "1h": 3_600_000,
               "4h": 14_400_000, "1d": 86_400_000}
WEIGHT_BUDGET_PER_MIN = 500

_session = requests.Session()
_lock = threading.Lock()
_spent = deque()            # (time, weight)
_memo = {}                  # key -> (fetched_at, value)
_candles = {}               # (coin, interval) -> DataFrame


def now_ms():
    return int(time.time() * 1000)


def _throttle(weight):
    with _lock:
        while True:
            t = time.time()
            while _spent and t - _spent[0][0] > 60:
                _spent.popleft()
            if sum(w for _, w in _spent) + weight <= WEIGHT_BUDGET_PER_MIN:
                _spent.append((t, weight))
                return
            time.sleep(1.0)


def info(body, weight=20, attempts=6):
    _throttle(weight)
    err = None
    for i in range(attempts):
        try:
            r = _session.post(INFO_URL, json=body, timeout=20)
            if r.status_code == 429 or r.status_code >= 500:
                err = RuntimeError(f"HTTP {r.status_code}")
            else:
                r.raise_for_status()
                return r.json()
        except requests.RequestException as e:
            err = e
        time.sleep(min(30, 2 * 2 ** i))
    raise RuntimeError(f"info API failed ({body.get('type')}): {err}")


def _cached(key, ttl_s, fn):
    hit = _memo.get(key)
    if hit is not None and time.time() - hit[0] < ttl_s:
        return hit[1]
    val = fn()
    _memo[key] = (time.time(), val)
    return val


def _fetch_candles(coin, interval, start_ms, end_ms):
    n = max(1, (end_ms - start_ms) // INTERVAL_MS[interval])
    raw = info({"type": "candleSnapshot",
                "req": {"coin": coin, "interval": interval, "startTime": int(start_ms), "endTime": int(end_ms)}},
               weight=20 + n // 60)
    df = pd.DataFrame(raw)
    if df.empty:
        return pd.DataFrame(columns=["o", "h", "l", "c", "v"])
    df["t"] = pd.to_datetime(df["t"], unit="ms")
    return df.set_index("t")[["o", "h", "l", "c", "v"]].astype(float)


def candles(coin, interval, bars, include_forming=False, max_age_s=50):
    """Last `bars` bars for a perp (ETH) or spot pair (@107), indexed by
    naive-UTC bar open time. By default only CLOSED bars are returned, so a
    signal never sees the still-forming bar. After the first fetch only the
    bars since the last one are requested."""
    step = INTERVAL_MS[interval]
    end = now_ms()
    key = (coin, interval)
    need = bars + 2
    ent = _candles.get(key)                       # (fetched_at, df, bars_kept)
    if ent is None or ent[2] < need or ent[1].empty or             (end - ent[1].index[-1].value // 1_000_000) // step > 3000:
        df = _fetch_candles(coin, interval, end - need * step, end)
        ent = (time.time(), df, need)
    elif time.time() - ent[0] >= max_age_s:
        old = ent[1]
        last_open = int(old.index[-1].value // 1_000_000)
        new = _fetch_candles(coin, interval, last_open, end)
        df = pd.concat([old[old.index < new.index[0]], new]) if len(new) else old
        ent = (time.time(), df.iloc[-ent[2]:], ent[2])
    _candles[key] = ent
    df = ent[1]
    if not include_forming:
        df = df[df.index < pd.Timestamp(end // step * step, unit="ms")]
    return df.iloc[-bars:]


def candles_since(coin, interval, since_ms):
    """Bars (including the forming one) overlapping [since_ms, now]. Used by
    the paper broker to check stops/targets against real highs and lows."""
    step = INTERVAL_MS[interval]
    end = now_ms()
    n = int(max(3, (end - since_ms) // step + 2))
    if n > 1000:
        df = _fetch_candles(coin, interval, since_ms - step, end)
    else:
        df = candles(coin, interval, n, include_forming=True, max_age_s=20)
    return df[df.index >= pd.Timestamp(since_ms // step * step, unit="ms")]


def perp_ctx(ttl_s=60):
    """{name: dict(funding, mark, mid, oracle, premium, day_vlm, oi, max_lev)} for
    live (not delisted) perps. funding is the current hourly rate."""
    def fetch():
        meta, ctxs = info({"type": "metaAndAssetCtxs"}, weight=20)
        out = {}
        for a, c in zip(meta["universe"], ctxs):
            if a.get("isDelisted"):
                continue
            f = lambda k: float(c[k]) if c.get(k) not in (None, "") else None
            out[a["name"]] = {"funding": f("funding") or 0.0, "mark": f("markPx"), "mid": f("midPx") or f("markPx"),
                              "oracle": f("oraclePx"), "premium": f("premium"), "day_vlm": f("dayNtlVlm") or 0.0,
                              "oi": f("openInterest"), "max_lev": a.get("maxLeverage")}
        return out
    return _cached(("perp_ctx",), ttl_s, fetch)


def mids(ttl_s=15):
    """{coin or @pair: mid price} for every perp and spot market."""
    return _cached(("mids",), ttl_s, lambda: {k: float(v) for k, v in info({"type": "allMids"}, weight=2).items()})


def spot_markets(ttl_s=300):
    """List of dicts: base, quote, pair_id (@107), mid, day_vlm."""
    def fetch():
        meta, ctxs = info({"type": "spotMetaAndAssetCtxs"}, weight=20)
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
    return _cached(("spot",), ttl_s, fetch)


def funding_history(coin, start_ms, ttl_s=300):
    """[(time_ms, hourly_rate)] since start_ms, oldest first."""
    hour = int(start_ms // 3_600_000)
    def fetch():
        raw = info({"type": "fundingHistory", "coin": coin, "startTime": int(start_ms)}, weight=20)
        return sorted((int(r["time"]), float(r["fundingRate"])) for r in raw)
    return _cached(("funding", coin, hour), ttl_s, fetch)


def liquid_perps(min_day_vlm=3_000_000, top=None):
    """Live perps over the $/day volume floor, most liquid first."""
    ctx = perp_ctx()
    names = sorted((n for n, c in ctx.items() if c["day_vlm"] >= min_day_vlm), key=lambda n: -ctx[n]["day_vlm"])
    return names[:top] if top else names
