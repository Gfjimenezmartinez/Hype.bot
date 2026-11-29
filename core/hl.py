"""Read-only Hyperliquid market data (public info API, no keys, no orders).

All bots run in one process (run_all.py), so this module keeps one in-memory
cache shared by every bot: the same coin's candles are fetched once, and
after the first fetch only the newest bars are requested. A weight-based
rate limiter keeps the whole lab well under Hyperliquid's per-IP budget
(1200 weight/min), leaving room for the old bot on the same machine.
"""
import json
import os
import pickle
import threading
import time
from collections import deque

import pandas as pd
import requests

INFO_URL = "https://api.hyperliquid.xyz/info"
INTERVAL_MS = {"1m": 60_000, "5m": 300_000, "15m": 900_000, "1h": 3_600_000,
               "4h": 14_400_000, "1d": 86_400_000}
# Hyperliquid allows 1200 weight/min per IP, shared with the parent bot on this
# machine. 2026-11-25: 500 still hit HTTP 429 during a 15-bot warm-up, so the
# lab takes 350 and backs off globally (all bots) whenever a 429 comes back.
WEIGHT_BUDGET_PER_MIN = 350
# Candle history survives restarts here: outside OneDrive (sync would churn) and
# outside AppData (Microsoft Store Python silently redirects AppData writes into
# its own package sandbox, which made the cache invisible -- found 2026-11-25).
CACHE_DIR = os.path.join(os.path.expanduser("~"), ".cryptobotslab", "candles")
PERSIST_INTERVALS = {"15m", "1h", "4h", "1d"}
CLOSED_LAG_S = 5          # a bar counts as final once fetched this long after it closed

_session = requests.Session()
_lock = threading.Lock()
_spent = deque()            # (time, weight)
_memo = {}                  # key -> (fetched_at, value)
_candles = {}               # (coin, interval) -> (fetched_at, df, bars_kept)
_cooldown_until = 0.0       # global pause after a 429
stats = {"requests": 0, "http_429": 0, "failures": 0, "weight": 0}


def now_ms():
    return int(time.time() * 1000)


def _throttle(weight):
    with _lock:
        while True:
            t = time.time()
            if t < _cooldown_until:
                time.sleep(_cooldown_until - t)
                continue
            while _spent and t - _spent[0][0] > 60:
                _spent.popleft()
            if sum(w for _, w in _spent) + weight <= WEIGHT_BUDGET_PER_MIN:
                _spent.append((t, weight))
                stats["weight"] += weight
                return
            time.sleep(1.0)


def info(body, weight=20, attempts=8):
    """POST to the info API. A 429 pauses EVERY caller (global cooldown, growing
    15s -> 2min) rather than failing one bot's cycle; other errors retry with
    backoff. Raises only after `attempts` failures (~6 min of trying)."""
    global _cooldown_until
    err = None
    for i in range(attempts):
        _throttle(weight)
        stats["requests"] += 1
        try:
            r = _session.post(INFO_URL, json=body, timeout=20)
            if r.status_code == 429:
                stats["http_429"] += 1
                err = RuntimeError("HTTP 429")
                with _lock:
                    _cooldown_until = max(_cooldown_until, time.time() + min(120, 15 * 2 ** i))
                continue
            if r.status_code >= 500:
                err = RuntimeError(f"HTTP {r.status_code}")
            else:
                r.raise_for_status()
                return r.json()
        except requests.RequestException as e:
            err = e
        time.sleep(min(30, 2 * 2 ** i))
    stats["failures"] += 1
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


def _disk_path(coin, interval):
    return os.path.join(CACHE_DIR, f"{coin.replace('@', 'spot').replace('/', '_')}_{interval}.pkl")


def _disk_load(coin, interval):
    try:
        with open(_disk_path(coin, interval), "rb") as f:
            df, kept = pickle.load(f)
        return (0.0, df, kept)            # fetched_at 0 -> refreshed incrementally on first use
    except Exception:
        return None


def _disk_save(coin, interval, df, kept):
    if interval not in PERSIST_INTERVALS:
        return
    try:
        os.makedirs(CACHE_DIR, exist_ok=True)
        tmp = _disk_path(coin, interval) + ".tmp"
        with open(tmp, "wb") as f:
            pickle.dump((df, kept), f)
        os.replace(tmp, _disk_path(coin, interval))
    except Exception:
        pass


def candles(coin, interval, bars, include_forming=False, max_age_s=50):
    """Last `bars` bars for a perp (ETH) or spot pair (@107), indexed by
    naive-UTC bar open time. By default only CLOSED bars are returned, so a
    signal never sees the still-forming bar. After the first fetch (or a disk
    load after a restart) only the bars since the last one are requested."""
    step = INTERVAL_MS[interval]
    end = now_ms()
    key = (coin, interval)
    need = bars + 2
    ent = _candles.get(key) or _disk_load(coin, interval)
    fresh = ent is not None and time.time() - ent[0] < max_age_s
    if not fresh and not include_forming and ent is not None and not ent[1].empty:
        # Closed bars don't change: if the cache already holds the newest CLOSED bar, fetched
        # after it closed (+CLOSED_LAG_S), a closed-bar caller needs nothing new until the next
        # bar closes. Without this, every bot re-fetched every coin once the 50s ttl lapsed.
        last_closed = end // step * step - step
        have = int(ent[1].index[-1].value // 1_000_000)
        fresh = have >= last_closed and ent[0] * 1000 >= last_closed + step + CLOSED_LAG_S * 1000
    if ent is None or ent[2] < need or (ent[1].empty and not fresh) or             (not ent[1].empty and (end - ent[1].index[-1].value // 1_000_000) // step > 3000):
        df = _fetch_candles(coin, interval, end - need * step, end)
        ent = (time.time(), df, need)
        _disk_save(coin, interval, df, need)
    elif not fresh and not ent[1].empty:
        old = ent[1]
        last_open = int(old.index[-1].value // 1_000_000)
        new = _fetch_candles(coin, interval, last_open, end)
        df = pd.concat([old[old.index < new.index[0]], new]) if len(new) else old
        ent = (time.time(), df.iloc[-ent[2]:], ent[2])
        _disk_save(coin, interval, ent[1], ent[2])
    _candles[key] = ent
    df = ent[1]
    if not include_forming and not df.empty:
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


# ---- hourly funding snapshot (one request for every coin) -------------------------------
# Booking funding with one fundingHistory call per held coin cost ~3,200 weight/hour once the
# copy-trader bots held 161 coins -- ~9 min of the lab's budget, stalling every bot behind it
# (found 2026-11-28). The asset-context `funding` field is the rate that settles at the next
# hour, but it only converges in the last minute: vs settled rates on 400 coin-hours, a sample
# at minute 50 was 10% off, minute 55 5%, the last sample before the hour 0.6% (60% exact).
# So a thread takes ONE metaAndAssetCtxs snapshot at :59:00 and :59:40 every hour (outside the
# throttle queue so a backlog can't push it past the hour; its weight is still recorded).
# paper.Book.accrue_funding uses it when present and falls back to fundingHistory otherwise
# (lab was down at :59, a new listing, and always in the replay, which never starts the thread).
_fund_snap = {}             # hour index -> (sample_ms, {coin: hourly rate settling at the next hour})
SNAP_MAX_AGE_MS = 120_000   # a snapshot taken more than 2 min before the settlement is not used
# The live lab also saves the snapshots to disk and reloads them at start: a restart (new bots
# are loaded that way) between the :59 snapshot and the pass that books the hour otherwise
# sent EVERY open position to fundingHistory -- the 10:10 restart on 2026-11-29 spent ~6,300
# weight (20 min of budget) on it and left stops unchecked for up to 80 min.
SNAP_DISK_HOURS = 6
_snap_path = None           # set by start_funding_snapshots (live lab only; replays/tests never touch disk)


def _save_snaps():
    if not _snap_path:
        return
    keep = {str(h): v for h, v in _fund_snap.items() if h >= max(_fund_snap) - SNAP_DISK_HOURS}
    try:
        tmp = _snap_path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(keep, f)
        os.replace(tmp, _snap_path)
    except OSError:
        pass


def load_snaps(path):
    """Reload saved snapshots (hours not already in memory)."""
    try:
        with open(path, encoding="utf-8") as f:
            raw = json.load(f)
    except (OSError, ValueError):
        return 0
    n = 0
    for h, (t, rates) in raw.items():
        if int(h) not in _fund_snap:
            _fund_snap[int(h)] = (int(t), {k: float(v) for k, v in rates.items()})
            n += 1
    return n


def snapshot_funding():
    """Take one snapshot now; ignored if the reply lands after the hour turned."""
    t0 = now_ms()
    r = requests.post(INFO_URL, json={"type": "metaAndAssetCtxs"}, timeout=10)
    t1 = now_ms()
    with _lock:
        _spent.append((time.time(), 20))
    stats["requests"] += 1
    r.raise_for_status()
    if t1 // 3_600_000 != t0 // 3_600_000:
        return None
    meta, ctxs = r.json()
    rates = {a["name"]: float(c["funding"]) for a, c in zip(meta["universe"], ctxs)
             if not a.get("isDelisted") and c.get("funding") not in (None, "")}
    h = t0 // 3_600_000
    _fund_snap[h] = (t0, rates)
    for k in [k for k in _fund_snap if k < h - 48]:
        del _fund_snap[k]
    _save_snaps()
    return h


def settled_funding(coin, settle_ms):
    """Hourly rate that settled at hour boundary settle_ms, from the snapshot taken just
    before it; None if there is no usable snapshot (caller falls back to fundingHistory)."""
    snap = _fund_snap.get(settle_ms // 3_600_000 - 1)
    if not snap or settle_ms - snap[0] > SNAP_MAX_AGE_MS:
        return None
    return snap[1].get(coin)


def start_funding_snapshots(path=None):
    """Live lab only (run_all.py): background thread, snapshots at :59:00 and :59:40, saved to
    `path` (default ~/.cryptobotslab/funding_snapshots.json) and reloaded from it now."""
    global _snap_path
    _snap_path = path or os.path.join(os.path.expanduser("~"), ".cryptobotslab", "funding_snapshots.json")
    load_snaps(_snap_path)

    def loop():
        while True:
            t = time.time()
            base = t - t % 3600
            nxt = [base + s for s in (3540, 3580) if base + s > t + 0.5] or [base + 3600 + 3540]
            time.sleep(nxt[0] - t)
            try:
                snapshot_funding()
            except Exception:
                pass                       # the broker falls back to fundingHistory for that hour
    threading.Thread(target=loop, name="funding-snapshot", daemon=True).start()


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
