"""
================================================================
Token Unlocks -- automated cliff-unlock calendar (tokenomics)
================================================================
2026-10-22: until now the only tokenomics in the suite was one
hand-typed HYPE unlock in macro_events.EVENT_CALENDAR. This builds the
calendar automatically from DefiLlama's free emissions dataset bucket
(defillama-datasets.llama.fi -- the api.llama.fi/emissions endpoints are
paywalled, the bucket is not), mapped onto Hyperliquid perps.

Event study behind it (2026-10-22, 2,869 cliff events / 55 HL coins,
daily HL closes, returns BTC-relative AND minus each coin's own
unconditional drift, averaged per coin so daily mini-cliffs on one coin
don't dominate):
  unlock size (% of then-unlocked supply)   7d BEFORE        7d AFTER
  0-0.5%   (18 coins)                        -0.37% (t=-0.6)  -0.14%
  0.5-2%   (27 coins)                        -1.21% (t=-1.4)  -0.63%
  2-5%     (28 coins)                        -2.07% (t=-1.9)  +0.16%
  >=5%     (32 coins)                        -3.73% (t=-2.3)  +0.11%
Pre-unlock drift held in both halves of the sample (>=2%: -5.9% / -2.2%);
post-unlock showed nothing (second half actually bounced +4%). So the
signal is "don't be LONG into the week before a >=2% cliff" -- nothing
after the unlock date. Shadow-logged only for now (see
30_live_executor._log_shadow_token_unlock); no order is affected.

Coin mapping: DefiLlama protocol -> CoinGecko id (cached forever in
PROTOCOL_MAP_PATH, since learning it means downloading the protocol's
whole file -- ~430MB for all 372 the first time) -> CoinGecko symbol ->
HL coin, accepted only if CoinGecko's price is within MAX_PRICE_MISMATCH
of HL's mark (k-prefixed coins x1000) so a same-symbol different token
(S, W, ALT...) can't sneak in. After the first build, a refresh only
downloads the matched protocols (~90) plus any newly listed ones.
"""
import json
import os
import threading
import time
from collections import defaultdict

import pandas as pd
import requests

SUITE_DIR = os.path.dirname(os.path.abspath(__file__))
CALENDAR_PATH = os.path.join(SUITE_DIR, "token_unlock_calendar.csv")
PROTOCOL_MAP_PATH = os.path.join(SUITE_DIR, "token_unlock_protocol_map.json")

DATASETS_URL = "https://defillama-datasets.llama.fi"
HL_INFO_URL = "https://api.hyperliquid.xyz/info"
COINGECKO_MARKETS_URL = "https://api.coingecko.com/api/v3/coins/markets"

MAX_PRICE_MISMATCH = 0.25   # CoinGecko vs HL mark, relative
KEEP_PAST_DAYS = 30         # calendar keeps [now - this, now + KEEP_FUTURE_DAYS]
KEEP_FUTURE_DAYS = 120
STALE_AFTER_DAYS = 7        # schedules change rarely; weekly refresh is plenty

RETRY_FAILED_REFRESH_HOURS = 6

_cache = {"mtime": None, "df": None}
_refresh_state = {"running": False, "last_attempt": 0.0}
_refresh_lock = threading.Lock()


def _hl_coin_to_symbol(coin):
    """'kPEPE' -> ('PEPE', 1000): HL quotes k-coins per 1000 tokens."""
    if coin.startswith("k") and coin[1:].isupper():
        return coin[1:], 1000.0
    return coin, 1.0


def _fetch_protocol(pid, attempts=3):
    """Protocol's emissions file, or None. The bucket drops the odd TLS
    handshake under parallel load (seen 2026-10-22), so retry, and let one
    bad protocol cost only its own coin, never the whole refresh."""
    for i in range(attempts):
        try:
            r = requests.get(f"{DATASETS_URL}/emissions/{pid}", timeout=90)
            r.raise_for_status()
            return r.json()
        except Exception:
            if i < attempts - 1:
                time.sleep(2 * (i + 1))
    return None


def _cumulative_unlocked(data):
    """DefiLlama's own cumulative unlocked supply (all sections summed),
    keyed by unix ts -- the "% of supply" denominator as of each date,
    so old events aren't divided by today's larger float."""
    cum = defaultdict(float)
    for sec in (data.get("documentedData") or {}).get("data") or []:
        for p in sec.get("data") or []:
            cum[int(p["timestamp"])] += p.get("unlocked") or 0
    return pd.Series(cum, dtype=float).sort_index()


def refresh_calendar(verbose=False, fetch_workers=12):
    """Rebuild CALENDAR_PATH. Network-heavy (minutes the first time);
    never call from the trading loop's own thread -- see
    refresh_in_background_if_stale(). Writes atomically."""
    from concurrent.futures import ThreadPoolExecutor
    log = print if verbose else (lambda *a, **k: None)

    pids = requests.get(f"{DATASETS_URL}/emissionsProtocolsList", timeout=60).json()
    pmap = {}
    if os.path.exists(PROTOCOL_MAP_PATH):
        with open(PROTOCOL_MAP_PATH) as f:
            pmap = json.load(f)
    files = {}
    unknown = [p for p in pids if p not in pmap]
    if unknown:
        log(f"learning CoinGecko ids for {len(unknown)} new protocols...")
        with ThreadPoolExecutor(fetch_workers) as ex:
            for pid, data in zip(unknown, ex.map(_fetch_protocol, unknown)):
                if data is not None:
                    pmap[pid] = data.get("gecko_id")
                    files[pid] = data

    meta, ctxs = requests.post(HL_INFO_URL, json={"type": "metaAndAssetCtxs"}, timeout=30).json()
    hl = {u["name"]: (float(c.get("markPx") or 0), float(c.get("dayNtlVlm") or 0))
          for u, c in zip(meta["universe"], ctxs) if not u.get("isDelisted")}

    gids = sorted({g for g in pmap.values() if g})
    markets = {}
    for i in range(0, len(gids), 200):
        r = requests.get(COINGECKO_MARKETS_URL, params={
            "vs_currency": "usd", "ids": ",".join(gids[i:i + 200]), "per_page": 250}, timeout=30)
        r.raise_for_status()
        for c in r.json():
            markets[c["id"]] = c
        time.sleep(3)   # free-tier rate limit

    by_symbol = defaultdict(list)
    for pid, gid in pmap.items():
        c = markets.get(gid)
        if c and c.get("current_price"):
            by_symbol[c["symbol"].upper()].append((c.get("market_cap") or 0, pid, c))
    match = {}
    for coin, (mark, _vol) in hl.items():
        sym, mult = _hl_coin_to_symbol(coin)
        ok = [x for x in by_symbol.get(sym.upper(), [])
              if mark > 0 and abs(x[2]["current_price"] * mult / mark - 1) <= MAX_PRICE_MISMATCH]
        if ok:
            match[coin] = max(ok, key=lambda x: x[0])
    log(f"{len(match)} HL coins mapped to an unlock schedule")

    need = sorted({pid for _, pid, _ in match.values()} - set(files))
    with ThreadPoolExecutor(fetch_workers) as ex:
        for pid, data in zip(need, ex.map(_fetch_protocol, need)):
            if data is not None:
                files[pid] = data
    missing = sorted(coin for coin, (_, pid, _) in match.items() if pid not in files)
    if missing:
        log(f"skipped (download failed): {missing}")
    match = {coin: m for coin, m in match.items() if m[1] in files}

    now = pd.Timestamp.now(tz="UTC").tz_localize(None).normalize()
    lo, hi = now - pd.Timedelta(days=KEEP_PAST_DAYS), now + pd.Timedelta(days=KEEP_FUTURE_DAYS)
    rows = []
    for coin, (_, pid, c) in match.items():
        data = files[pid]
        cum = _cumulative_unlocked(data)
        per_day = defaultdict(float)
        for e in (data.get("metadata") or {}).get("events") or []:
            if e.get("unlockType") != "cliff":
                continue   # linear emissions are a steady drip, not an event
            day = pd.Timestamp(float(e["timestamp"]), unit="s").normalize()
            if lo <= day <= hi:
                per_day[day] += sum(x or 0 for x in e.get("noOfTokens") or [])
        mark, vol = hl[coin]
        for day, tokens in per_day.items():
            prior = cum[cum.index < day.timestamp()]
            supply = float(prior.iloc[-1]) if len(prior) else 0.0
            if tokens <= 0 or supply <= 0:
                continue
            usd = tokens * c["current_price"]
            rows.append({"coin": coin, "date": day.date().isoformat(), "protocol": pid,
                         "tokens": tokens, "pct_supply": tokens / supply * 100,
                         "usd_est": usd, "hl_day_volume": vol,
                         "usd_vs_day_volume": usd / vol if vol else None})

    out = pd.DataFrame(rows, columns=["coin", "date", "protocol", "tokens", "pct_supply", "usd_est",
                                      "hl_day_volume", "usd_vs_day_volume"]).sort_values(["date", "coin"])
    tmp = CALENDAR_PATH + ".tmp"
    out.to_csv(tmp, index=False)
    os.replace(tmp, CALENDAR_PATH)
    tmp = PROTOCOL_MAP_PATH + ".tmp"
    with open(tmp, "w") as f:
        json.dump(pmap, f)
    os.replace(tmp, PROTOCOL_MAP_PATH)
    log(f"wrote {len(out)} cliff events to {CALENDAR_PATH}")
    return out


def load_calendar():
    """Cached on file mtime. Empty DataFrame if the calendar doesn't exist."""
    try:
        mtime = os.path.getmtime(CALENDAR_PATH)
    except OSError:
        return pd.DataFrame(columns=["coin", "date", "pct_supply", "usd_est"])
    if _cache["mtime"] != mtime:
        df = pd.read_csv(CALENDAR_PATH)
        df["date"] = pd.to_datetime(df["date"])
        _cache.update(mtime=mtime, df=df)
    return _cache["df"]


def calendar_age_days():
    try:
        return (time.time() - os.path.getmtime(CALENDAR_PATH)) / 86400
    except OSError:
        return None


def upcoming_unlock(coin, as_of=None, horizon_days=7):
    """Largest cliff (by % of supply) for `coin` from as_of's UTC date
    through horizon_days ahead, as a dict, or None. Never raises."""
    try:
        df = load_calendar()
        if df.empty:
            return None
        today = pd.Timestamp(as_of) if as_of is not None else pd.Timestamp.now(tz="UTC")
        if today.tzinfo is not None:
            today = today.tz_convert("UTC").tz_localize(None)
        today = today.normalize()
        g = df[(df["coin"] == coin) & (df["date"] >= today)
               & (df["date"] <= today + pd.Timedelta(days=horizon_days))]
        if g.empty:
            return None
        e = g.loc[g["pct_supply"].idxmax()]
        return {"date": e["date"].date().isoformat(), "days_until": int((e["date"] - today).days),
                "pct_supply": float(e["pct_supply"]), "usd_est": float(e["usd_est"])}
    except Exception:
        return None


def refresh_in_background_if_stale(max_age_days=STALE_AFTER_DAYS):
    """Cheap enough to call every cycle: kicks refresh_calendar() on a
    daemon thread only if the calendar is missing or older than
    max_age_days, none is already running, and the last attempt was over
    RETRY_FAILED_REFRESH_HOURS ago (so a failing source isn't hammered).
    The trading loop keeps using the existing file meanwhile (written
    atomically, so a reader never sees a half-written one)."""
    with _refresh_lock:
        age = calendar_age_days()
        if (_refresh_state["running"] or (age is not None and age < max_age_days)
                or time.time() - _refresh_state["last_attempt"] < RETRY_FAILED_REFRESH_HOURS * 3600):
            return False
        _refresh_state.update(running=True, last_attempt=time.time())

    def run():
        try:
            refresh_calendar()
            print("  [token-unlocks] calendar refreshed.")
        except Exception as e:
            print(f"  [token-unlocks] calendar refresh failed (non-fatal, old calendar kept): {e}")
        finally:
            _refresh_state["running"] = False
    threading.Thread(target=run, name="token-unlock-refresh", daemon=True).start()
    return True


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Build/show the token cliff-unlock calendar.")
    ap.add_argument("--refresh", action="store_true", help="rebuild the calendar now")
    ap.add_argument("--days", type=int, default=30, help="show cliffs in the next N days")
    ap.add_argument("--min-pct", type=float, default=1.0, help="hide cliffs smaller than this %% of supply")
    args = ap.parse_args()
    if args.refresh:
        refresh_calendar(verbose=True)
    df = load_calendar()
    now = pd.Timestamp.now(tz="UTC").tz_localize(None).normalize()
    show = df[(df["date"] >= now) & (df["date"] <= now + pd.Timedelta(days=args.days))
              & (df["pct_supply"] >= args.min_pct)]
    print(show.to_string(index=False) if not show.empty else "no cliffs in range")
