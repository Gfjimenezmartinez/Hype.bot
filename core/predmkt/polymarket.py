"""Polymarket crypto "Up or Down" markets -- public read-only endpoints, no key.

Discovery (Gamma): /events?series_slug=<coin>-up-or-down-<5m|15m|hourly|4h|daily>&closed=false
  &order=endDate&ascending=true. Market fields used: clobTokenIds (JSON string; [Up, Down]),
  eventStartTime, endDate, feeSchedule {rate, takerOnly}, orderPriceMinTickSize, orderMinSize,
  cryptoMarketConfig {twapLookbackSeconds}.
Resolution (checked 2026-11-29 on live markets): Up iff Chainlink 60s TWAP at the end >= the
  TWAP at the start ("price to beat"). Resolved markets show outcomePrices ["1","0"] (Up won).
Books (CLOB): POST https://clob.polymarket.com/books [{"token_id": ...}]; bids ascending,
  asks descending (best = last entry).
Fee (taker only): shares * rate * p * (1 - p); rate 0.05 on 5m/15m crypto, 0.01 otherwise
  (read per market from feeSchedule, never hardcoded). Makers pay nothing.
"""
import json
import time
from datetime import datetime, timezone

import requests

GAMMA = "https://gamma-api.polymarket.com"
CLOB = "https://clob.polymarket.com"
COINS = ("BTC", "ETH", "SOL", "XRP")
SERIES = {"5m": 300, "15m": 900, "hourly": 3600, "4h": 14400, "daily": 86400}
_s = requests.Session()
_s.headers["Accept-Encoding"] = "gzip"
stats = {"requests": 0, "errors": 0}


def _get(url, params=None):
    stats["requests"] += 1
    try:
        r = _s.get(url, params=params, timeout=15)
        r.raise_for_status()
        return r.json()
    except (requests.RequestException, ValueError):
        stats["errors"] += 1
        return None


def _ts(iso):
    return datetime.fromisoformat(iso.replace("Z", "+00:00")).timestamp() if iso else None


def parse_market(e, m, coin, dur):
    toks = json.loads(m.get("clobTokenIds") or "[]")
    if len(toks) != 2 or not m.get("enableOrderBook", True):
        return None
    end = _ts(m.get("endDate") or e.get("endDate"))
    start = _ts(m.get("eventStartTime") or e.get("startTime")) or (end - dur if end else None)
    fs = m.get("feeSchedule") or {}
    cmc = m.get("cryptoMarketConfig") or {}
    return {"venue": "polymarket", "id": m["slug"], "coin": coin, "kind": "updown", "K": None,
            "ref": f"chainlink-twap{int(float(cmc.get('twapLookbackSeconds') or 60))}",
            "start": start, "end": end, "dur": dur, "twap_s": float(cmc.get("twapLookbackSeconds") or 60),
            "fee_rate": float(fs.get("rate") or 0.0) if m.get("feesEnabled", True) else 0.0,
            "settle_fee": 0.0, "tick": float(m.get("orderPriceMinTickSize") or 0.01),
            "min_size": float(m.get("orderMinSize") or 5), "tokens": toks, "label": m.get("question", m["slug"])}


def discover(now=None, ahead=1):
    """Open Up/Down markets per coin and duration: the current window plus `ahead` upcoming."""
    now = now or time.time()
    out = []
    for coin in COINS:
        for rec, dur in SERIES.items():
            evs = _get(f"{GAMMA}/events", {"series_slug": f"{coin.lower()}-up-or-down-{rec}", "closed": "false",
                                           "end_date_min": datetime.fromtimestamp(now, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                                           "order": "endDate", "ascending": "true", "limit": 6}) or []
            kept = 0
            for e in evs:
                for m in e.get("markets") or []:
                    mk = parse_market(e, m, coin, dur)
                    if not mk or not mk["end"] or mk["end"] <= now or m.get("closed"):
                        continue
                    if mk["start"] > now + ahead * dur:
                        continue
                    out.append(mk)
                    kept += 1
                if kept > ahead:
                    break
    return out


def _side(levels, best_last=True):
    if not levels:
        return None, 0.0
    lv = levels[-1] if best_last else levels[0]
    return float(lv["price"]), float(lv["size"])


def books(markets):
    """{market id: snapshot} for up to ~250 markets in one request."""
    tok2 = {}
    for m in markets:
        tok2[m["tokens"][0]] = (m["id"], "yes")
        tok2[m["tokens"][1]] = (m["id"], "no")
    out = {}
    if not tok2:
        return out
    stats["requests"] += 1
    try:
        r = _s.post(f"{CLOB}/books", json=[{"token_id": t} for t in tok2], timeout=15)
        r.raise_for_status()
        rows = r.json()
    except (requests.RequestException, ValueError):
        stats["errors"] += 1
        return out
    now = time.time()
    for b in rows or []:
        key = tok2.get(b.get("asset_id"))
        if not key:
            continue
        bid, bsz = _side(b.get("bids"))
        ask, asz = _side(b.get("asks"))
        snap = out.setdefault(key[0], {"t": now})
        snap[key[1]] = {"bid": bid, "bid_sz": bsz, "ask": ask, "ask_sz": asz}
    return {k: v for k, v in out.items() if "yes" in v and "no" in v}


def resolution(market_id):
    """1.0 if Up won, 0.0 if Down won, None while unresolved."""
    m = _get(f"{GAMMA}/markets/slug/{market_id}")
    if not m or not m.get("closed"):
        return None
    try:
        p = [float(x) for x in json.loads(m.get("outcomePrices") or "[]")]
    except ValueError:
        return None
    if len(p) == 2 and max(p) == 1.0:
        return p[0]
    return None
