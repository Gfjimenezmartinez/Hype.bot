"""Hyperliquid HIP-4 outcome markets -- public info API, read-only, no key.

{"type": "outcomeMeta"} lists every live outcome (ids change every recurring instance; a
settled outcome disappears). Descriptions are pipe-separated key:value. Kept here
(main-dex crypto perps only; checked live 2026-11-29):
  Recurring             class:priceBinary|underlying:BTC|expiry:20261130-0600|targetPrice:59549|period:1d
                        YES iff interpolated HL mark at expiry >= targetPrice.
  template:binaryPrice  perp:BTC|priceDescription:...|seconds:90|threshold:60000|time:20261129-1700
                        YES iff the price (averaged over `seconds`) >= threshold -- verified on
                        settled outcomes 52100/51640 (HYPE above threshold -> settleFraction 1.0).
  template:priceTouch   perp:BTC|...|target:68000|time:20261201-0000   YES iff touched before time.
Skipped: scalarPrice (linear payout), binaryPriceExternal (Chainlink feed), xyz:/HIP-3
perps, sports/politics.
Book: {"type": "l2Book", "coin": "#<10*outcome>"} is the merged YES book; NO ask = 1 - YES bid.
Result: {"type": "settledOutcome", "outcome": id} -> settleFraction (YES payout per share).
Fees (official fees page): no fee to open, fees charged on closing/settling, makers pay 0.
The settle rate is not published per market: we charge 0.07% of the payout (spot tier 0)
on recurring markets and 0.14% on deployer markets (deployerFeeScale 1.0 doubles it) --
conservative assumptions, see SETTLE_FEE.
"""
import time
from datetime import datetime, timezone

from core import hl

SETTLE_FEE = {"recurring": 0.0007, "deployer": 0.0014}
MAX_AHEAD_S = 8 * 86400


def parse_desc(s):
    out = {}
    for part in (s or "").split("|"):
        k, _, v = part.partition(":")
        if k:
            out[k] = v
    return out


def _t(s):
    try:
        return datetime.strptime(s, "%Y%m%d-%H%M").replace(tzinfo=timezone.utc).timestamp()
    except (TypeError, ValueError):
        return None


def _guess_dur(desc_text, period=None):
    if period:
        return {"1d": 86400, "1h": 3600, "15m": 900, "5m": 300, "1w": 604800}.get(period, 86400)
    t = desc_text.lower()
    for key, d in (("5-minute candle close", 300), ("15-minute", 900), ("1-hour", 3600), ("weekly", 604800)):
        if key in t:
            return d
    return 86400


def parse_outcome(o, perps):
    name, d = o.get("name", ""), parse_desc(o.get("description"))
    if name == "Recurring" and d.get("class") == "priceBinary":
        coin, K, end = d.get("underlying"), d.get("targetPrice"), _t(d.get("expiry"))
        kind, twap, fee, dur = "above", 0.0, SETTLE_FEE["recurring"], _guess_dur("", d.get("period"))
    elif name == "template:binaryPriceExternal" and "twap-60s" in d.get("feed", "") and d.get("shortName"):
        # settles on Chainlink's 60s TWAP stream -- the same price as Polymarket's Up/Down
        # markets (cross-venue arbitrage, b136). YES iff that TWAP >= threshold at `time`.
        coin, end, K = d.get("shortName"), _t(d.get("time")), d.get("threshold")
        kind, twap, fee, dur = "above", float(d.get("seconds") or 60), SETTLE_FEE["deployer"], 900
    elif name in ("template:binaryPrice", "template:priceTouch"):
        coin, end = d.get("perp"), _t(d.get("time"))
        K = d.get("threshold") if name.endswith("binaryPrice") else d.get("target")
        kind = "above" if name.endswith("binaryPrice") else "touch"
        twap = float(d.get("seconds") or 0) if kind == "above" else 0.0
        fee, dur = SETTLE_FEE["deployer"], _guess_dur(o.get("description", ""))
    else:
        return None
    if not coin or ":" in coin or coin not in perps or not end:
        return None
    try:
        K = float(K)
    except (TypeError, ValueError):
        return None
    oid = int(o["outcome"])
    # settlement price reference: two markets ladder-compare only if they settle on the SAME price
    if name == "template:binaryPriceExternal":
        ref = f"chainlink-twap{int(twap)}"            # same reference string as Polymarket's markets
    elif name == "Recurring":
        ref = "recurring-mark"
    else:
        ref = f"{name}|{d.get('priceDescription', '')}|{d.get('seconds', '')}|{o.get('venue', '')}"
    return {"venue": "hyperliquid", "id": str(oid), "coin": coin, "kind": kind, "K": K, "ref": ref,
            "start": end - dur, "end": end, "dur": dur, "twap_s": twap, "fee_rate": 0.0,
            "settle_fee": fee, "tick": 0.00001, "min_size": 1.0, "hl_coin": f"#{10 * oid}",
            "label": f"{coin} {'>=' if kind == 'above' else 'touch'} {K:g} @ {datetime.fromtimestamp(end, timezone.utc):%m-%d %H:%M}"}


def discover(now=None):
    now = now or time.time()
    meta = hl.info({"type": "outcomeMeta"}, weight=20, attempts=3)
    perps = set(hl.mids(ttl_s=60).keys())
    out = []
    for o in meta.get("outcomes", []):
        m = parse_outcome(o, perps)
        if m and now < m["end"] <= now + MAX_AHEAD_S:
            out.append(m)
    return out


def book(m):
    d = hl.info({"type": "l2Book", "coin": m["hl_coin"]}, weight=2, attempts=3)
    bids, asks = (d.get("levels") or [[], []])[:2]
    yb = (float(bids[0]["px"]), float(bids[0]["sz"])) if bids else (None, 0.0)
    ya = (float(asks[0]["px"]), float(asks[0]["sz"])) if asks else (None, 0.0)
    return {"t": time.time(),
            "yes": {"bid": yb[0], "bid_sz": yb[1], "ask": ya[0], "ask_sz": ya[1]},
            "no": {"bid": 1 - ya[0] if ya[0] is not None else None, "bid_sz": ya[1],
                   "ask": 1 - yb[0] if yb[0] is not None else None, "ask_sz": yb[1]}}


def resolution(market_id):
    try:
        d = hl.info({"type": "settledOutcome", "outcome": int(market_id)}, weight=2, attempts=2)
    except RuntimeError:
        return None
    try:
        return float(d["settleFraction"])
    except (TypeError, KeyError, ValueError):
        return None
