"""
================================================================
Whale Wallets — On-Chain Watchlist (Etherscan, free tier)
================================================================
news_feed.py's RSS-based whale detection (WHALE_ACTORS) only catches a
whale's OWN trade if it happens to get written up by CoinDesk/
CoinTelegraph -- confirmed 2026-09-10 that a real Arthur Hayes ETHFI buy
did NOT (mainstream RSS doesn't cover on-chain whale-wallet moves, that's
a specialized flash-news/on-chain-tracker niche, see that day's
diagnosis). A dedicated whale-tracking API (whale-alert.io) was
considered and rejected the same day -- turned out to have no real free
tier (7-day trial, then $29.95+/month), which both costs money and
breaks this suite's zero-paid-API-dependency design (see news_feed.py's
own docstring).

This is the free alternative: poll Etherscan's free-tier API directly
for ERC-20 token transfers involving a curated list of known whale
wallet addresses (WHALE_WALLETS below). Narrower than a full
whale-tracking service on purpose -- only catches wallets specifically
listed here, Ethereum/ERC-20 tokens only (not BTC, not other L1s) -- but
zero ongoing cost and no signup beyond a free Etherscan API key, same
"no paid dependency" bar news_feed.py already holds itself to.

Setup: free key at etherscan.io/register -> API Keys, set as the
ETHERSCAN_API_KEY environment variable. Degrades to "unavailable, skip"
(never raises, never blocks a trading cycle) if the key is missing or
any request fails -- same fail-open contract as news_feed.py's own RSS
fetch.

Deliberately no USD-value filtering here (v1) -- that would need a
second price-lookup API call per token. The wallet curation itself
(only genuinely large, known market-moving actors) plus restricting to
the exact ticker of a position already open does most of the real
filtering; the reason string always surfaces the raw token amount so a
human glancing at an alert can judge scale themselves.
================================================================
"""

import os
import time
from datetime import datetime, timezone, timedelta

import requests
from dotenv import load_dotenv

from data_loader import CACHE_DIR, get_or_refresh_cache

load_dotenv()   # picks up ETHERSCAN_API_KEY from .env (gitignored) -- same
                # file already used for HL_ACCOUNT_ADDRESS/HL_AGENT_PRIVATE_KEY,
                # just actually loaded now (nothing in this suite called
                # load_dotenv() before this). Harmless if .env is missing.
ETHERSCAN_API_KEY = os.environ.get("ETHERSCAN_API_KEY", "")
# v2 (2026-09-11 fix): Etherscan retired the v1 endpoint
# (api.etherscan.io/api) -- confirmed live, it now returns "deprecated V1
# endpoint" for every call regardless of key validity, which this file's
# original _fetch_wallet_transfers() would have silently swallowed as
# "no transactions" forever (status != "1" -> return [], no error
# surfaced). v2 uses ONE base URL for every chain, selected by chainid
# (1 = Ethereum mainnet, what every WHALE_WALLETS address here is on).
ETHERSCAN_BASE = "https://api.etherscan.io/v2/api"
ETHERSCAN_CHAIN_ID = 1

_CACHE_PATH = os.path.join(CACHE_DIR, "whale_wallet_transfers.json")
_CACHE_TTL_HOURS = 1.0 / 6.0   # 10 minutes -- same live cadence as news_feed.py's RSS cache

# Curated known whale wallets -- address -> {label, tickers}. "tickers":
# None means "any ERC-20 transfer this address makes counts" (still
# filtered down to the ticker of whatever position is actually open by
# the caller -- see get_whale_wallet_signal()'s own `symbol != ticker`
# check -- so leaving this None everywhere below is safe, not noisy: it
# only ever matters for a ticker this bot currently holds a position in).
# Each address here is Etherscan's own public name-tag for that
# person/entity (etherscan.io's curated tag system), re-verified
# 2026-09-10 -- addresses without a confident Etherscan tag were left out
# rather than guessed at (a wrong wallet-to-person attribution here is
# worse than no coverage at all -- it fires on someone else's trades).
#
# IMPORTANT SCOPE LIMIT: this whole module is Ethereum/ERC-20 only
# (Etherscan's API). Michael Saylor/Strategy's BTC treasury -- probably
# the single most market-moving "whale" name in WHALE_ACTORS
# (news_feed.py) -- is NOT trackable here at all; it holds Bitcoin, not
# an Ethereum asset, so there is no on-chain wallet for Etherscan to
# watch. Saylor coverage stays headline-only (news_feed.py's RSS check)
# until/unless a Bitcoin-chain equivalent (e.g. mempool.space, also free)
# gets wired in separately. Tom Lee/BitMine's ETH treasury address was
# also searched for and NOT found with enough confidence to add --
# BitMine hasn't published one, only aggregate holdings.
WHALE_WALLETS = {
    "0x6cd66DbdFe289ab83d7311B668ADA83A12447e21": {
        "label": "Arthur Hayes / Maelstrom", "tickers": None,
    },
    "0xd8dA6BF26964aF9D7eEd9e03E53415D37aA96045": {
        "label": "Vitalik Buterin", "tickers": None,
    },
    "0x3DdfA8eC3052539b6C9549F12cEA2C295cfF5296": {
        "label": "Justin Sun", "tickers": None,
    },
    "0x5be9A4959308A0D0C7BC0870e319314D8d957dbb": {
        "label": "World Liberty Financial (Trump-linked) multisig treasury", "tickers": None,
    },
}

HEADLINE_MAX_AGE_HOURS = 6.0   # a transfer older than this isn't "live" anymore -- same window news_feed.py uses

BUY_DIRECTION = "bullish"    # a tracked wallet RECEIVING tokens = accumulating
SELL_DIRECTION = "bearish"   # a tracked wallet SENDING tokens = distributing


def _fetch_wallet_transfers(address: str) -> list:
    if not ETHERSCAN_API_KEY:
        return []
    try:
        r = requests.get(ETHERSCAN_BASE, params={
            "chainid": ETHERSCAN_CHAIN_ID, "module": "account", "action": "tokentx",
            "address": address, "sort": "desc", "page": 1, "offset": 25,
            "apikey": ETHERSCAN_API_KEY,
        }, timeout=10)
        r.raise_for_status()
        data = r.json()
        if data.get("status") != "1":
            return []   # "0" status covers both "no key/rate-limited" and "no transactions" -- either way, nothing to act on
        return data.get("result", [])
    except Exception:
        return []   # one dead endpoint/rate-limit should never block a trading cycle


def _fetch_all_wallet_transfers() -> list:
    if not ETHERSCAN_API_KEY:
        return []
    out = []
    for address, meta in WHALE_WALLETS.items():
        for tx in _fetch_wallet_transfers(address):
            out.append({**tx, "_wallet_address": address, "_wallet_label": meta["label"],
                        "_wallet_tickers": meta["tickers"]})
        # No artificial sleep here (2026-09-11, cut during a pre-launch timing
        # pass -- real cost measured, this was flat dead time on the critical
        # path once per 10-min cache window). Free-tier Etherscan allows 5
        # req/sec; at WHALE_WALLETS' current size (4), the real HTTP
        # round-trip per request already exceeds 200ms, giving adequate
        # natural spacing without an explicit delay. Re-add pacing (or
        # switch to a token-bucket) if this list grows past ~10 wallets,
        # where round-trip latency alone might not guarantee staying under
        # the limit.
    return out


def _get_cached_transfers() -> list:
    return get_or_refresh_cache(_CACHE_PATH, _CACHE_TTL_HOURS, _fetch_all_wallet_transfers)


def get_whale_wallet_signal(ticker: str, position_direction: str) -> dict:
    """
    Same {"adverse", "favorable", "severity", "direction", "whale",
    "reason", "headlines"} shape as news_feed.get_position_news_signal()
    -- news_feed.py merges this in directly (see that function), so
    nothing in the live executors needs to change to pick this up, same
    pattern macro_events.py already uses to merge its own calendar with
    news_feed's live RSS check.

    severity is always "extreme" here -- every hit IS a named whale's own
    on-chain trade, by construction; there's no "moderate" tier the way
    a routine headline has.
    """
    if not ETHERSCAN_API_KEY:
        return {"adverse": False, "favorable": False, "severity": None, "direction": None,
                "whale": False, "reason": "", "headlines": []}
    try:
        transfers = _get_cached_transfers()
    except Exception as e:
        return {"adverse": False, "favorable": False, "severity": None, "direction": None,
                "whale": False, "reason": f"whale-wallet check failed ({e})", "headlines": []}

    cutoff = datetime.now(timezone.utc) - timedelta(hours=HEADLINE_MAX_AGE_HOURS)
    best = None
    for tx in transfers:
        try:
            ts = datetime.fromtimestamp(int(tx["timeStamp"]), tz=timezone.utc)
        except Exception:
            continue
        if ts < cutoff:
            continue
        symbol = (tx.get("tokenSymbol") or "").upper()
        if symbol != ticker:
            continue
        wanted = tx["_wallet_tickers"]
        if wanted is not None and symbol not in wanted:
            continue
        try:
            decimals = int(tx.get("tokenDecimal", 18))
            raw_amount = float(tx["value"]) / (10 ** decimals)
        except Exception:
            continue
        is_receive = tx.get("to", "").lower() == tx["_wallet_address"].lower()
        direction = BUY_DIRECTION if is_receive else SELL_DIRECTION
        if best is None or ts > best["_ts"]:   # most recent qualifying transfer wins
            best = {"_ts": ts, "direction": direction, "label": tx["_wallet_label"],
                    "symbol": symbol, "amount": raw_amount}

    if best is None:
        return {"adverse": False, "favorable": False, "severity": None, "direction": None,
                "whale": False, "reason": "", "headlines": []}

    adverse = ((position_direction == "SHORT" and best["direction"] == "bullish")
               or (position_direction == "LONG" and best["direction"] == "bearish"))
    verb = "bought" if best["direction"] == "bullish" else "sold"
    reason = (f"on-chain whale {best['direction']} signal on {ticker}: {best['label']} {verb} "
              f"~{best['amount']:,.0f} {best['symbol']} in the last {HEADLINE_MAX_AGE_HOURS:.0f}h")
    return {"adverse": adverse, "favorable": not adverse, "severity": "extreme",
            "direction": best["direction"], "whale": True, "reason": reason, "headlines": [reason]}
