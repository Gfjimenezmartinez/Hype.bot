"""
================================================================
Whale Alert Listener — Standalone WebSocket Daemon (paid, on trial)
================================================================
2026-09-11 evaluation piece: the user is on whale-alert.io's "Alerts
API" 7-day trial ($29.95/month starting 2026-09-18 if not cancelled),
wired up here specifically to let them judge whether it's worth keeping
BEFORE that first real charge -- see the chat this was built in.

CRITICAL COVERAGE FINDING (verified against the live /status endpoint,
https://leviathan.whale-alert.io/status, no key needed):cross-referenced
against this bot's actual traded universe (data_loader.SYMBOLS |
COMMON_SYMBOLS -- Hyperliquid perpetuals ONLY, confirmed in that
module's own docstring, per explicit user instruction 2026-09-11 to
ignore anything not tradeable on Hyperliquid) -- of 72 traded tickers,
only 17 are covered by Whale Alert at ANY tier:
    ADA, BCH, BNB, BTC, CRV, DOGE, ENA, ETH, HYPE, LINK, LTC, PENDLE,
    SOL, TRX, UNI, WLFI
The other 55 are not tracked by this API at all -- INCLUDING ETHFI
ITSELF, the exact incident that started this whole feature. Whale Alert
would NOT have caught 2026-09-10's Arthur Hayes/ETHFI move even if it
had been running. It only adds real value for the 17 covered majors
above (real incremental coverage there: it catches ANY sufficiently
large whale move on those assets, not just moves from wallets already
on whale_wallets.py's curated list).

Architecture note: this is a WebSocket push feed, categorically
different from every other data source in this suite (news_feed.py's
RSS poll, whale_wallets.py's Etherscan poll, macro_events.py's static
calendar) -- all of those are "fetch on demand, cached for N minutes,"
callable from inside the normal per-cycle trading executor. A
WebSocket needs a persistent connection, which the executor's
run-once-per-cycle model can't hold. So this file has TWO roles:
  1. `main()` -- a standalone daemon you run SEPARATELY, alongside (not
     instead of) 30_live_executor.py. It holds the socket, reconnects on
     drop, and writes every alert to a local JSON cache
     (.cache/whale_alert_events.json).
  2. `get_whale_alert_signal()` -- the read side, a plain poll-cached-
     file function with the same shape as news_feed.get_position_news_
     signal() / whale_wallets.get_whale_wallet_signal(). news_feed.py
     imports and merges this in, so the executor itself needs zero
     changes -- exactly the same "merge in a new source" pattern
     macro_events.py and whale_wallets.py already use.
If the daemon isn't running, this file just goes stale and every call
into get_whale_alert_signal() returns no-signal -- fails open, never
blocks a cycle, matches every other source's contract here.
================================================================
"""

import os
import sys
import json
import time
import threading
from datetime import datetime, timezone, timedelta

import websocket
from dotenv import load_dotenv

from data_loader import CACHE_DIR

load_dotenv()
API_KEY = os.environ.get("WHALE_ALERT_API_KEY", "")
WS_URL = "wss://leviathan.whale-alert.io/ws"

EVENTS_PATH = os.path.join(CACHE_DIR, "whale_alert_events.json")
MAX_EVENTS_KEPT = 300     # rolling window -- get_whale_alert_signal() only ever looks at the last few hours anyway
EVENT_MAX_AGE_HOURS = 6.0 # same "is this still live" window news_feed.py/whale_wallets.py use
MIN_VALUE_USD = 250_000   # API's own floor is $100k; set a bit above it to cut routine-size noise

# ONLY tickers BOTH covered by Whale Alert's real /status list AND
# actually traded on Hyperliquid by this bot (see module docstring's
# 2026-09-11 cross-reference) -- subscribing to anything else is a
# silent no-op against Whale Alert's own tracked-asset list, so there's
# no reason to list more than this. Re-run the cross-reference (compare
# data_loader.SYMBOLS|COMMON_SYMBOLS against a fresh GET to
# https://leviathan.whale-alert.io/status) if the traded universe or
# Whale Alert's coverage changes.
SUBSCRIBED_SYMBOLS = ["ada", "bch", "bnb", "btc", "crv", "doge", "ena",
                       "eth", "hype", "link", "ltc", "pendle", "sol", "trx", "uni", "wlfi"]
SUBSCRIBED_BLOCKCHAINS = ["ethereum", "bitcoin", "bitcoin_cash", "dogecoin",
                           "litecoin", "solana", "ripple", "cardano", "tron", "hyperliquid"]


# ============================================================
# Shared event cache (written by main(), read by get_whale_alert_signal())
# ============================================================
def _load_events():
    if os.path.exists(EVENTS_PATH):
        try:
            with open(EVENTS_PATH) as f:
                return json.load(f)
        except Exception:
            pass
    return []


def _save_events(events):
    with open(EVENTS_PATH, "w") as f:
        json.dump(events[-MAX_EVENTS_KEPT:], f)


# ============================================================
# Daemon (run standalone: `python whale_alert_listener.py`)
# ============================================================
def _on_open(ws):
    print(f"[whale_alert_listener] connected -- subscribing to {len(SUBSCRIBED_SYMBOLS)} "
          f"symbols across {len(SUBSCRIBED_BLOCKCHAINS)} blockchains (min ${MIN_VALUE_USD:,.0f})...")
    ws.send(json.dumps({
        "type": "subscribe_alerts",
        "blockchains": SUBSCRIBED_BLOCKCHAINS,
        "symbols": SUBSCRIBED_SYMBOLS,
        "min_value_usd": MIN_VALUE_USD,
    }))


def _on_message(ws, message):
    try:
        data = json.loads(message)
    except Exception:
        return
    if data.get("type") == "subscribed_alerts":
        print(f"[whale_alert_listener] subscription confirmed: {message[:300]}")
        return
    if data.get("type") not in (None, "alert"):
        print(f"[whale_alert_listener] control message: {message[:300]}")
        return
    events = _load_events()
    events.append({**data, "_received_iso": datetime.now(timezone.utc).isoformat()})
    _save_events(events)
    amounts = data.get("amounts") or [{}]
    symbol = amounts[0].get("symbol", "?")
    value = amounts[0].get("value_usd", 0)
    print(f"[whale_alert_listener] ALERT: {data.get('transaction_type', '?')} {symbol} "
          f"${value:,.0f} on {data.get('blockchain', '?')}")


def _on_error(ws, error):
    print(f"[whale_alert_listener] error: {error}")


def _on_close(ws, code, msg):
    print(f"[whale_alert_listener] connection closed ({code}: {msg}) -- reconnecting in 10s...")


def main():
    if not API_KEY:
        print("WHALE_ALERT_API_KEY not set in .env -- nothing to do.")
        sys.exit(1)
    print("=" * 70)
    print("  WHALE ALERT LISTENER -- standalone daemon")
    print("  Run this ALONGSIDE 30_live_executor.py, not instead of it.")
    print("  It only writes to a shared cache file -- news_feed.py's merge")
    print("  step reads that file; the trading executor never opens this")
    print("  socket itself.")
    print(f"  Covers {len(SUBSCRIBED_SYMBOLS)}/72 traded tickers (Whale Alert doesn't track")
    print("  the rest at any tier -- see this file's own module docstring).")
    print("=" * 70)
    while True:
        try:
            ws = websocket.WebSocketApp(
                f"{WS_URL}?api_key={API_KEY}",
                on_open=_on_open, on_message=_on_message,
                on_error=_on_error, on_close=_on_close,
            )
            ws.run_forever(ping_interval=30, ping_timeout=10)
        except Exception as e:
            print(f"[whale_alert_listener] crashed: {e} -- reconnecting in 10s...")
        time.sleep(10)


# ============================================================
# Reader (imported by news_feed.py -- importing this module never
# starts the daemon; only `python whale_alert_listener.py` does)
# ============================================================
def get_whale_alert_signal(ticker: str, position_direction: str) -> dict:
    """
    Same {"adverse", "favorable", "severity", "direction", "whale",
    "reason", "headlines"} shape as news_feed.get_position_news_signal()/
    whale_wallets.get_whale_wallet_signal() -- news_feed.py merges this
    in too. Reads the local cache file the standalone daemon (this same
    module's main()) writes to -- if that process isn't running, this
    just goes stale and every call returns no-signal (fails open, never
    blocks a cycle).

    Direction read: exchange OUTFLOW (from an exchange to a non-exchange
    wallet) = accumulation = bullish; exchange INFLOW = likely
    distribution/selling = bearish. A transfer where neither side is
    tagged "exchange" has no reliable buy/sell read and is skipped --
    same "don't guess without a real signal" bar news_feed.py holds
    itself to. severity is always "extreme" -- every hit here is a
    single already-executed transaction above MIN_VALUE_USD, not a
    routine headline.
    """
    if ticker not in SUBSCRIBED_SYMBOLS and ticker.lower() not in SUBSCRIBED_SYMBOLS:
        return {"adverse": False, "favorable": False, "severity": None, "direction": None,
                "whale": False, "reason": "", "headlines": []}
    events = _load_events()
    cutoff = datetime.now(timezone.utc) - timedelta(hours=EVENT_MAX_AGE_HOURS)
    best = None
    for ev in events:
        try:
            recv_ts = datetime.fromisoformat(ev["_received_iso"])
        except Exception:
            continue
        if recv_ts < cutoff:
            continue
        amounts = ev.get("amounts") or []
        symbols_in_tx = {(a.get("symbol") or "").upper() for a in amounts}
        if ticker.upper() not in symbols_in_tx:
            continue
        from_type = (ev.get("from") or {}).get("owner_type", "")
        to_type = (ev.get("to") or {}).get("owner_type", "")
        direction = None
        if from_type == "exchange" and to_type != "exchange":
            direction = "bullish"    # leaving an exchange -- accumulation
        elif to_type == "exchange" and from_type != "exchange":
            direction = "bearish"    # moving TO an exchange -- likely to be sold
        if direction is None:
            continue
        if best is None or recv_ts > best["_ts"]:
            match = next((a for a in amounts if (a.get("symbol") or "").upper() == ticker.upper()), {})
            best = {"_ts": recv_ts, "direction": direction, "value_usd": match.get("value_usd")}

    if best is None:
        return {"adverse": False, "favorable": False, "severity": None, "direction": None,
                "whale": False, "reason": "", "headlines": []}

    adverse = ((position_direction == "SHORT" and best["direction"] == "bullish")
               or (position_direction == "LONG" and best["direction"] == "bearish"))
    val = f"${best['value_usd']:,.0f}" if best.get("value_usd") else "a large amount"
    verb = "left an exchange (accumulation)" if best["direction"] == "bullish" else "moved onto an exchange (likely selling)"
    reason = f"Whale Alert: {val} of {ticker} {verb} in the last {EVENT_MAX_AGE_HOURS:.0f}h"
    return {"adverse": adverse, "favorable": not adverse, "severity": "extreme",
            "direction": best["direction"], "whale": True, "reason": reason, "headlines": [reason]}


if __name__ == "__main__":
    main()
