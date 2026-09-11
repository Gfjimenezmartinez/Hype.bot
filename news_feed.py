"""
================================================================
News Feed — Live Headlines (the "Bloomberg terminal" piece)
================================================================
macro_events.py's calendar only knows about DATED, SCHEDULED events --
it has no way to catch anything unscheduled: a surprise ruling, a hack,
an exchange announcement, or (2026-08-19, real example) Trump saying on
camera "the CFTC is working to bring Hyperliquid to the U.S." -- more
specific and more immediately market-moving than anything a calendar
entry could have predicted, and HYPE jumped 11% on that exact headline
within minutes.

Pulls real headlines from free crypto news RSS feeds -- no API key, no
signup, matches this suite's zero-new-dependency philosophy (stdlib XML
parsing + the `requests` this file already imports for Telegram alerts
elsewhere). Tags each headline by (a) a curated high-impact keyword
list and (b) ticker/name mentions, and exposes the SAME
{"active"/"score_bump"/"conviction_mult"/"reason"} shape as
macro_events.get_event_risk() -- macro_events.py merges this in
directly, so nothing in the two live executors needed to change to
pick this up.

Deliberately headline-only, not sentiment/summarization -- classifying
"is this bullish or bearish" from a headline alone is a much harder,
noisier problem than "is this important enough to cool off new entries
for a bit," and the dampener here doesn't care about direction anyway
(same bidirectional design as macro_events.py's calendar dampener).
================================================================
"""

import os
import re
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone

import requests

from data_loader import CACHE_DIR, get_or_refresh_cache, DISPLAY_NAMES
import whale_wallets
import whale_alert_listener

_CACHE_PATH = os.path.join(CACHE_DIR, "news_feed_headlines.json")
# Deliberately short -- this is the one cache in the whole suite meant
# to be "live". The daily-bar/funding caches elsewhere are fine at
# 12-24h because their underlying data doesn't change that fast;
# headlines do. 10 minutes balances freshness against not hammering
# the RSS endpoints every single trading cycle (executors can run
# every 3-15 min in --loop).
_CACHE_TTL_HOURS = 1.0 / 6.0

# Free, no-signup crypto news RSS feeds.
RSS_SOURCES = {
    "CoinDesk": "https://www.coindesk.com/arc/outboundfeeds/rss/",
    "CoinTelegraph": "https://cointelegraph.com/rss",
}

# Only headlines from the last this-many-hours count as "live" -- an
# old cached headline shouldn't keep dampening entries forever if the
# feed happens to be slow to roll over.
HEADLINE_MAX_AGE_HOURS = 6.0

# High-impact keywords -- deliberately curated/conservative rather than
# "any headline at all", so routine market-commentary noise doesn't
# trigger the dampener every cycle. Case-insensitive substring match
# against the headline title. Extend this list as new incident classes
# show up (this one was seeded from the 2026-08-19 White House summit +
# Hyperliquid SEC/CFTC incident).
IMPACT_KEYWORDS = [
    "sec ", " sec,", "cftc", "fomc", "federal reserve", "the fed", "rate cut",
    "rate hike", "white house", "congress", "senate", "clarity act",
    "executive order", "lawsuit", "sues", "sued", "hack", "exploit",
    "hacked", "exchange halt", "bankrupt", "etf approv", "etf reject",
    "regulation", "regulator", "sanctions", "indictment", "liquidat",
    "delist", "unlock", "shutdown", "hearing",
]

# Name -> ticker, built from data_loader's DISPLAY_NAMES (covers the
# suite's COMMON_SYMBOLS) plus aliases/majors headlines actually use by
# name rather than ticker. Not exhaustive over the full ~230-market
# Hyperliquid universe -- covers majors and this account's actual
# traded tickers; extend as needed rather than trying to enumerate
# every listed coin (diminishing returns, rising false-positive risk
# from short tickers colliding with ordinary English words).
_NAME_TO_TICKER = {name.lower(): tkr for tkr, name in DISPLAY_NAMES.items()}
_NAME_TO_TICKER.update({
    "ripple": "XRP", "avalanche": "AVAX", "uniswap": "UNI", "cardano": "ADA",
    "dogecoin": "DOGE", "chainlink": "LINK", "aave": "AAVE", "binance": "BNB",
    "polkadot": "DOT", "tron": "TRX", "polygon": "MATIC",
})
# Reverse-safe ticker matching: only for tickers whose symbol is
# distinctive enough not to collide with ordinary words when matched as
# an UPPERCASE whole-word token (headlines write tickers in caps).
_SAFE_TICKER_SYMBOLS = {"BTC", "ETH", "XRP", "SOL", "AVAX", "UNI", "ADA",
                         "DOGE", "LINK", "AAVE", "BNB", "DOT", "HYPE",
                         "ETHFI", "ONDO", "LIT", "LDO", "NEAR", "FET", "TRX"}

SCORE_BUMP = 8.0            # slightly stronger than macro_events.py's calendar
CONVICTION_MULT = 0.75      # dampener -- this is confirmed happening RIGHT NOW,
                             # not a scheduled date still days out.

# ============================================================
# Position-aware directional check (2026-09-10)
# ============================================================
# Real incident: a live ETHFI SHORT was held straight through BitMEX
# founder Arthur Hayes publicly buying ETHFI. get_live_event_risk() above
# would not have caught this even in principle -- (a) it only ever
# dampens NEW entries, never touches a position already open, and (b) its
# IMPACT_KEYWORDS are all macro/regulatory words; nothing about a named
# individual buying/selling a coin. This section adds that second,
# narrower capability: given a ticker and the side we're currently
# holding it on, decide whether live news is FOR or AGAINST that
# position specifically, so a caller (manage_open_positions() in
# 30_live_executor.py) can act on an open position, not just cool off new
# ones.
#
# Deliberately still conservative: unlike get_live_event_risk() (any
# impact headline is enough, direction doesn't matter for a dampener),
# this only fires when a direction can actually be inferred -- an
# undirected regulatory headline ("SEC announces new crypto framework")
# still isn't "bad" or "good" for a specific side without more, so it's
# left alone here (get_live_event_risk() already handles it for entries).

# Named market-moving actors whose OWN trades are news. Value is the
# ticker(s) this actor is conventionally associated with, used to widen
# ticker attribution when a headline names the actor but the coin itself
# isn't a recognized ticker mention (e.g. a small-cap not in
# _SAFE_TICKER_SYMBOLS/_NAME_TO_TICKER) -- NOT used to restrict which
# ticker an actor-hit can apply to; an explicit _tag_headline() ticker
# match always takes priority. Curated, not exhaustive -- extend as new
# market-moving figures show up (this list was seeded from the 2026-09-10
# Arthur Hayes/ETHFI incident).
WHALE_ACTORS = {
    "michael saylor": ["BTC"], "saylor": ["BTC"], "microstrategy": ["BTC"],
    "tom lee": ["ETH"], "fundstrat": ["ETH"], "bitmine": ["ETH"],
    "arthur hayes": ["ETH", "BTC"], "maelstrom": ["ETH", "BTC"],
    "vitalik buterin": ["ETH"], "vitalik": ["ETH"],
    "changpeng zhao": ["BNB"], "cz binance": ["BNB"],
    "justin sun": ["TRX"],
    "mike novogratz": ["BTC", "ETH"], "galaxy digital": ["BTC", "ETH"],
    "blackrock": ["BTC", "ETH"], "ishares": ["BTC", "ETH"],
    "grayscale": ["BTC", "ETH"], "bitwise": ["BTC", "ETH"], "fidelity": ["BTC", "ETH"],
    "world liberty financial": ["ETH", "TRX"],
}

BUY_VERBS = ["buys", "buying", "bought", "accumulat", "acquir", "adds to",
             "scoops up", "loads up on", "increases holdings", "purchases",
             "adds exposure", "adds bitcoin", "adds ethereum"]
SELL_VERBS = ["sells", "selling", "sold", "dumps", "dumped", "liquidat",
              "offloads", "reduces holdings", "exits position", "unloads",
              "trims holdings"]

# Directional subsets of IMPACT_KEYWORDS above -- most of that list is
# deliberately ambiguous (FOMC, "the Fed", regulation in general) and
# stays undirected on purpose; these are the ones with a clear enough
# sign to drive an automatic close/flip without a buy/sell verb attached.
IMPACT_BEARISH_KEYWORDS = ["hack", "exploit", "hacked", "delist", "bankrupt",
                            "lawsuit", "sues", "sued", "indictment", "sanctions",
                            "etf reject", "shutdown"]
IMPACT_BULLISH_KEYWORDS = ["etf approv"]

# War/geopolitical shock -- risk-off for crypto broadly regardless of
# ticker (user-requested 2026-09-10: "Trump and war ... can affect
# price"). Checked market-wide (no ticker match required), same as
# get_live_event_risk()'s ticker=None case above. A de-escalation
# headline flips the read back to risk-on rather than staying bearish.
GEOPOLITICAL_RISK_OFF_KEYWORDS = [
    "war", "invasion", "invades", "invaded", "military strike", "airstrike",
    "missile", "martial law", "coup", "troops deployed", "declares war",
]
GEOPOLITICAL_RISK_ON_KEYWORDS = [
    "ceasefire", "cease-fire", "peace deal", "peace agreement",
    "de-escalat", "truce",
]


def get_position_news_signal(ticker: str, position_direction: str) -> dict:
    """
    Directional check for a position ALREADY OPEN in `ticker`
    ("LONG"/"SHORT"). Returns:
      {"adverse": bool, "favorable": bool, "severity": "extreme"|"moderate"|None,
       "direction": "bullish"|"bearish"|None, "whale": bool, "reason": str,
       "headlines": [...]}
    `adverse`/`favorable` are both False when nothing with a determinable
    direction is live right now -- there's deliberately no "unknown, act
    anyway" case here (see module docstring for why).

    severity="extreme" ONLY for a named WHALE_ACTORS hit combined with an
    explicit buy/sell verb -- a specific, already-executed trade by real
    capital, categorically more actionable than a routine headline.
    Everything else directional (impact keywords, geopolitical risk-off/
    on) caps out at "moderate". Callers are expected to auto-CLOSE an
    adverse position on any hit, but only consider FLIPPING it on
    severity=="extreme" (2026-09-10 explicit user decision).
    """
    try:
        headlines = get_recent_headlines()
    except Exception as e:
        return {"adverse": False, "favorable": False, "severity": None, "direction": None,
                "whale": False, "reason": f"news feed check failed ({e})", "headlines": []}

    best = None
    for h in headlines:
        title = h["title"]
        low = title.lower()
        tickers = h["tickers"]

        whale_names_hit = [a for a in WHALE_ACTORS if a in low]
        actor_ticker_match = any(ticker in WHALE_ACTORS[a] for a in whale_names_hit)
        ticker_relevant = ticker in tickers or actor_ticker_match
        is_risk_off = any(kw in low for kw in GEOPOLITICAL_RISK_OFF_KEYWORDS)
        is_risk_on = any(kw in low for kw in GEOPOLITICAL_RISK_ON_KEYWORDS)

        if not ticker_relevant and not (is_risk_off or is_risk_on):
            continue   # not about this ticker, and not a market-wide shock either

        whale_hit = bool(whale_names_hit) and ticker_relevant
        has_buy = any(v in low for v in BUY_VERBS)
        has_sell = any(v in low for v in SELL_VERBS)

        direction = None
        if whale_hit and has_buy and not has_sell:
            direction = "bullish"
        elif whale_hit and has_sell and not has_buy:
            direction = "bearish"
        elif is_risk_off and not is_risk_on:
            direction = "bearish"
        elif is_risk_on:
            direction = "bullish"
        elif ticker_relevant and any(kw in low for kw in IMPACT_BEARISH_KEYWORDS):
            direction = "bearish"
        elif ticker_relevant and any(kw in low for kw in IMPACT_BULLISH_KEYWORDS):
            direction = "bullish"
        elif ticker_relevant and has_buy and not has_sell:
            direction = "bullish"
        elif ticker_relevant and has_sell and not has_buy:
            direction = "bearish"

        if direction is None:
            continue   # something's happening, but no confident direction -- skip

        severity = "extreme" if (whale_hit and (has_buy or has_sell)) else "moderate"
        rank = 2 if severity == "extreme" else 1
        if best is None or rank > best["_rank"]:
            best = {"_rank": rank, "direction": direction, "severity": severity,
                    "whale": whale_hit, "title": title}

    # Merge in whale_wallets.py's on-chain check (2026-09-10) -- same
    # pattern macro_events.py already uses to merge its own calendar with
    # this file's live RSS check: each source answers independently, the
    # higher-severity one wins. An on-chain wallet hit is always
    # severity="extreme" by construction (see that module), so it only
    # ever loses to another extreme headline hit, never to a moderate one.
    try:
        wallet_sig = whale_wallets.get_whale_wallet_signal(ticker, position_direction)
    except Exception as e:
        wallet_sig = {"severity": None, "reason": f"whale-wallet check failed ({e})"}
    if wallet_sig["severity"] is not None:
        rank = 2   # "extreme" always
        if best is None or rank > best["_rank"]:
            best = {"_rank": rank, "direction": wallet_sig["direction"], "severity": "extreme",
                    "whale": True, "title": wallet_sig["reason"]}

    # Merge in whale_alert_listener.py's paid WebSocket feed (2026-09-11,
    # on trial) -- same merge pattern as whale_wallets.py just above. Only
    # ever has anything to say for the ~17 Hyperliquid-traded tickers
    # Whale Alert actually covers (see that module's docstring) -- a
    # no-signal result for anything else, including ETHFI, is expected
    # and correct, not a bug.
    try:
        alert_sig = whale_alert_listener.get_whale_alert_signal(ticker, position_direction)
    except Exception as e:
        alert_sig = {"severity": None, "reason": f"whale-alert check failed ({e})"}
    if alert_sig["severity"] is not None:
        rank = 2   # "extreme" always
        if best is None or rank > best["_rank"]:
            best = {"_rank": rank, "direction": alert_sig["direction"], "severity": "extreme",
                    "whale": True, "title": alert_sig["reason"]}

    if best is None:
        return {"adverse": False, "favorable": False, "severity": None, "direction": None,
                "whale": False, "reason": "", "headlines": []}

    adverse = ((position_direction == "SHORT" and best["direction"] == "bullish")
               or (position_direction == "LONG" and best["direction"] == "bearish"))
    tag = "whale-driven" if best["whale"] else "news"
    reason = f"{tag} {best['direction']} signal on {ticker} ({best['severity']}): \"{best['title']}\""
    return {"adverse": adverse, "favorable": not adverse, "severity": best["severity"],
            "direction": best["direction"], "whale": best["whale"], "reason": reason,
            "headlines": [best["title"]]}


def _fetch_source(name: str, url: str) -> list:
    try:
        r = requests.get(url, timeout=10, headers={"User-Agent": "Mozilla/5.0"})
        r.raise_for_status()
        root = ET.fromstring(r.content)
    except Exception:
        return []   # one dead/slow feed should never take down the whole check
    out = []
    for item in root.findall(".//item"):
        title = (item.findtext("title") or "").strip()
        pub = item.findtext("pubDate")
        if not title:
            continue
        out.append({"source": name, "title": title, "pubDate": pub})
    return out


def _fetch_all_headlines() -> list:
    headlines = []
    for name, url in RSS_SOURCES.items():
        headlines += _fetch_source(name, url)
    return headlines


def _get_cached_headlines() -> list:
    return get_or_refresh_cache(_CACHE_PATH, _CACHE_TTL_HOURS, _fetch_all_headlines)


def _is_recent(pub_date_str, max_age_hours) -> bool:
    if not pub_date_str:
        return True   # missing timestamp -- don't silently drop it, treat as current
    try:
        dt = datetime.strptime(pub_date_str, "%a, %d %b %Y %H:%M:%S %z")
    except Exception:
        return True
    age_h = (datetime.now(timezone.utc) - dt).total_seconds() / 3600
    return age_h <= max_age_hours


def _tag_headline(title: str) -> dict:
    low = title.lower()
    impact = any(kw in low for kw in IMPACT_KEYWORDS)
    tickers = set()
    for word, tkr in _NAME_TO_TICKER.items():
        if re.search(r"\b" + re.escape(word) + r"\b", low):
            tickers.add(tkr)
    for sym in _SAFE_TICKER_SYMBOLS:
        if re.search(r"\b" + sym + r"\b", title):   # case-sensitive, tickers are caps
            tickers.add(sym)
    return {"impact": impact, "tickers": sorted(tickers)}


def get_recent_headlines(hours: float = HEADLINE_MAX_AGE_HOURS) -> list:
    """All recent headlines, tagged, newest-feed-order (not time-sorted --
    RSS feeds are already roughly newest-first). Useful for a dashboard
    panel, not just the dampener check below."""
    raw = _get_cached_headlines()
    out = []
    for h in raw:
        if not _is_recent(h.get("pubDate"), hours):
            continue
        tag = _tag_headline(h["title"])
        out.append({**h, **tag})
    return out


def get_live_event_risk(ticker: str = None) -> dict:
    """
    Same shape as macro_events.get_event_risk(). `ticker=None` checks
    market-wide impact headlines only (no ticker mention required).
    For a specific ticker: active if EITHER a high-impact headline
    mentions that ticker by name, OR a high-impact headline mentions no
    specific known ticker at all (market-wide by default -- "the SEC
    announced new crypto rules" affects everything even if it doesn't
    say "BTC").
    """
    try:
        headlines = get_recent_headlines()
    except Exception as e:
        return {"active": False, "score_bump": 0.0, "conviction_mult": 1.0,
                "reason": f"news feed check failed ({e}), skipping", "headlines": []}

    hits = []
    for h in headlines:
        if not h["impact"]:
            continue
        if ticker is None:
            if not h["tickers"]:
                hits.append(h)
        elif ticker in h["tickers"] or not h["tickers"]:
            hits.append(h)

    if not hits:
        return {"active": False, "score_bump": 0.0, "conviction_mult": 1.0, "reason": "", "headlines": []}

    titles = [h["title"] for h in hits[:3]]
    reason = (f"live news ({ticker or 'market-wide'}): " + " | ".join(titles)
              + f" -- score floor +{SCORE_BUMP:.0f}, conviction x{CONVICTION_MULT:.2f}")
    return {"active": True, "score_bump": SCORE_BUMP, "conviction_mult": CONVICTION_MULT,
            "reason": reason, "headlines": hits}
