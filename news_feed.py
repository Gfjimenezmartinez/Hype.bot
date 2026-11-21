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
from datetime import datetime, timezone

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
    "sec", "cftc",   # was "sec " / " sec,": the space defeated _has's word-boundary lookahead
                     # ("The SEC said" never matched); _has already rejects "second"/"secure"
    # 2026-11-19: these four had slid into the comment above, so Fed headlines never dampened.
    "fomc", "federal reserve", "the fed", "rate cut",
    "rate hike", "white house", "congress", "senate", "clarity act",
    "executive order", "lawsuit", "sues", "sued", "hack", "exploit",
    "hacked", "exchange halt", "bankrupt", "etf approv", "etf reject",
    "regulation", "regulator", "sanctions", "indictment", "liquidat",
    "delist", "unlock", "shutdown", "hearing",
]

# Incident words that only mean something for the coin they name. A headline
# hitting ONLY these and naming no known ticker is not market-wide: 2026-10-22,
# "PHP flaw draws millions of exploit attempts, Cloudflare CEO warns" (a web-
# security story) dampened all 59 coins for 6h and disabled every density fade.
# Still a full impact hit when the headline names the ticker being checked.
TICKER_ONLY_IMPACT_KEYWORDS = {"hack", "hacked", "exploit", "lawsuit", "sues", "sued",
                               "indictment", "delist", "unlock"}

# Regulator names alone are not market-wide: 2026-11-19, "Trump's SEC nominee Johnson
# backs formal rulemaking for tokenized stock trading" dampened all 46 coins for ~8h
# and blocked every short that scored 65-72. An SEC/CFTC headline that names no coin
# counts as market-wide only with an enforcement / ruling word beside it. A headline
# naming a coin still hits that coin either way.
REGULATOR_NAME_KEYWORDS = {"sec", "cftc"}
REGULATOR_ACTION_KEYWORDS = [
    "sues", "sued", "lawsuit", "charges", "charged", "crackdown", "enforcement",
    "subpoena", "wells notice", "ban", "bans", "banned", "halt", "halts", "emergency",
    "etf", "approves", "approved", "approval", "rejects", "rejected", "denies", "denied",
    "settle", "settles", "settlement", "fine", "fines", "fined", "freeze", "seize", "seized",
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
# Whole-word keyword matching (2026-10-07). Plain substring tests (`kw in low`)
# produced false hits that the live bot acted on: "sues" in "issues", "sued" in
# "pursued", "hack" in "hackathon", "war" in "warn"/"reward"/"toward"/"software",
# "coup" in "coupon", "sold" in "soldier". A market-wide risk-off false hit marks
# EVERY coin bearish, and manage_open_positions() force-closes every long on it.
# Keywords in _STEM_KEYWORDS are deliberate word stems and keep prefix matching.
_STEM_KEYWORDS = {"de-escalat", "accumulat", "acquir", "liquidat", "etf approv"}
_KW_RE_CACHE = {}


def _has(kw, low):
    rx = _KW_RE_CACHE.get(kw)
    if rx is None:
        tail = "" if kw in _STEM_KEYWORDS else r"(?![a-z0-9])"
        rx = _KW_RE_CACHE[kw] = re.compile(r"(?<![a-z0-9])" + re.escape(kw) + tail)
    return rx.search(low) is not None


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

# Macro economic data surprises -- market-wide, regardless of ticker (same
# scope as the geopolitical risk-off/on pair above: no ticker mention
# required). 2026-09-11, direct response to a real gap found live:
# macro_events.py's calendar dampener only cools NEW entries heading INTO
# a scheduled CPI/PPI/jobs print, and is deliberately direction-agnostic
# (no way to know which way a surprise breaks beforehand). But once the
# actual number lands, nothing was watching the RESULT -- confirmed live
# 2026-09-11: CPI printed cooler than expected, crypto rallied, and
# existing SHORTs opened before the print went red with no reactive
# signal watching for it (IMPACT_BEARISH/BULLISH_KEYWORDS above only
# cover corporate/regulatory events like hacks and ETF decisions, not
# economic data surprises).
#
# Requires a macro-context term AND a surprise-direction phrase TOGETHER
# (not either alone) -- "beats expectations" by itself is far too generic
# (matches any company's quarterly earnings headline).
MACRO_DATA_CONTEXT_KEYWORDS = [
    "cpi", "ppi", "inflation", "consumer price", "producer price",
    "jobs report", "nonfarm payroll", "non-farm payroll", "unemployment rate",
    "gdp", "pce", "retail sales", "fomc", "fed decision", "rate decision",
    "interest rate",
]
# Cooler-than-expected data / dovish Fed action -- reads BULLISH for risk
# assets (crypto rallies on rising rate-cut odds).
MACRO_BULLISH_SURPRISE_KEYWORDS = [
    "cooler than expected", "cools more than expected", "below expectations",
    "misses expectations", "miss estimates", "lower than forecast",
    "lower than expected", "softer than expected", "slows more than expected",
    "rate cut", "cuts rates", "cut rates", "dovish",
]
# Hotter-than-expected data / hawkish Fed action -- reads BEARISH for risk
# assets (crypto sells off on fading rate-cut odds / tighter policy).
MACRO_BEARISH_SURPRISE_KEYWORDS = [
    "hotter than expected", "runs hot", "above expectations",
    "beats expectations", "beat estimates", "higher than forecast",
    "higher than expected", "stronger than expected",
    "accelerates more than expected", "rate hike", "hikes rates",
    "hike rates", "hawkish",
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
    on, macro data surprises -- CPI/PPI/jobs/Fed prints beating or missing
    expectations) caps out at "moderate". Callers are expected to auto-
    CLOSE an adverse position on any hit, but only consider FLIPPING it on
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

        whale_names_hit = [a for a in WHALE_ACTORS if _has(a, low)]
        actor_ticker_match = any(ticker in WHALE_ACTORS[a] for a in whale_names_hit)
        ticker_relevant = ticker in tickers or actor_ticker_match
        is_risk_off = any(_has(kw, low) for kw in GEOPOLITICAL_RISK_OFF_KEYWORDS)
        is_risk_on = any(_has(kw, low) for kw in GEOPOLITICAL_RISK_ON_KEYWORDS)
        has_macro_context = any(_has(kw, low) for kw in MACRO_DATA_CONTEXT_KEYWORDS)
        is_macro_bullish = has_macro_context and any(_has(kw, low) for kw in MACRO_BULLISH_SURPRISE_KEYWORDS)
        is_macro_bearish = has_macro_context and any(_has(kw, low) for kw in MACRO_BEARISH_SURPRISE_KEYWORDS)

        if not ticker_relevant and not (is_risk_off or is_risk_on or is_macro_bullish or is_macro_bearish):
            continue   # not about this ticker, and not a market-wide shock/macro surprise either

        whale_hit = bool(whale_names_hit) and ticker_relevant
        has_buy = any(_has(v, low) for v in BUY_VERBS)
        has_sell = any(_has(v, low) for v in SELL_VERBS)

        direction = None
        if whale_hit and has_buy and not has_sell:
            direction = "bullish"
        elif whale_hit and has_sell and not has_buy:
            direction = "bearish"
        elif is_risk_off and not is_risk_on:
            direction = "bearish"
        elif is_risk_on:
            direction = "bullish"
        elif is_macro_bearish and not is_macro_bullish:
            direction = "bearish"
        elif is_macro_bullish:
            direction = "bullish"
        elif ticker_relevant and any(_has(kw, low) for kw in IMPACT_BEARISH_KEYWORDS):
            direction = "bearish"
        elif ticker_relevant and any(_has(kw, low) for kw in IMPACT_BULLISH_KEYWORDS):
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


def scan_headline_entry_candidates(exclude_tickers=None) -> list:
    """
    Universe-wide scan for BRAND-NEW entry candidates from breaking
    whale-actor headlines -- the offensive counterpart to
    get_position_news_signal() above, which only ever acts on a position
    ALREADY open. Built 2026-09-11 in response to a real gap: this file
    had rich headline classification (whale actors, buy/sell verbs,
    severity tiers) but nothing ever used it to INITIATE a trade, only to
    defend one already on.

    Deliberately narrow, on purpose:
      - Reaches only the SAME "extreme" bar get_position_news_signal()
        already requires before considering a direction FLIP on an
        existing position (2026-09-10 decision) -- a brand-new entry
        risking fresh capital on a name with no other confirmation at
        all is at least as consequential as a flip, so it gets no lower
        a bar. In practice that means ONLY a named WHALE_ACTORS hit
        combined with an unambiguous buy/sell verb qualifies here.
      - Deliberately does NOT also fire on moderate-severity signals
        (macro-surprise keywords, geopolitical risk-on/off, generic
        IMPACT_BEARISH/BULLISH_KEYWORDS) -- those are already applied as
        a DAMPENER on the systematic strategies' own conviction
        (macro_events.py / this file's get_live_event_risk(), merged
        into 17_trade_planner.py's and 30_live_executor.py's momentum
        signal generation). Using them a second time here as a
        standalone entry trigger would double-count the same
        information as two independent opinions instead of one.
      - Deliberately duplicates (does not import/call) the whale-hit
        detection inside get_position_news_signal() above, rather than
        refactoring that function to share code with this one -- that
        function is live and actively closes real positions; this one
        is new and unvalidated. Keeping them fully separate means a bug
        or behavior change here can never touch the already-working
        defensive path. Worth consolidating later ONCE this scanner has
        its own forward-tested track record, not before.

    IMPORTANT CAVEAT (see module docstring): this can only be
    forward-tested, never backtested -- no historical headline archive
    exists anywhere in this suite, so there is no honest historical
    win-rate to check before this runs live for the first time. Treat
    any bot built on top of this the same way Scout/the scalp bot
    started -- small flat bucket cap, dry-run first, watched closely.

    Returns [{"ticker", "direction" ("bullish"/"bearish"), "whale_actor",
    "title", "pubDate"}], deduplicated to the first (most recent -- RSS
    feeds are newest-first) qualifying headline per ticker.
    """
    exclude_tickers = set(exclude_tickers or [])
    try:
        headlines = get_recent_headlines()
    except Exception:
        return []

    seen = {}
    for h in headlines:
        title = h["title"]
        low = title.lower()
        whale_names_hit = [a for a in WHALE_ACTORS if _has(a, low)]
        if not whale_names_hit:
            continue
        has_buy = any(_has(v, low) for v in BUY_VERBS)
        has_sell = any(_has(v, low) for v in SELL_VERBS)
        if has_buy == has_sell:
            continue   # neither verb, or both -- not unambiguous, skip (same rule as get_position_news_signal)
        direction = "bullish" if has_buy else "bearish"

        tickers = set(h["tickers"])
        for a in whale_names_hit:
            tickers.update(WHALE_ACTORS[a])
        for tkr in sorted(tickers):
            if tkr in exclude_tickers or tkr in seen:
                continue
            seen[tkr] = {"ticker": tkr, "direction": direction,
                         "whale_actor": whale_names_hit[0], "title": title,
                         "pubDate": h.get("pubDate")}

    return list(seen.values())


def get_soft_headline_candidates(exclude_tickers=None) -> list:
    """
    Built 2026-09-13 for news_entry_bot.py's --ai-autonomous mode ONLY --
    NOT called from the deterministic path (scan_headline_entry_candidates
    above stays exactly as strict as before for that). Deliberately much
    broader than that function: returns EVERY recent headline mentioning a
    tracked ticker at all, with no whale-actor or buy/sell-verb requirement
    -- i.e. headlines the deterministic scanner would reject outright.

    This is the raw material for a genuinely more autonomous experiment:
    instead of a keyword filter deciding whether a headline is tradeable,
    an LLM call (news_entry_bot.py's own get_llm_autonomous_headline_
    read()) reads each one and decides for itself. Returns candidates for
    the LLM to evaluate, NOT pre-approved trade signals -- no direction is
    assigned here, since that's exactly the judgment being handed to the
    LLM instead of a keyword rule.

    Returns [{"ticker", "title", "pubDate", "impact"}], deduplicated to
    the first (most recent) qualifying headline per ticker, same
    convention as scan_headline_entry_candidates().
    """
    exclude_tickers = set(exclude_tickers or [])
    try:
        headlines = get_recent_headlines()
    except Exception:
        return []

    seen = {}
    for h in headlines:
        for tkr in sorted(h.get("tickers", [])):
            if tkr in exclude_tickers or tkr in seen:
                continue
            seen[tkr] = {"ticker": tkr, "title": h["title"],
                         "pubDate": h.get("pubDate"), "impact": h.get("impact", False)}
    return list(seen.values())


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
    hits = [kw for kw in IMPACT_KEYWORDS if _has(kw, low)]
    impact = bool(hits)
    regulator_action = any(_has(kw, low) for kw in REGULATOR_ACTION_KEYWORDS)
    market_wide = any(kw not in TICKER_ONLY_IMPACT_KEYWORDS
                      and (kw not in REGULATOR_NAME_KEYWORDS or regulator_action)
                      for kw in hits)
    tickers = set()
    for word, tkr in _NAME_TO_TICKER.items():
        if re.search(r"\b" + re.escape(word) + r"\b", low):
            tickers.add(tkr)
    for sym in _SAFE_TICKER_SYMBOLS:
        if re.search(r"\b" + sym + r"\b", title):   # case-sensitive, tickers are caps
            tickers.add(sym)
    return {"impact": impact, "market_wide": market_wide, "tickers": sorted(tickers)}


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
    say "BTC"). An untagged headline counts as market-wide only if it hits
    a keyword outside TICKER_ONLY_IMPACT_KEYWORDS.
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
        market_wide = not h["tickers"] and h.get("market_wide", True)
        if ticker is None:
            if market_wide:
                hits.append(h)
        elif ticker in h["tickers"] or market_wide:
            hits.append(h)

    if not hits:
        return {"active": False, "score_bump": 0.0, "conviction_mult": 1.0, "reason": "", "headlines": []}

    titles = [h["title"] for h in hits[:3]]
    reason = (f"live news ({ticker or 'market-wide'}): " + " | ".join(titles)
              + f" -- score floor +{SCORE_BUMP:.0f}, conviction x{CONVICTION_MULT:.2f}")
    return {"active": True, "score_bump": SCORE_BUMP, "conviction_mult": CONVICTION_MULT,
            "reason": reason, "headlines": hits}
