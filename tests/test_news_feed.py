"""
Unit tests for news_feed.py -- previously untested despite being the
single largest real-money-adjacent gap in the suite (555 lines, zero
tests): it drives BOTH the extreme-severity auto-close/flip decision on
open positions (get_position_news_signal, merged into 30_live_executor.py's
manage_open_positions()) AND new news-strategy entries
(scan_headline_entry_candidates / get_soft_headline_candidates, merged
2026-09-14). No live network anywhere -- get_recent_headlines() and its
lower-level fetch helpers are monkeypatched throughout.
"""
import importlib
from datetime import datetime, timedelta, timezone

import pytest

nf = importlib.import_module("news_feed")


def _headline(title, tickers=None, impact=False, pub_date=None):
    return {"source": "Test", "title": title, "pubDate": pub_date,
            "impact": impact, "tickers": tickers or []}


# ============================================================
# _tag_headline
# ============================================================

def test_tag_headline_matches_impact_keyword():
    assert nf._tag_headline("SEC sues major exchange")["impact"] is True


def test_tag_headline_no_impact_keyword():
    assert nf._tag_headline("BTC trades sideways in quiet session")["impact"] is False


def test_tag_headline_matches_ticker_by_name_word_boundary():
    tags = nf._tag_headline("Bitcoin rallies on ETF inflows")
    assert "BTC" in tags["tickers"]


def test_tag_headline_name_match_requires_word_boundary_not_substring():
    # "eth" inside "method" must NOT match ETH's name mapping.
    tags = nf._tag_headline("New trading method announced by exchange")
    assert "ETH" not in tags["tickers"]


def test_tag_headline_matches_safe_ticker_symbol_uppercase_only():
    tags = nf._tag_headline("BTC breaks $70k resistance")
    assert "BTC" in tags["tickers"]


def test_tag_headline_lowercase_ticker_symbol_does_not_match():
    # _SAFE_TICKER_SYMBOLS match is deliberately case-sensitive (caps
    # only) -- "sol" the common word shouldn't tag SOL the ticker.
    tags = nf._tag_headline("we need a sol ution to this problem")
    assert "SOL" not in tags["tickers"]


def test_tag_headline_multiple_tickers():
    tags = nf._tag_headline("BTC and ETH both rally on Fed news")
    assert {"BTC", "ETH"}.issubset(set(tags["tickers"]))


# ============================================================
# _is_recent
# ============================================================

def test_is_recent_missing_timestamp_defaults_true():
    assert nf._is_recent(None, 6.0) is True


def test_is_recent_malformed_timestamp_defaults_true():
    assert nf._is_recent("not-a-date", 6.0) is True


def test_is_recent_within_window_is_true():
    ts = (datetime.now(timezone.utc) - timedelta(hours=1)).strftime("%a, %d %b %Y %H:%M:%S %z")
    assert nf._is_recent(ts, 6.0) is True


def test_is_recent_outside_window_is_false():
    ts = (datetime.now(timezone.utc) - timedelta(hours=10)).strftime("%a, %d %b %Y %H:%M:%S %z")
    assert nf._is_recent(ts, 6.0) is False


# ============================================================
# _fetch_source / _fetch_all_headlines -- one dead feed never takes
# down the whole check
# ============================================================

class _FakeHTTPResponse:
    def __init__(self, content=b"", status=200):
        self.content = content
        self._status = status

    def raise_for_status(self):
        if self._status >= 400:
            raise RuntimeError(f"HTTP {self._status}")


_VALID_RSS = b"""<?xml version="1.0"?>
<rss><channel>
<item><title>Bitcoin rallies as ETF inflows surge</title><pubDate>Mon, 14 Sep 2026 12:00:00 +0000</pubDate></item>
<item><title>  </title><pubDate>Mon, 14 Sep 2026 12:05:00 +0000</pubDate></item>
</channel></rss>"""


def test_fetch_source_parses_valid_rss_and_skips_blank_titles(monkeypatch):
    monkeypatch.setattr(nf.requests, "get", lambda url, timeout=10, headers=None: _FakeHTTPResponse(_VALID_RSS))
    items = nf._fetch_source("Test", "http://example.com/rss")
    assert len(items) == 1
    assert items[0]["title"] == "Bitcoin rallies as ETF inflows surge"


def test_fetch_source_http_error_returns_empty_not_raises(monkeypatch):
    monkeypatch.setattr(nf.requests, "get", lambda url, timeout=10, headers=None: _FakeHTTPResponse(status=500))
    assert nf._fetch_source("Test", "http://example.com/rss") == []


def test_fetch_source_malformed_xml_returns_empty_not_raises(monkeypatch):
    monkeypatch.setattr(nf.requests, "get", lambda url, timeout=10, headers=None: _FakeHTTPResponse(b"not xml"))
    assert nf._fetch_source("Test", "http://example.com/rss") == []


def test_fetch_all_headlines_one_dead_source_does_not_block_the_other(monkeypatch):
    def _fake_get(url, timeout=10, headers=None):
        if "dead" in url:
            return _FakeHTTPResponse(status=500)
        return _FakeHTTPResponse(_VALID_RSS)
    monkeypatch.setattr(nf, "RSS_SOURCES", {"Dead": "http://dead.example.com", "Alive": "http://alive.example.com"})
    monkeypatch.setattr(nf.requests, "get", _fake_get)
    items = nf._fetch_all_headlines()
    assert len(items) == 1


# ============================================================
# get_recent_headlines -- age filter + tagging, via mocked cache layer
# ============================================================

def test_get_recent_headlines_filters_by_age_and_tags(monkeypatch):
    recent = {"source": "T", "title": "SEC sues major exchange",
              "pubDate": (datetime.now(timezone.utc) - timedelta(hours=1)).strftime("%a, %d %b %Y %H:%M:%S %z")}
    old = {"source": "T", "title": "BTC did something a week ago",
           "pubDate": (datetime.now(timezone.utc) - timedelta(hours=200)).strftime("%a, %d %b %Y %H:%M:%S %z")}
    monkeypatch.setattr(nf, "_get_cached_headlines", lambda: [recent, old])
    out = nf.get_recent_headlines()
    assert len(out) == 1
    assert out[0]["title"] == "SEC sues major exchange"
    assert out[0]["impact"] is True


# ============================================================
# get_live_event_risk
# ============================================================

def test_live_event_risk_no_hits_is_inactive(monkeypatch):
    monkeypatch.setattr(nf, "get_recent_headlines", lambda: [_headline("quiet day", impact=False)])
    result = nf.get_live_event_risk("BTC")
    assert result["active"] is False
    assert result["conviction_mult"] == 1.0


def test_live_event_risk_ticker_specific_hit(monkeypatch):
    monkeypatch.setattr(nf, "get_recent_headlines",
                        lambda: [_headline("SEC sues Coinbase over BTC listing", tickers=["BTC"], impact=True)])
    result = nf.get_live_event_risk("BTC")
    assert result["active"] is True
    assert result["score_bump"] == nf.SCORE_BUMP
    assert result["conviction_mult"] == nf.CONVICTION_MULT


def test_live_event_risk_market_wide_headline_affects_any_ticker(monkeypatch):
    monkeypatch.setattr(nf, "get_recent_headlines",
                        lambda: [_headline("White House announces new crypto rules", tickers=[], impact=True)])
    result = nf.get_live_event_risk("SOL")
    assert result["active"] is True   # no specific tickers -- market-wide by default


def test_live_event_risk_ticker_specific_check_ignores_other_tickers_headline(monkeypatch):
    monkeypatch.setattr(nf, "get_recent_headlines",
                        lambda: [_headline("SEC sues Coinbase over BTC listing", tickers=["BTC"], impact=True)])
    result = nf.get_live_event_risk("SOL")
    assert result["active"] is False


def test_live_event_risk_none_ticker_only_counts_untagged_headlines(monkeypatch):
    monkeypatch.setattr(nf, "get_recent_headlines",
                        lambda: [_headline("SEC sues Coinbase over BTC listing", tickers=["BTC"], impact=True)])
    result = nf.get_live_event_risk(None)
    assert result["active"] is False   # this headline has a specific ticker -- not a market-wide hit


def test_live_event_risk_fetch_failure_fails_open(monkeypatch):
    def _raise():
        raise RuntimeError("feed down")
    monkeypatch.setattr(nf, "get_recent_headlines", _raise)
    result = nf.get_live_event_risk("BTC")
    assert result["active"] is False
    assert "news feed check failed" in result["reason"]


# ============================================================
# get_position_news_signal
# ============================================================

@pytest.fixture(autouse=True)
def _noop_whale_sources(monkeypatch):
    # Isolate get_position_news_signal's own headline logic by default --
    # the whale_wallets/whale_alert_listener merge paths get their own
    # dedicated tests further down.
    monkeypatch.setattr(nf.whale_wallets, "get_whale_wallet_signal",
                        lambda ticker, direction: {"severity": None, "reason": ""})
    monkeypatch.setattr(nf.whale_alert_listener, "get_whale_alert_signal",
                        lambda ticker, direction: {"severity": None, "reason": ""})


def test_position_signal_whale_buy_is_extreme_bullish(monkeypatch):
    monkeypatch.setattr(nf, "get_recent_headlines",
                        lambda: [_headline("Michael Saylor buys more BTC", tickers=["BTC"])])
    result = nf.get_position_news_signal("BTC", "SHORT")
    assert result["severity"] == "extreme"
    assert result["direction"] == "bullish"
    assert result["adverse"] is True   # bullish news against a SHORT


def test_position_signal_whale_sell_is_extreme_bearish(monkeypatch):
    monkeypatch.setattr(nf, "get_recent_headlines",
                        lambda: [_headline("Arthur Hayes sells his ETH stack", tickers=["ETH"])])
    result = nf.get_position_news_signal("ETH", "LONG")
    assert result["severity"] == "extreme"
    assert result["direction"] == "bearish"
    assert result["adverse"] is True


def test_position_signal_favorable_when_direction_matches_position(monkeypatch):
    monkeypatch.setattr(nf, "get_recent_headlines",
                        lambda: [_headline("Michael Saylor buys more BTC", tickers=["BTC"])])
    result = nf.get_position_news_signal("BTC", "LONG")
    assert result["adverse"] is False
    assert result["favorable"] is True


def test_position_signal_whale_ambiguous_both_verbs_is_skipped(monkeypatch):
    monkeypatch.setattr(nf, "get_recent_headlines",
                        lambda: [_headline("Saylor buys and then sells some BTC", tickers=["BTC"])])
    result = nf.get_position_news_signal("BTC", "LONG")
    assert result["severity"] is None


def test_position_signal_actor_widens_ticker_attribution(monkeypatch):
    # Headline doesn't mention "BTC" as a tagged ticker, but the actor
    # (saylor) is conventionally associated with BTC per WHALE_ACTORS.
    monkeypatch.setattr(nf, "get_recent_headlines",
                        lambda: [_headline("Saylor buys more", tickers=[])])
    result = nf.get_position_news_signal("BTC", "SHORT")
    assert result["severity"] == "extreme"


def test_position_signal_geopolitical_risk_off_is_bearish_market_wide(monkeypatch):
    monkeypatch.setattr(nf, "get_recent_headlines",
                        lambda: [_headline("Country X declares war on neighbor", tickers=[])])
    result = nf.get_position_news_signal("BTC", "LONG")
    assert result["direction"] == "bearish"
    assert result["severity"] == "moderate"
    assert result["adverse"] is True


def test_position_signal_geopolitical_ceasefire_is_bullish(monkeypatch):
    monkeypatch.setattr(nf, "get_recent_headlines",
                        lambda: [_headline("Ceasefire agreed between warring nations", tickers=[])])
    result = nf.get_position_news_signal("ETH", "LONG")
    assert result["direction"] == "bullish"


def test_position_signal_macro_bearish_surprise_requires_context_and_direction(monkeypatch):
    monkeypatch.setattr(nf, "get_recent_headlines",
                        lambda: [_headline("CPI comes in hotter than expected", tickers=[])])
    result = nf.get_position_news_signal("BTC", "LONG")
    assert result["direction"] == "bearish"


def test_position_signal_macro_bullish_surprise(monkeypatch):
    monkeypatch.setattr(nf, "get_recent_headlines",
                        lambda: [_headline("Jobs report comes in cooler than expected", tickers=[])])
    result = nf.get_position_news_signal("BTC", "SHORT")
    assert result["direction"] == "bullish"
    assert result["adverse"] is True


def test_position_signal_surprise_phrase_without_macro_context_is_ignored(monkeypatch):
    # "beats expectations" alone (e.g. a company earnings headline) must
    # NOT trigger the macro-surprise path without a CPI/jobs/Fed/rate
    # context word actually present alongside it -- has_macro_context
    # gates is_macro_bearish/is_macro_bullish, both required together.
    monkeypatch.setattr(nf, "get_recent_headlines",
                        lambda: [_headline("Some company beats expectations this quarter", tickers=[])])
    result = nf.get_position_news_signal("BTC", "LONG")
    assert result["severity"] is None


def test_position_signal_generic_impact_bearish_keyword_tied_to_ticker(monkeypatch):
    monkeypatch.setattr(nf, "get_recent_headlines",
                        lambda: [_headline("Major exchange hacked, SOL funds stolen", tickers=["SOL"])])
    result = nf.get_position_news_signal("SOL", "LONG")
    assert result["direction"] == "bearish"
    assert result["severity"] == "moderate"


def test_position_signal_generic_buy_verb_non_whale_is_moderate_not_extreme(monkeypatch):
    monkeypatch.setattr(nf, "get_recent_headlines",
                        lambda: [_headline("Retail investors buying SOL heavily", tickers=["SOL"])])
    result = nf.get_position_news_signal("SOL", "SHORT")
    assert result["severity"] == "moderate"


def test_position_signal_irrelevant_headline_is_skipped(monkeypatch):
    monkeypatch.setattr(nf, "get_recent_headlines",
                        lambda: [_headline("Local sports team wins championship", tickers=[])])
    result = nf.get_position_news_signal("BTC", "LONG")
    assert result["severity"] is None


def test_position_signal_extreme_headline_beats_moderate_headline(monkeypatch):
    monkeypatch.setattr(nf, "get_recent_headlines", lambda: [
        _headline("Country X declares war", tickers=[]),               # moderate, market-wide
        _headline("Michael Saylor buys more BTC", tickers=["BTC"]),    # extreme
    ])
    result = nf.get_position_news_signal("BTC", "SHORT")
    assert result["severity"] == "extreme"


def test_position_signal_nothing_live_returns_full_noop(monkeypatch):
    monkeypatch.setattr(nf, "get_recent_headlines", lambda: [])
    result = nf.get_position_news_signal("BTC", "LONG")
    assert result == {"adverse": False, "favorable": False, "severity": None,
                      "direction": None, "whale": False, "reason": "", "headlines": []}


def test_position_signal_headline_fetch_failure_fails_open(monkeypatch):
    def _raise():
        raise RuntimeError("rss down")
    monkeypatch.setattr(nf, "get_recent_headlines", _raise)
    result = nf.get_position_news_signal("BTC", "LONG")
    assert result["severity"] is None
    assert "news feed check failed" in result["reason"]


# ============================================================
# get_position_news_signal -- merge with whale_wallets / whale_alert_listener
# ============================================================

def test_position_signal_whale_wallet_signal_used_when_headlines_silent(monkeypatch):
    monkeypatch.setattr(nf, "get_recent_headlines", lambda: [])
    monkeypatch.setattr(nf.whale_wallets, "get_whale_wallet_signal",
                        lambda ticker, direction: {"severity": "extreme", "direction": "bearish",
                                                   "reason": "on-chain whale sold"})
    result = nf.get_position_news_signal("ETH", "LONG")
    assert result["severity"] == "extreme"
    assert result["direction"] == "bearish"
    assert result["whale"] is True


def test_position_signal_whale_wallet_exception_fails_open(monkeypatch):
    monkeypatch.setattr(nf, "get_recent_headlines", lambda: [])
    def _raise(ticker, direction):
        raise RuntimeError("etherscan down")
    monkeypatch.setattr(nf.whale_wallets, "get_whale_wallet_signal", _raise)
    result = nf.get_position_news_signal("ETH", "LONG")
    assert result["severity"] is None   # whale-wallet failure alone, no headline hit either


def test_position_signal_extreme_headline_not_overridden_by_extreme_wallet_signal(monkeypatch):
    # Tie-break: rank > best["_rank"] is strict, so an already-extreme
    # headline hit is NOT replaced by an equally-extreme wallet signal --
    # first extreme source found wins ties.
    monkeypatch.setattr(nf, "get_recent_headlines",
                        lambda: [_headline("Michael Saylor buys more BTC", tickers=["BTC"])])
    monkeypatch.setattr(nf.whale_wallets, "get_whale_wallet_signal",
                        lambda ticker, direction: {"severity": "extreme", "direction": "bearish",
                                                   "reason": "on-chain whale sold"})
    result = nf.get_position_news_signal("BTC", "SHORT")
    assert result["direction"] == "bullish"   # headline's read, not the wallet's


def test_position_signal_whale_alert_signal_used_when_others_silent(monkeypatch):
    monkeypatch.setattr(nf, "get_recent_headlines", lambda: [])
    monkeypatch.setattr(nf.whale_alert_listener, "get_whale_alert_signal",
                        lambda ticker, direction: {"severity": "extreme", "direction": "bullish",
                                                   "reason": "large inflow detected"})
    result = nf.get_position_news_signal("HYPE", "SHORT")
    assert result["severity"] == "extreme"
    assert result["direction"] == "bullish"


def test_position_signal_whale_alert_exception_fails_open(monkeypatch):
    monkeypatch.setattr(nf, "get_recent_headlines", lambda: [])
    def _raise(ticker, direction):
        raise RuntimeError("whale-alert api down")
    monkeypatch.setattr(nf.whale_alert_listener, "get_whale_alert_signal", _raise)
    result = nf.get_position_news_signal("HYPE", "LONG")
    assert result["severity"] is None


# ============================================================
# scan_headline_entry_candidates -- offensive/entry-side scan
# ============================================================

def test_scan_entry_candidates_whale_buy_qualifies(monkeypatch):
    monkeypatch.setattr(nf, "get_recent_headlines",
                        lambda: [_headline("Michael Saylor buys more BTC", tickers=["BTC"])])
    candidates = nf.scan_headline_entry_candidates()
    assert len(candidates) == 1
    assert candidates[0]["ticker"] == "BTC"
    assert candidates[0]["direction"] == "bullish"
    assert candidates[0]["whale_actor"] == "michael saylor"


def test_scan_entry_candidates_non_whale_headline_never_qualifies(monkeypatch):
    monkeypatch.setattr(nf, "get_recent_headlines",
                        lambda: [_headline("Retail investors buying SOL heavily", tickers=["SOL"])])
    assert nf.scan_headline_entry_candidates() == []


def test_scan_entry_candidates_ambiguous_verb_is_excluded(monkeypatch):
    monkeypatch.setattr(nf, "get_recent_headlines",
                        lambda: [_headline("Saylor buys and sells BTC", tickers=["BTC"])])
    assert nf.scan_headline_entry_candidates() == []


def test_scan_entry_candidates_no_verb_is_excluded(monkeypatch):
    monkeypatch.setattr(nf, "get_recent_headlines",
                        lambda: [_headline("Saylor discusses BTC on a podcast", tickers=["BTC"])])
    assert nf.scan_headline_entry_candidates() == []


def test_scan_entry_candidates_excludes_requested_tickers(monkeypatch):
    monkeypatch.setattr(nf, "get_recent_headlines",
                        lambda: [_headline("Michael Saylor buys more BTC", tickers=["BTC"])])
    assert nf.scan_headline_entry_candidates(exclude_tickers=["BTC"]) == []


def test_scan_entry_candidates_dedupes_to_first_per_ticker(monkeypatch):
    monkeypatch.setattr(nf, "get_recent_headlines", lambda: [
        _headline("Michael Saylor buys more BTC (again)", tickers=["BTC"]),
        _headline("Michael Saylor buys BTC", tickers=["BTC"]),
    ])
    candidates = nf.scan_headline_entry_candidates()
    assert len(candidates) == 1
    assert candidates[0]["title"] == "Michael Saylor buys more BTC (again)"   # first (newest) wins


def test_scan_entry_candidates_actor_widens_ticker_when_no_explicit_mention(monkeypatch):
    monkeypatch.setattr(nf, "get_recent_headlines",
                        lambda: [_headline("Saylor buys more", tickers=[])])
    candidates = nf.scan_headline_entry_candidates()
    assert any(c["ticker"] == "BTC" for c in candidates)


def test_scan_entry_candidates_fetch_failure_fails_open(monkeypatch):
    def _raise():
        raise RuntimeError("rss down")
    monkeypatch.setattr(nf, "get_recent_headlines", _raise)
    assert nf.scan_headline_entry_candidates() == []


# ============================================================
# get_soft_headline_candidates -- broad, unfiltered, for AI-autonomous mode
# ============================================================

def test_soft_candidates_returns_any_tracked_ticker_mention(monkeypatch):
    monkeypatch.setattr(nf, "get_recent_headlines",
                        lambda: [_headline("BTC just sits there quietly today", tickers=["BTC"])])
    candidates = nf.get_soft_headline_candidates()
    assert len(candidates) == 1
    assert candidates[0]["ticker"] == "BTC"


def test_soft_candidates_no_verb_or_whale_requirement(monkeypatch):
    # Deliberately broader than scan_headline_entry_candidates -- this
    # would be rejected by the deterministic scanner but IS returned here.
    monkeypatch.setattr(nf, "get_recent_headlines",
                        lambda: [_headline("Analysts discuss SOL outlook", tickers=["SOL"])])
    assert len(nf.get_soft_headline_candidates()) == 1


def test_soft_candidates_excludes_requested_tickers(monkeypatch):
    monkeypatch.setattr(nf, "get_recent_headlines",
                        lambda: [_headline("BTC news", tickers=["BTC"])])
    assert nf.get_soft_headline_candidates(exclude_tickers=["BTC"]) == []


def test_soft_candidates_dedupes_to_first_per_ticker(monkeypatch):
    monkeypatch.setattr(nf, "get_recent_headlines", lambda: [
        _headline("BTC news A", tickers=["BTC"]),
        _headline("BTC news B", tickers=["BTC"]),
    ])
    candidates = nf.get_soft_headline_candidates()
    assert len(candidates) == 1
    assert candidates[0]["title"] == "BTC news A"


def test_soft_candidates_headline_with_no_tickers_yields_nothing(monkeypatch):
    monkeypatch.setattr(nf, "get_recent_headlines",
                        lambda: [_headline("Generic market commentary", tickers=[])])
    assert nf.get_soft_headline_candidates() == []


def test_soft_candidates_fetch_failure_fails_open(monkeypatch):
    def _raise():
        raise RuntimeError("rss down")
    monkeypatch.setattr(nf, "get_recent_headlines", _raise)
    assert nf.get_soft_headline_candidates() == []


# 2026-10-22: a web-security headline ("exploit", no crypto ticker) dampened
# every coin for 6h. Incident words only count for the coin they name.
def test_ticker_only_keyword_without_ticker_is_not_market_wide(monkeypatch):
    title = "PHP flaw draws millions of exploit attempts, Cloudflare CEO warns"
    tag = nf._tag_headline(title)
    assert tag["impact"] is True and tag["market_wide"] is False and tag["tickers"] == []
    monkeypatch.setattr(nf, "get_recent_headlines", lambda: [{"title": title, **tag}])
    assert nf.get_live_event_risk("SOL")["active"] is False
    assert nf.get_live_event_risk(None)["active"] is False


def test_ticker_only_keyword_still_hits_the_named_coin(monkeypatch):
    title = "Solana DeFi protocol hacked for $40M"
    tag = nf._tag_headline(title)
    monkeypatch.setattr(nf, "get_recent_headlines", lambda: [{"title": title, **tag}])
    assert "SOL" in tag["tickers"]
    assert nf.get_live_event_risk("SOL")["active"] is True
    assert nf.get_live_event_risk("ETH")["active"] is False


@pytest.mark.parametrize("title", [
    "Trump's Democratic SEC pick suggests tokenization policy deserves full rule process",
    "Trump’s SEC nominee Johnson backs formal rulemaking for tokenized stock trading",
])
def test_routine_sec_headline_is_not_market_wide(monkeypatch, title):
    # 2026-11-19: these two dampened all 46 coins and blocked every short scoring 65-72.
    tag = nf._tag_headline(title)
    assert tag["impact"] is True and tag["market_wide"] is False
    monkeypatch.setattr(nf, "get_recent_headlines", lambda: [{"title": title, **tag}])
    assert nf.get_live_event_risk("SOL")["active"] is False
    assert nf.get_live_event_risk(None)["active"] is False


@pytest.mark.parametrize("title", [
    "SEC charges crypto exchange with fraud",
    "SEC approves spot Solana ETF",
    "CFTC bans prediction market contracts",
])
def test_sec_enforcement_or_ruling_stays_market_wide(title):
    assert nf._tag_headline(title)["market_wide"] is True


def test_sec_headline_naming_a_coin_still_hits_that_coin(monkeypatch):
    title = "SEC opens formal rulemaking on Solana staking"
    tag = nf._tag_headline(title)
    assert "SOL" in tag["tickers"] and tag["market_wide"] is False
    monkeypatch.setattr(nf, "get_recent_headlines", lambda: [{"title": title, **tag}])
    assert nf.get_live_event_risk("SOL")["active"] is True
    assert nf.get_live_event_risk("ETH")["active"] is False


@pytest.mark.parametrize("title", [
    "FOMC holds rates steady, signals patience",
    "The Fed surprises with 50bp rate cut",
    "Federal Reserve chair testifies on inflation",
])
def test_fed_headlines_are_market_wide_again(title):
    tag = nf._tag_headline(title)
    assert tag["impact"] is True and tag["market_wide"] is True


def test_market_wide_keyword_alongside_incident_word_stays_market_wide(monkeypatch):
    title = "SEC sues major exchange after exploit"
    tag = nf._tag_headline(title)
    assert tag["market_wide"] is True
    monkeypatch.setattr(nf, "get_recent_headlines", lambda: [{"title": title, **tag}])
    assert nf.get_live_event_risk("SOL")["active"] is True
