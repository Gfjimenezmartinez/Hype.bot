"""
Unit tests for whale_wallets.py -- previously untested despite feeding
directly into news_feed.get_position_news_signal() (severity="extreme",
the tier that can trigger an automatic position close/flip on real
money). All tests monkeypatch _get_cached_transfers() and
ETHERSCAN_API_KEY directly -- no live network, no Etherscan API key
needed to run these.
"""
from datetime import datetime, timezone, timedelta

import pytest

import whale_wallets as ww


WALLET = "0x6cd66DbdFe289ab83d7311B668ADA83A12447e21"


def _tx(ticker="ETH", hours_ago=1.0, is_receive=True, amount_raw="1000000000000000000",
       decimals="18", wallet_tickers=None, wallet_address=WALLET, wallet_label="Arthur Hayes / Maelstrom"):
    ts = datetime.now(timezone.utc) - timedelta(hours=hours_ago)
    return {
        "timeStamp": str(int(ts.timestamp())),
        "tokenSymbol": ticker,
        "tokenDecimal": decimals,
        "value": amount_raw,
        "to": wallet_address if is_receive else "0xSomeoneElseReceiving",
        "from": "0xSomeoneElseSending" if is_receive else wallet_address,
        "_wallet_address": wallet_address,
        "_wallet_label": wallet_label,
        "_wallet_tickers": wallet_tickers,
    }


@pytest.fixture(autouse=True)
def _api_key(monkeypatch):
    monkeypatch.setattr(ww, "ETHERSCAN_API_KEY", "fake-key-for-tests")


def test_no_api_key_returns_inactive_noop(monkeypatch):
    monkeypatch.setattr(ww, "ETHERSCAN_API_KEY", "")
    result = ww.get_whale_wallet_signal("ETH", "LONG")
    assert result["severity"] is None
    assert result["adverse"] is False and result["favorable"] is False
    assert result["reason"] == ""


def test_cache_fetch_exception_fails_open(monkeypatch):
    def _raise():
        raise RuntimeError("etherscan down")
    monkeypatch.setattr(ww, "_get_cached_transfers", _raise)
    result = ww.get_whale_wallet_signal("ETH", "LONG")
    assert result["severity"] is None
    assert "whale-wallet check failed" in result["reason"]


def test_no_transfers_at_all_returns_noop(monkeypatch):
    monkeypatch.setattr(ww, "_get_cached_transfers", lambda: [])
    result = ww.get_whale_wallet_signal("ETH", "LONG")
    assert result["severity"] is None
    assert result["whale"] is False


def test_wallet_receiving_tokens_is_bullish_extreme(monkeypatch):
    monkeypatch.setattr(ww, "_get_cached_transfers", lambda: [_tx(ticker="ETH", is_receive=True)])
    result = ww.get_whale_wallet_signal("ETH", "LONG")
    assert result["direction"] == "bullish"
    assert result["severity"] == "extreme"
    assert result["whale"] is True
    assert "bought" in result["reason"]


def test_wallet_sending_tokens_is_bearish(monkeypatch):
    monkeypatch.setattr(ww, "_get_cached_transfers", lambda: [_tx(ticker="ETH", is_receive=False)])
    result = ww.get_whale_wallet_signal("ETH", "LONG")
    assert result["direction"] == "bearish"
    assert "sold" in result["reason"]


@pytest.mark.parametrize("position_direction,whale_direction,expected_adverse", [
    ("SHORT", "bullish", True),   # whale buying while we're short -- adverse
    ("LONG", "bearish", True),    # whale selling while we're long -- adverse
    ("LONG", "bullish", False),   # whale buying while we're long -- favorable
    ("SHORT", "bearish", False),  # whale selling while we're short -- favorable
])
def test_adverse_favorable_logic(monkeypatch, position_direction, whale_direction, expected_adverse):
    is_receive = whale_direction == "bullish"
    monkeypatch.setattr(ww, "_get_cached_transfers", lambda: [_tx(ticker="ETH", is_receive=is_receive)])
    result = ww.get_whale_wallet_signal("ETH", position_direction)
    assert result["adverse"] is expected_adverse
    assert result["favorable"] is (not expected_adverse)


def test_transfer_outside_max_age_window_is_ignored(monkeypatch):
    old_tx = _tx(ticker="ETH", hours_ago=ww.HEADLINE_MAX_AGE_HOURS + 1.0)
    monkeypatch.setattr(ww, "_get_cached_transfers", lambda: [old_tx])
    result = ww.get_whale_wallet_signal("ETH", "LONG")
    assert result["severity"] is None


def test_transfer_for_a_different_ticker_is_ignored(monkeypatch):
    monkeypatch.setattr(ww, "_get_cached_transfers", lambda: [_tx(ticker="SOL")])
    result = ww.get_whale_wallet_signal("ETH", "LONG")
    assert result["severity"] is None


def test_wallet_restricted_to_specific_tickers_excludes_others(monkeypatch):
    # _wallet_tickers not None -- only fires for tickers in that set.
    tx = _tx(ticker="ETH", wallet_tickers=["BTC"])
    monkeypatch.setattr(ww, "_get_cached_transfers", lambda: [tx])
    result = ww.get_whale_wallet_signal("ETH", "LONG")
    assert result["severity"] is None


def test_wallet_restricted_to_specific_tickers_includes_match(monkeypatch):
    tx = _tx(ticker="ETH", wallet_tickers=["ETH", "BTC"])
    monkeypatch.setattr(ww, "_get_cached_transfers", lambda: [tx])
    result = ww.get_whale_wallet_signal("ETH", "LONG")
    assert result["severity"] == "extreme"


def test_most_recent_qualifying_transfer_wins(monkeypatch):
    older = _tx(ticker="ETH", hours_ago=4.0, is_receive=True)   # bullish
    newer = _tx(ticker="ETH", hours_ago=0.5, is_receive=False)  # bearish, more recent
    monkeypatch.setattr(ww, "_get_cached_transfers", lambda: [older, newer])
    result = ww.get_whale_wallet_signal("ETH", "LONG")
    assert result["direction"] == "bearish"   # the newer one, not the older bullish one


def test_malformed_timestamp_skipped_not_raised(monkeypatch):
    bad = _tx(ticker="ETH")
    bad["timeStamp"] = "not-a-number"
    good = _tx(ticker="ETH", is_receive=True)
    monkeypatch.setattr(ww, "_get_cached_transfers", lambda: [bad, good])
    result = ww.get_whale_wallet_signal("ETH", "LONG")
    assert result["severity"] == "extreme"   # bad row skipped, good row still processed


def test_malformed_value_or_decimals_skipped_not_raised(monkeypatch):
    bad = _tx(ticker="ETH", amount_raw="not-a-number")
    good = _tx(ticker="ETH", is_receive=True)
    monkeypatch.setattr(ww, "_get_cached_transfers", lambda: [bad, good])
    result = ww.get_whale_wallet_signal("ETH", "LONG")
    assert result["severity"] == "extreme"


def test_amount_and_decimals_scale_correctly_in_reason_text(monkeypatch):
    # 1000 tokens * 10^18 raw units, 18 decimals -- should read back as ~1000.
    tx = _tx(ticker="ETH", is_receive=True, amount_raw=str(1000 * 10**18), decimals="18")
    monkeypatch.setattr(ww, "_get_cached_transfers", lambda: [tx])
    result = ww.get_whale_wallet_signal("ETH", "LONG")
    assert "1,000" in result["reason"]


def test_case_insensitive_address_match_for_receive_direction(monkeypatch):
    # tx["to"] and _wallet_address compared case-insensitively.
    tx = _tx(ticker="ETH", is_receive=True)
    tx["to"] = WALLET.upper()
    monkeypatch.setattr(ww, "_get_cached_transfers", lambda: [tx])
    result = ww.get_whale_wallet_signal("ETH", "LONG")
    assert result["direction"] == "bullish"
