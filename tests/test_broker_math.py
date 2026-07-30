"""
Unit tests for hyperliquid_broker.py's pure rounding/lookup math -- the
classic source of real-money bugs (wrong tick size -> rejected or
mis-priced order). These never touch the network: HyperliquidBroker is
instantiated via __new__ (skipping __init__, which builds a live SDK
Info/Exchange connection) and given a stub `info` object exposing just the
two dicts this math actually reads.
"""
import importlib

import pytest

hyperliquid_broker = importlib.import_module("hyperliquid_broker")
HyperliquidBroker = hyperliquid_broker.HyperliquidBroker


class _StubInfo:
    def __init__(self, coin_to_asset, asset_to_sz_decimals):
        self.coin_to_asset = coin_to_asset
        self.asset_to_sz_decimals = asset_to_sz_decimals


@pytest.fixture
def broker():
    b = HyperliquidBroker.__new__(HyperliquidBroker)
    b.info = _StubInfo(
        coin_to_asset={"BTC": 0, "ETH": 1, "kPEPE": 2},
        asset_to_sz_decimals={0: 5, 1: 4, 2: 0},
    )
    return b


def test_resolve_native_coin_exact_match(broker):
    assert broker.resolve_native_coin("BTC") == "BTC"


def test_resolve_native_coin_case_insensitive_fallback(broker):
    # ccxt-derived 'KPEPE' vs Hyperliquid's native 'kPEPE'
    assert broker.resolve_native_coin("KPEPE") == "kPEPE"


def test_resolve_native_coin_unknown_raises(broker):
    with pytest.raises(KeyError):
        broker.resolve_native_coin("NOPE")


def test_round_size_floors_to_lot_size(broker):
    # BTC has 5 sz decimals -- floor, never round up past a risk budget
    assert broker.round_size("BTC", 0.123456) == 0.12345


def test_round_size_zero_decimals_floors_to_whole_unit(broker):
    assert broker.round_size("kPEPE", 1234.9) == 1234.0


def test_round_price_5sig_figs_capped_by_decimals(broker):
    # BTC: 5 sig figs of 63123.456 is already 63123 (no decimals left to round)
    assert broker.round_price("BTC", 63123.456) == 63123.0


def test_round_price_eth_more_decimals_allowed(broker):
    # ETH: 6 - 4 = 2 decimals allowed
    assert broker.round_price("ETH", 3123.456) == 3123.5


def test_trigger_limit_px_long_close_is_sell_below_trigger(broker):
    # Closing a long (sell) with a market trigger: closing_is_buy=False,
    # limit padded BELOW the trigger so an IOC sell still fills on a gap down.
    px = broker._trigger_limit_px("BTC", closing_is_buy=False, trigger_px=60000.0)
    assert px < 60000.0
    assert px == pytest.approx(60000.0 * (1 - 0.05), rel=1e-6)


def test_trigger_limit_px_short_close_is_buy_above_trigger(broker):
    # Closing a short (buy) with a market trigger: padded ABOVE the trigger.
    px = broker._trigger_limit_px("BTC", closing_is_buy=True, trigger_px=60000.0)
    assert px > 60000.0
    assert px == pytest.approx(60000.0 * (1 + 0.05), rel=1e-6)


class _StubInfoLive(_StubInfo):
    """Adds the live-price endpoints on top of the asset-map dicts every
    other test in this file already stubs."""
    def __init__(self, coin_to_asset, asset_to_sz_decimals, mids=None, l2_books=None):
        super().__init__(coin_to_asset, asset_to_sz_decimals)
        self._mids = mids or {}
        self._l2_books = l2_books or {}

    def all_mids(self):
        return self._mids

    def l2_snapshot(self, name):
        return self._l2_books[name]


def test_get_live_mids_parses_all_mids_response(broker):
    # Shape confirmed against the live Hyperliquid /info allMids endpoint.
    broker.info = _StubInfoLive(broker.info.coin_to_asset, broker.info.asset_to_sz_decimals,
                                 mids={"BTC": "63332.5", "ETH": "3123.4"})
    mids = broker.get_live_mids()
    assert mids == {"BTC": 63332.5, "ETH": 3123.4}


def test_get_best_bid_ask_parses_l2_snapshot_bids_desc_asks_asc(broker):
    # Shape confirmed live against https://api.hyperliquid.xyz/info (l2Book,
    # coin BTC) this session: levels[0] = bids (best first, descending),
    # levels[1] = asks (best first, ascending).
    book = {
        "coin": "BTC",
        "levels": [
            [{"px": "63332.0", "sz": "6.82024", "n": 19}, {"px": "63331.0", "sz": "0.00526", "n": 2}],
            [{"px": "63333.0", "sz": "2.24784", "n": 21}, {"px": "63334.0", "sz": "0.99085", "n": 17}],
        ],
        "time": 1234567890,
    }
    broker.info = _StubInfoLive(broker.info.coin_to_asset, broker.info.asset_to_sz_decimals,
                                 l2_books={"BTC": book})
    best_bid, best_ask = broker.get_best_bid_ask("BTC")
    assert best_bid == 63332.0
    assert best_ask == 63333.0


def test_get_best_bid_ask_empty_book_returns_none_none(broker):
    empty_book = {"coin": "BTC", "levels": [[], []], "time": 0}
    broker.info = _StubInfoLive(broker.info.coin_to_asset, broker.info.asset_to_sz_decimals,
                                 l2_books={"BTC": empty_book})
    assert broker.get_best_bid_ask("BTC") == (None, None)


def test_get_best_bid_ask_unknown_coin_returns_none_none_not_raises(broker):
    broker.info = _StubInfoLive(broker.info.coin_to_asset, broker.info.asset_to_sz_decimals, l2_books={})
    assert broker.get_best_bid_ask("NOPE") == (None, None)
