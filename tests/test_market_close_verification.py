"""
HyperliquidBroker.market_close must RAISE when the close didn't actually
happen (2026-10-05, live GRASS short). Every force-close in
30_live_executor.py cancels the coin's SL/TP right after market_close()
returns, relying on an exception to mean "still open, keep the stop" --
the SDK's own market_close fails silently (returns None / an 'ok'
envelope carrying a per-order error), which left GRASS naked for ~14.5h.
Never touches the network: broker built via __new__ with stubs.
"""
import importlib

import pytest

hyperliquid_broker = importlib.import_module("hyperliquid_broker")
HyperliquidBroker = hyperliquid_broker.HyperliquidBroker


class _StubInfo:
    coin_to_asset = {"GRASS": 0, "kBONK": 1}
    asset_to_sz_decimals = {0: 1, 1: 0}


class _StubExchange:
    def __init__(self, resp):
        self.resp = resp
        self.calls = []

    def market_close(self, coin, sz=None):
        self.calls.append((coin, sz))
        return self.resp


def _broker(resp, positions=None):
    b = HyperliquidBroker.__new__(HyperliquidBroker)
    b.info = _StubInfo()
    b._exchange_stub = _StubExchange(resp)
    positions = {"GRASS": {"szi": -44.9}} if positions is None else positions
    b.get_open_positions = lambda: positions
    return b


@pytest.fixture(autouse=True)
def _patch_exchange_property(monkeypatch):
    monkeypatch.setattr(HyperliquidBroker, "exchange",
                        property(lambda self: self._exchange_stub), raising=False)


def _ok(*statuses):
    return {"status": "ok", "response": {"type": "order", "data": {"statuses": list(statuses)}}}


def test_full_fill_returns_response():
    resp = _ok({"filled": {"totalSz": "44.9", "avgPx": "0.7", "oid": 1}})
    b = _broker(resp)
    assert b.market_close("GRASS") is resp
    assert b._exchange_stub.calls == [("GRASS", 44.9)]


def test_no_position_raises():
    b = _broker(None, positions={})
    with pytest.raises(RuntimeError, match="no open position"):
        b.market_close("GRASS")


def test_sdk_returning_none_raises():
    b = _broker(None)
    with pytest.raises(RuntimeError, match="no open position"):
        b.market_close("GRASS", sz=10.0)


def test_per_order_error_inside_ok_envelope_raises():
    b = _broker(_ok({"error": "Order could not immediately match against any resting orders."}))
    with pytest.raises(RuntimeError, match="could not immediately match"):
        b.market_close("GRASS")


def test_top_level_err_raises():
    b = _broker({"status": "err", "response": "User or API Wallet does not exist"})
    with pytest.raises(RuntimeError, match="rejected"):
        b.market_close("GRASS")


def test_partial_ioc_fill_raises():
    b = _broker(_ok({"filled": {"totalSz": "20.0", "avgPx": "0.7", "oid": 1}}))
    with pytest.raises(RuntimeError, match="partially filled"):
        b.market_close("GRASS")


def test_explicit_partial_size_fully_filled_ok():
    b = _broker(_ok({"filled": {"totalSz": "22.4", "avgPx": "0.7", "oid": 1}}))
    b.market_close("GRASS", sz=22.4)


def test_ccxt_uppercase_coin_resolved_to_native():
    b = _broker(_ok({"filled": {"totalSz": "100", "avgPx": "0.004", "oid": 1}}),
                positions={"kBONK": {"szi": 100.0}})
    b.market_close("KBONK")
    assert b._exchange_stub.calls == [("kBONK", 100.0)]
