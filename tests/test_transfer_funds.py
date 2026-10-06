"""
Unit tests for transfer_funds.py -- previously untested despite moving
real USDC between Spot and Perps (--confirm). get_spot_balance() is the
only pure, extractable function (ccxt is monkeypatched, no live
network); the rest of the real logic (confirm-gating, direction pick,
permission-error messaging) lives inside main(), which this suite
doesn't unit-test directly elsewhere either (same convention as other
one-off scripts this session) -- covered here via get_spot_balance's
own parsing logic instead, the part most likely to silently break if
Hyperliquid ever changes its balance response shape.
"""
import importlib

tf = importlib.import_module("transfer_funds")


class _FakeDex:
    def __init__(self, balances):
        self._balances = balances

    def fetch_balance(self):
        return {"info": {"balances": self._balances}}


def test_get_spot_balance_finds_usdc(monkeypatch):
    monkeypatch.setattr(tf.ccxt, "hyperliquid",
                        lambda opts: _FakeDex([{"coin": "USDC", "total": "123.45"}, {"coin": "ETH", "total": "1.0"}]))
    assert tf.get_spot_balance("0xabc") == 123.45


def test_get_spot_balance_no_usdc_entry_returns_zero(monkeypatch):
    monkeypatch.setattr(tf.ccxt, "hyperliquid", lambda opts: _FakeDex([{"coin": "ETH", "total": "1.0"}]))
    assert tf.get_spot_balance("0xabc") == 0.0


def test_get_spot_balance_empty_balances_returns_zero(monkeypatch):
    monkeypatch.setattr(tf.ccxt, "hyperliquid", lambda opts: _FakeDex([]))
    assert tf.get_spot_balance("0xabc") == 0.0


def test_get_spot_balance_missing_total_field_defaults_zero(monkeypatch):
    monkeypatch.setattr(tf.ccxt, "hyperliquid", lambda opts: _FakeDex([{"coin": "USDC"}]))
    assert tf.get_spot_balance("0xabc") == 0.0
