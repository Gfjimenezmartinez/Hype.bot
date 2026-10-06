"""
Regression tests for the 2026-09-21/22 "orphaned stop order" bug.

Every "replace this resting order with a new one" call site (profit
ratchet's SL replacement, tranche-2 finalize's SL replacement, tranche-2
partial-fill's SL widen, tranche-2 stale-add cancel) used to do
`try: broker.cancel_order(...) except Exception: pass`, silently assuming
any failure meant the order had already triggered/filled/vanished.
Confirmed false live: the profit ratchet's cancel of ETH's old SL failed
and the stale, undersized stop (0.0164 of a since-grown 0.1488 position)
sat resting for ~5 hours, invisible in every log -- only found by
cross-checking Hyperliquid's own open-orders list directly.

_cancel_superseded_order() (30_live_executor.py) replaces all four call
sites: same best-effort, never-raises contract, but a FAILED cancel is
now checked against the live open-orders list before being written off.
"""
import importlib

import pytest

live_executor = importlib.import_module("30_live_executor")
cancel_superseded = live_executor._cancel_superseded_order


class FakeBroker:
    def __init__(self, cancel_raises=False, still_resting_oids=(), open_orders_raises=False):
        self.cancel_raises = cancel_raises
        self.still_resting_oids = set(still_resting_oids)
        self.open_orders_raises = open_orders_raises
        self.cancel_calls = []

    def cancel_order(self, coin, oid):
        self.cancel_calls.append((coin, oid))
        if self.cancel_raises:
            raise RuntimeError("order not found")
        return {"status": "ok"}

    def get_open_orders(self):
        if self.open_orders_raises:
            raise RuntimeError("API down")
        return [{"coin": "ETH", "oid": oid} for oid in self.still_resting_oids]


def test_successful_cancel_is_silent(capsys):
    b = FakeBroker(cancel_raises=False)
    cancel_superseded(b, "ETH", 123, "test")
    assert b.cancel_calls == [("ETH", 123)]
    assert capsys.readouterr().out == ""


def test_failed_cancel_of_an_order_that_really_is_gone_stays_silent(capsys):
    """The common, benign case: cancel fails because the order already
    triggered/filled -- it's NOT in the open-orders list any more."""
    b = FakeBroker(cancel_raises=True, still_resting_oids=set())
    cancel_superseded(b, "ETH", 123, "test")
    assert capsys.readouterr().out == ""


def test_failed_cancel_of_an_order_still_resting_is_reported(capsys):
    """The actual bug: cancel fails AND the order is still live -- this
    must now be visible, not silently swallowed."""
    b = FakeBroker(cancel_raises=True, still_resting_oids={123})
    cancel_superseded(b, "ETH", 123, "profit ratchet, SL moved")
    out = capsys.readouterr().out
    assert "123" in out
    assert "STILL" in out.upper()
    assert "profit ratchet, SL moved" in out


def test_unverifiable_failure_stays_silent_same_as_old_behavior(capsys):
    """If we can't even check (open_orders itself fails), fall back to the
    old lenient behavior rather than crying wolf on every transient blip."""
    b = FakeBroker(cancel_raises=True, open_orders_raises=True)
    cancel_superseded(b, "ETH", 123, "test")
    assert capsys.readouterr().out == ""


def test_never_raises_even_on_repeated_failure():
    b = FakeBroker(cancel_raises=True, still_resting_oids={123})
    cancel_superseded(b, "ETH", 123, "test")   # must not raise
    cancel_superseded(b, "ETH", 123, "test")


@pytest.mark.parametrize("oid", [None, float("nan")])
def test_missing_oid_is_a_silent_noop(oid):
    b = FakeBroker()
    cancel_superseded(b, "ETH", oid, "test")
    assert b.cancel_calls == []


def test_oid_given_as_float_is_cancelled_as_int():
    """Log-file oids round-trip through pandas as floats (552401660074.0)
    -- must still match an int oid in the open-orders list."""
    b = FakeBroker(cancel_raises=True, still_resting_oids={123})
    cancel_superseded(b, "ETH", 123.0, "test")
    assert b.cancel_calls == [("ETH", 123)]
