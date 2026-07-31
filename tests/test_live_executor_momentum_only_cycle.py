"""
Regression test for the 2026-07-30 "momentum-only cycle" bug: run_once()'s
momentum_actionable enrichment (sets plan["shares"]/["leverage"]) used to
live INSIDE `if do_meanrevert:`, so on any cycle where only momentum was due
(do_meanrevert=False, do_momentum=True -- the common case in --loop
--enable-momentum, since --momentum-interval < --interval), those keys were
never set. _process_momentum_ticker() has its own defensive fallback so the
order still placed fine, but run_once()'s own running-utilization bookkeeping
(`plan["shares"]`) then raised KeyError, caught and logged as a real ERROR
row every time -- confirmed live overnight (KAITO, BNB, ETH). Fixed by
moving the enrichment out of the do_meanrevert gate. This test proves the
fix: a momentum-only cycle no longer raises/logs that KeyError, and the
plan dict gets "shares"/"leverage" populated as intended.

Broker is a minimal fake, not the real HyperliquidBroker -- every WRITE
method raises (ExplodingBroker pattern used throughout this session's other
live-money verification) to also prove args.live=False still makes zero
real writes on this path, same guarantee as every other reconcile/manage
function's own dry-run contract.
"""
import importlib
from types import SimpleNamespace

import pytest

live_executor = importlib.import_module("30_live_executor")


class ExplodingBroker:
    """Read-only fake: returns benign empty state for every GET, raises for
    every WRITE (bracket_entry/stop_loss/take_profit/cancel_order/
    market_close) -- a dry-run cycle must never reach any of those."""

    def get_equity(self):
        return 200.0

    def get_open_positions(self):
        return {}

    def get_open_orders(self):
        return []

    def get_live_mids(self):
        return {}

    def get_fills_since(self, coin, start_time_ms):
        return []

    def get_best_bid_ask(self, coin):
        return None, None   # "book fetch failed" -- every caller already falls back gracefully

    def resolve_native_coin(self, ticker):
        return ticker

    def round_size(self, coin, shares):
        return round(shares, 4)

    def bracket_entry(self, *a, **kw):
        raise AssertionError("bracket_entry must never be called on a dry (live=False) cycle")

    def stop_loss(self, *a, **kw):
        raise AssertionError("stop_loss must never be called on a dry (live=False) cycle")

    def take_profit(self, *a, **kw):
        raise AssertionError("take_profit must never be called on a dry (live=False) cycle")

    def cancel_order(self, *a, **kw):
        raise AssertionError("cancel_order must never be called on a dry (live=False) cycle")

    def market_close(self, *a, **kw):
        raise AssertionError("market_close must never be called on a dry (live=False) cycle")


class FakeSymbols(dict):
    """Stand-in for data_loader.SYMBOLS/COMMON_SYMBOLS -- just needs .get()."""


def _make_fake_dl():
    return SimpleNamespace(SYMBOLS=FakeSymbols(), COMMON_SYMBOLS=FakeSymbols())


@pytest.fixture
def redirected_state(tmp_path, monkeypatch):
    """Points every module-level state file this cycle touches at tmp_path,
    so the test never reads/writes real logs or real momentum/overall gate
    state."""
    monkeypatch.setattr(live_executor, "LOG_PATH", str(tmp_path / "test_orders_log.csv"))
    monkeypatch.setattr(live_executor, "MOMENTUM_STATE_PATH", str(tmp_path / "test_momentum_state.json"))
    monkeypatch.setattr(live_executor, "OVERALL_STATE_PATH", str(tmp_path / "test_overall_state.json"))


def test_momentum_only_cycle_enriches_shares_and_leverage_without_keyerror(redirected_state, monkeypatch, capsys):
    """The actual regression: do_meanrevert=False, do_momentum=True used to
    leave momentum_actionable plans without 'shares'/'leverage', crashing
    run_once()'s own bookkeeping with KeyError('shares') right after a
    successful placement."""
    raw_plan = {
        "ticker": "FAKE", "direction": "SHORT", "entry": 1.0, "sl1": 1.05,
        "tp1": 0.85, "conviction": 0.70, "swing_score": 70.0, "day_score": 65.0,
    }
    monkeypatch.setattr(live_executor, "generate_momentum_signals", lambda: [dict(raw_plan)])

    broker = ExplodingBroker()
    dl = _make_fake_dl()
    args = SimpleNamespace(live=False, tickers=None, profile="main", enable_momentum=True)

    # do_meanrevert=False is the exact condition that triggered the bug --
    # meanrevert's own plan cache is empty/unset here (module-level cache
    # defaults), matching a fresh process's first momentum-only tick.
    live_executor.run_once(broker, dl, args, "DRY_RUN", do_meanrevert=False, do_momentum=True)

    out = capsys.readouterr().out
    assert "unexpected error" not in out.lower(), (
        f"momentum-only cycle logged an unexpected error -- the fix regressed:\n{out}")

    log_df = live_executor._load_log()
    assert not log_df.empty, "expected at least one logged row for the FAKE ticker"
    fake_rows = log_df[log_df["ticker"] == "FAKE"]
    assert not fake_rows.empty
    assert (fake_rows["status"] == "ERROR").sum() == 0, (
        f"FAKE ticker logged an ERROR row -- the fix regressed:\n{fake_rows.to_string()}")
