"""
Regression tests for the 2026-08-02 cross-process entry lock.

Real bug, confirmed on live fill history: main and aggressive share ONE
real Hyperliquid account (separate OS processes, no shared memory) but
had zero coordination on placing a NEW entry -- the existing
resting_coins Python set only prevents a double-entry race between
meanrevert and momentum WITHIN one process. ADA's short position grew to
31,826 units ($5,893 notional) via dozens of independent "Open Short"
fills as both processes' cycles repeatedly saw "no position yet" in their
own stale per-cycle snapshot and both committed an entry -- one such
accumulation had already been closed for a confirmed -$203.32 loss.

Fix: _acquire_entry_lock()/_release_entry_lock() (atomic exclusive file
creation, works across processes) wraps the moment of committing to a
brand-new entry in both _process_ticker() and _process_momentum_ticker(),
with a fresh broker re-check after acquiring the lock to close the race
window a stale per-cycle snapshot would otherwise leave open.
"""
import importlib
import os
import time
from types import SimpleNamespace

import pytest

live_executor = importlib.import_module("30_live_executor")


# ============================================================
# _acquire_entry_lock / _release_entry_lock mechanics
# ============================================================
@pytest.fixture
def redirected_lock_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(live_executor, "ENTRY_LOCK_DIR", str(tmp_path / ".entry_locks"))
    # 2026-09-29: _process_ticker/_process_momentum_ticker now also log book
    # pressure every call -- redirect it so this test never writes into the
    # real project's book_pressure_log.csv.
    monkeypatch.setattr(live_executor, "BOOK_PRESSURE_LOG_PATH", str(tmp_path / "book_pressure_log.csv"))
    monkeypatch.setattr(live_executor, "ORDERBOOK_IMBALANCE_LOG_PATH", str(tmp_path / "ob_log.csv"))
    monkeypatch.setattr(live_executor, "ORDERBOOK_IMBALANCE_WEIGHTED_LOG_PATH", str(tmp_path / "ob_weighted_log.csv"))
    return tmp_path


def test_acquire_entry_lock_succeeds_when_free(redirected_lock_dir):
    assert live_executor._acquire_entry_lock("BTC") is True


def test_acquire_entry_lock_fails_when_already_held(redirected_lock_dir):
    assert live_executor._acquire_entry_lock("BTC") is True
    assert live_executor._acquire_entry_lock("BTC") is False   # second "process" can't also acquire it


def test_release_entry_lock_lets_it_be_reacquired(redirected_lock_dir):
    live_executor._acquire_entry_lock("BTC")
    live_executor._release_entry_lock("BTC")
    assert live_executor._acquire_entry_lock("BTC") is True


def test_stale_lock_is_stolen_not_blocked_forever(redirected_lock_dir, monkeypatch):
    monkeypatch.setattr(live_executor, "ENTRY_LOCK_STALE_AFTER_S", 0.05)
    assert live_executor._acquire_entry_lock("BTC") is True
    time.sleep(0.1)
    assert live_executor._acquire_entry_lock("BTC") is True   # old lock is stale -- steal it, don't deadlock


def test_locks_for_different_coins_are_independent(redirected_lock_dir):
    assert live_executor._acquire_entry_lock("BTC") is True
    assert live_executor._acquire_entry_lock("ETH") is True   # unrelated coin, must not be blocked


# ============================================================
# End-to-end: _process_ticker() / _process_momentum_ticker() respect the lock
# ============================================================
class RaceBroker:
    """Configurable fake broker: get_open_positions()/get_open_orders()
    return whatever `positions`/`orders` currently hold -- a test can
    mutate these between the caller's own open_positions snapshot and the
    function's internal fresh re-check to simulate "another process just
    filled an entry for this coin." bracket_entry raises if called, so
    any test asserting the race must be caught can prove it never fires."""

    def __init__(self, positions=None, orders=None, equity=500.0):
        self.positions = positions if positions is not None else {}
        self.orders = orders if orders is not None else []
        self.bracket_entry_calls = 0
        self.equity = equity

    def get_open_positions(self):
        return self.positions

    def get_open_orders(self):
        return self.orders

    def get_best_bid_ask(self, coin):
        return None, None

    def get_book_pressure(self, coin):
        return None   # 2026-09-29: _process_ticker/_process_momentum_ticker now call this
                        # instead of get_best_bid_ask directly -- same "book fetch failed" fail-open

    def round_size(self, coin, shares):
        return round(shares, 4)

    def resolve_native_coin(self, ticker):
        return ticker

    def set_leverage(self, coin, leverage):
        pass

    def bracket_entry(self, *a, **kw):
        self.bracket_entry_calls += 1
        raise AssertionError("bracket_entry must never be called once the race/lock check should have skipped")

    def get_equity(self):
        return self.equity


class FakeSymbols(dict):
    pass


def _make_fake_dl():
    fake_symbols = FakeSymbols()
    fake_symbols["FAKE"] = "FAKE/USDC:USDC"
    return SimpleNamespace(SYMBOLS=fake_symbols, COMMON_SYMBOLS=FakeSymbols())


def _meanrevert_plan():
    return {"ticker": "FAKE", "direction": "SHORT", "entry": 1.0, "sl1": 1.05,
            "tp1": 0.85, "tp2": 0.80, "leverage": 2.0, "shares": 100.0,
            "conviction": 0.7, "regime": "test", "fc_source": "test", "fc_total": 0.0,
            "quantile_signal": False}


def _momentum_plan():
    return {"ticker": "FAKE", "direction": "SHORT", "entry": 1.0, "sl1": 1.05,
            "tp1": 0.85, "leverage": 2.0, "shares": 100.0, "conviction": 0.7,
            "swing_score": 70.0, "day_score": 65.0}


@pytest.fixture
def live_args():
    return SimpleNamespace(live=True, profile="aggressive")


def test_process_ticker_skips_when_lock_already_held(redirected_lock_dir, live_args):
    live_executor._acquire_entry_lock("FAKE")   # simulate the OTHER process currently entering
    broker = RaceBroker()
    dl = _make_fake_dl()
    result = live_executor._process_ticker(_meanrevert_plan(), broker, dl, "LIVE", live_args,
                                            open_positions={}, resting_coins=set())
    assert result["status"] == "SKIPPED"
    assert "lock" in result["detail"]
    assert broker.bracket_entry_calls == 0


def test_process_ticker_catches_the_race_via_fresh_recheck(redirected_lock_dir, live_args):
    # Cycle's own snapshot (open_positions={}) says "clear to enter" -- but
    # the broker's CURRENT real state (fetched fresh after acquiring the
    # lock) already shows a position, simulating the other process having
    # just filled one in the gap between this cycle's snapshot and now.
    broker = RaceBroker(positions={"FAKE": {"szi": -100.0}})
    dl = _make_fake_dl()
    result = live_executor._process_ticker(_meanrevert_plan(), broker, dl, "LIVE", live_args,
                                            open_positions={}, resting_coins=set())
    assert result["status"] == "SKIPPED"
    assert "race" in result["detail"]
    assert broker.bracket_entry_calls == 0
    # Lock must be released even on this early-exit path, not left stuck.
    assert live_executor._acquire_entry_lock("FAKE") is True


def test_process_momentum_ticker_skips_when_lock_already_held(redirected_lock_dir, live_args):
    live_executor._acquire_entry_lock("FAKE")
    broker = RaceBroker()
    result = live_executor._process_momentum_ticker(_momentum_plan(), broker, "LIVE", live_args,
                                                      open_positions={}, resting_coins=set())
    assert result["status"] == "SKIPPED"
    assert "lock" in result["detail"]
    assert broker.bracket_entry_calls == 0


def test_process_momentum_ticker_catches_the_race_via_fresh_recheck(redirected_lock_dir, live_args):
    broker = RaceBroker(positions={"FAKE": {"szi": -100.0}})
    result = live_executor._process_momentum_ticker(_momentum_plan(), broker, "LIVE", live_args,
                                                      open_positions={}, resting_coins=set())
    assert result["status"] == "SKIPPED"
    assert "race" in result["detail"]
    assert broker.bracket_entry_calls == 0
    assert live_executor._acquire_entry_lock("FAKE") is True


def test_process_ticker_releases_lock_after_a_normal_dry_run(redirected_lock_dir):
    # live=False never touches the lock at all -- confirms the lock is
    # scoped to real order placement, not every cycle.
    args = SimpleNamespace(live=False, profile="aggressive")
    broker = RaceBroker()
    dl = _make_fake_dl()
    live_executor._process_ticker(_meanrevert_plan(), broker, dl, "DRY_RUN", args,
                                   open_positions={}, resting_coins=set())
    assert live_executor._acquire_entry_lock("FAKE") is True   # never locked -- still free


# ============================================================
# _check_coin_concentration_cap() -- the 2026-08-02 hard backstop, added
# after confirming a single coin's REAL exposure hit $5,893 notional on a
# ~$700-equity account. Independent of the lock/race-check above -- this
# queries real broker state directly rather than trusting bookkeeping, so
# it catches ANY future bug that tries to over-concentrate a coin, not
# just the specific cross-process race already fixed.
# ============================================================
def test_concentration_cap_allows_a_trade_well_within_the_cap():
    # aggressive's max_position_pct is 65% -- $50 notional on $1000 equity is 5%.
    reason = live_executor._check_coin_concentration_cap(
        "FAKE", notional=50.0, fresh_positions={}, real_equity=1000.0, profile="aggressive")
    assert reason is None


def test_concentration_cap_blocks_a_new_order_alone_over_the_cap():
    reason = live_executor._check_coin_concentration_cap(
        "FAKE", notional=800.0, fresh_positions={}, real_equity=1000.0, profile="aggressive")
    assert reason is not None
    assert "FAKE" in reason


def test_concentration_cap_counts_existing_real_exposure_too():
    # 500 existing + 500 new = 1000, over 65% of 1000 equity (650 cap) --
    # neither alone would trip it, but together they must.
    reason = live_executor._check_coin_concentration_cap(
        "FAKE", notional=500.0, fresh_positions={"FAKE": {"position_value": 500.0}},
        real_equity=1000.0, profile="aggressive")
    assert reason is not None
    assert "existing $500.00" in reason


def test_concentration_cap_uses_trade_planner_default_when_profile_has_none():
    # main/testnet have max_position_pct=None in RISK_PROFILES -- must fall
    # back to 17_trade_planner.py's own MAX_POSITION_PCT (100.0), not crash
    # or silently allow anything through.
    reason = live_executor._check_coin_concentration_cap(
        "FAKE", notional=1_100.0, fresh_positions={}, real_equity=1000.0, profile="main")
    assert reason is not None   # 1100 > 100% of 1000 = 1000


def test_concentration_cap_does_not_block_when_equity_fetch_failed():
    reason = live_executor._check_coin_concentration_cap(
        "FAKE", notional=1_000_000.0, fresh_positions={}, real_equity=None, profile="aggressive")
    assert reason is None   # can't evaluate -- must not block a trade over an equity-fetch failure


def test_process_ticker_blocked_by_concentration_cap(redirected_lock_dir, live_args):
    # entry_sz=100 @ ~$1 notional ~$98.5 -- way over 65% of a $100 equity account.
    broker = RaceBroker(equity=100.0)
    dl = _make_fake_dl()
    result = live_executor._process_ticker(_meanrevert_plan(), broker, dl, "LIVE", live_args,
                                            open_positions={}, resting_coins=set())
    assert result["status"] == "SKIPPED"
    assert "cap" in result["detail"]
    assert broker.bracket_entry_calls == 0
    assert live_executor._acquire_entry_lock("FAKE") is True   # lock released even on this exit path


def test_process_ticker_not_blocked_when_within_the_cap(redirected_lock_dir, live_args):
    # Plenty of equity -- must pass the cap check and actually reach
    # order placement (RaceBroker.bracket_entry always raises, retried by
    # _retry(), so a status of ERROR here -- not SKIPPED -- proves it got
    # past the cap and genuinely attempted placement).
    broker = RaceBroker(equity=1_000_000.0)
    dl = _make_fake_dl()
    result = live_executor._process_ticker(_meanrevert_plan(), broker, dl, "LIVE", live_args,
                                            open_positions={}, resting_coins=set())
    assert result["status"] == "ERROR"
    assert broker.bracket_entry_calls >= 1


def test_process_momentum_ticker_blocked_by_concentration_cap(redirected_lock_dir, live_args):
    broker = RaceBroker(equity=100.0)
    result = live_executor._process_momentum_ticker(_momentum_plan(), broker, "LIVE", live_args,
                                                      open_positions={}, resting_coins=set())
    assert result["status"] == "SKIPPED"
    assert "cap" in result["detail"]
    assert broker.bracket_entry_calls == 0
