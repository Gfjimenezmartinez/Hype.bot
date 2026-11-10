"""
Tests for momentum's tranche-averaging (2026-09-14, explicit user request
after manually DCA-ing into an ETH short themselves mid-session to adjust
its entry level following what turned out to be a bull trap -- "use a
mathematical formula to do that automatically instead"). Momentum never
had this before; it was meanrevert-only. This wires momentum into the
SAME formula/constant (TRANCHE_ADD_FRACTION) and the SAME downstream
reconciliation machinery (reconcile_pending_entries/reconcile_tranches,
both already strategy-agnostic) meanrevert already uses, bridging one
real structural gap: momentum's plan only ever has ONE take-profit level
(tp2 is None), while reconcile_tranches()'s finalize math expects a
two-leg tp1/tp2 shape -- bridged by setting tp2 = tp1 on a tranche row.

No live network/broker -- everything is a fake stub. news_feed/whale
signal checks are mocked directly (not just via a blank API key) since
they'd otherwise hit real RSS feeds over the network.
"""
import importlib
from types import SimpleNamespace

import pytest

live_executor = importlib.import_module("30_live_executor")


class _FakeBroker:
    def __init__(self, bracket_fails=False, limit_fails=False):
        self.bracket_fails = bracket_fails
        self.limit_fails = limit_fails
        self.bracket_calls = []
        self.limit_calls = []
        self.leverage_calls = []
        self._next_oid = 100

    def _oid(self):
        self._next_oid += 1
        return self._next_oid

    def resolve_native_coin(self, ticker):
        return ticker

    def nudge_stop_away_from_round_number(self, coin, sl1, is_long):
        return sl1

    def round_size(self, coin, qty):
        return round(qty, 6)

    def get_best_bid_ask(self, coin):
        return 99.9, 100.1   # 0.2% spread, under MAX_SPREAD_PCT's 0.5% cap

    def get_book_pressure(self, coin):
        # 2026-09-29: _process_momentum_ticker now calls this instead of
        # get_best_bid_ask directly -- same bid/ask, balanced size (bid_sz
        # == ask_sz) so micro_price == mid, i.e. no new behavior this
        # test's own assertions weren't already written against.
        bid, ask = 99.9, 100.1
        return {"best_bid": bid, "best_ask": ask, "bid_sz": 1.0, "ask_sz": 1.0,
                "mid": (bid + ask) / 2, "micro_price": (bid + ask) / 2,
                "spread_pct": (ask - bid) / bid}

    def set_leverage(self, coin, leverage):
        self.leverage_calls.append((coin, leverage))

    def bracket_entry(self, coin, is_buy, sz, entry_px, sl_px):
        self.bracket_calls.append((coin, is_buy, sz, entry_px, sl_px))
        if self.bracket_fails:
            return {"status": "err", "response": "simulated rejection"}
        entry_oid = self._oid()
        return {"response": {"data": {"statuses": [{"resting": {"oid": entry_oid}}]}}}

    def get_open_orders(self):
        # The SL leg's oid is recovered by diffing against entry_oid -- one
        # resting order for the coin, distinct from whatever entry_oid the
        # caller already has, is enough to exercise that recovery path.
        return [{"coin": "BTC", "oid": self._next_oid + 1000}]

    def limit_entry(self, coin, is_buy, sz, px):
        self.limit_calls.append((coin, is_buy, sz, px))
        if self.limit_fails:
            return {"status": "err", "response": "simulated tranche-2 rejection"}
        return {"response": {"data": {"statuses": [{"resting": {"oid": self._oid()}}]}}}


@pytest.fixture(autouse=True)
def _isolate(tmp_path, monkeypatch):
    monkeypatch.setattr(live_executor, "LOG_PATH", str(tmp_path / "orders_log.csv"))
    monkeypatch.setattr(live_executor, "BOOK_PRESSURE_LOG_PATH", str(tmp_path / "book_pressure_log.csv"))
    monkeypatch.setattr(live_executor, "ORDERBOOK_IMBALANCE_LOG_PATH", str(tmp_path / "ob_log.csv"))
    monkeypatch.setattr(live_executor, "ORDERBOOK_IMBALANCE_WEIGHTED_LOG_PATH", str(tmp_path / "ob_weighted_log.csv"))
    # Real network otherwise -- both strategy-agnostic signal checks
    # _process_momentum_ticker always calls regardless of --enable-news.
    monkeypatch.setattr(live_executor.news_feed, "get_position_news_signal",
                        lambda ticker, direction: {"adverse": False, "favorable": False,
                                                   "severity": None, "reason": ""})
    # Default stub for the (now live, 2026-09-14) quantile tranche-2
    # pricing -- matches the OLD fixed-fraction formula so every test in
    # this file that doesn't care about the exact trigger price keeps
    # working unchanged. Without this, _quantile_tranche2_target's own
    # real implementation would hit the real network (data_loader.
    # fetch_ohlcv) on every single test here. The two tests that DO care
    # about the trigger price override this locally with their own
    # monkeypatch.setattr, which takes precedence (set in the test body,
    # after this fixture already ran). The formula's own correctness has
    # its own dedicated tests in test_quantile_tranche_live.py.
    monkeypatch.setattr(live_executor, "_quantile_tranche2_target",
                        lambda ticker, direction, entry, sl1: entry + live_executor.TRANCHE_ADD_FRACTION * (sl1 - entry))


def _plan(direction="SHORT", entry=100.0, sl1=105.0, tp1=90.0, shares=10.0, leverage=3.0):
    return {"ticker": "BTC", "direction": direction, "entry": entry, "sl1": sl1, "tp1": tp1,
            "conviction": 0.6, "swing_score": 60.0, "day_score": 60.0,
            "shares": shares, "leverage": leverage}


def _args(profile="main", live=True):
    return SimpleNamespace(live=live, profile=profile)


# ============================================================
# Tranche math correctness
# ============================================================

def test_tranche2_trigger_price_comes_from_quantile_target_short(monkeypatch):
    # 2026-09-14: tranche-2 pricing is now _quantile_tranche2_target()
    # (live-wired after the 20-asset backtest), not the old fixed-fraction
    # formula -- that formula's own correctness has its own dedicated
    # tests (test_quantile_tranche_live.py). This confirms the ENTRY
    # PATH actually calls it with the right args and uses its return
    # value verbatim, decoupled from the formula's own internals.
    # sl1=102.0 (2% stop), not the old 105.0 (5%) -- 2026-10-02's post-nudge
    # strategy-cap clamp (see _clamp_nudged_stop_to_strategy_cap()) now runs
    # unconditionally right after the nudge call this function makes, so a
    # stop wider than MOMENTUM_MAX_STOP_PCT (3%, added this session, after
    # this test's original 5% fixture was written) would get pulled back to
    # the cap before reaching _quantile_tranche2_target -- unrelated to
    # what THIS test actually checks (that the trigger price call forwards
    # correctly), so the fixture is kept within the cap instead.
    calls = []
    monkeypatch.setattr(live_executor, "_quantile_tranche2_target",
                        lambda ticker, direction, entry, sl1: calls.append(
                            (ticker, direction, entry, sl1)) or 102.5)
    broker = _FakeBroker()
    plan = _plan(direction="SHORT", entry=100.0, sl1=102.0)
    live_executor._process_momentum_ticker(plan, broker, "LIVE", _args(),
                                           open_positions={}, resting_coins=set())
    assert len(broker.limit_calls) == 1
    _, _, _, trigger_px = broker.limit_calls[0]
    assert trigger_px == pytest.approx(102.5)
    assert calls == [("BTC", "SHORT", 100.0, 102.0)]


def test_tranche2_trigger_price_comes_from_quantile_target_long(monkeypatch):
    monkeypatch.setattr(live_executor, "_quantile_tranche2_target",
                        lambda ticker, direction, entry, sl1: 99.0)
    broker = _FakeBroker()
    # sl1=98.0 (2%), kept inside the 3% momentum cap -- see the SHORT twin above.
    plan = _plan(direction="LONG", entry=100.0, sl1=98.0, tp1=110.0)
    live_executor._process_momentum_ticker(plan, broker, "LIVE", _args(),
                                           open_positions={}, resting_coins=set())
    _, _, _, trigger_px = broker.limit_calls[0]
    assert trigger_px == pytest.approx(99.0)


def test_tranche2_add_sitting_on_the_stop_is_skipped(monkeypatch):
    # GRAM 2026-11-05: an add clamped onto sl1 only ever fills on the way to a
    # stop-out. No add order, tranche 1 stays half size.
    monkeypatch.setattr(live_executor, "_quantile_tranche2_target",
                        lambda ticker, direction, entry, sl1: sl1 + 0.02)
    broker = _FakeBroker()
    plan = _plan(direction="LONG", entry=100.0, sl1=98.0, tp1=110.0, shares=10.0)
    row = live_executor._process_momentum_ticker(plan, broker, "LIVE", _args(),
                                                 open_positions={}, resting_coins=set())
    assert broker.limit_calls == []
    assert broker.bracket_calls[0][2] == pytest.approx(5.0)
    assert row["size"] == pytest.approx(5.0)   # logs what was placed, not the full 10


def test_skipped_add_on_a_plan_without_screener_scores_still_enters(monkeypatch):
    # ETH cascade short 2026-11-08: majors_breakout plans carry swing/day_score
    # None; the skip path's single-entry print formatted them with :.0f and
    # crashed every cycle, so the entry was never placed.
    monkeypatch.setattr(live_executor, "_quantile_tranche2_target",
                        lambda ticker, direction, entry, sl1: sl1 + 0.02)
    broker = _FakeBroker()
    plan = _plan(direction="LONG", entry=100.0, sl1=98.0, tp1=110.0, shares=10.0)
    plan["swing_score"], plan["day_score"] = None, None
    row = live_executor._process_momentum_ticker(plan, broker, "LIVE", _args(),
                                                 open_positions={}, resting_coins=set())
    assert row["status"] != "ERROR"
    assert broker.bracket_calls[0][2] == pytest.approx(5.0)


def test_tranche1_size_is_half_of_full_size_rounded():
    broker = _FakeBroker()
    plan = _plan(shares=10.0)
    live_executor._process_momentum_ticker(plan, broker, "LIVE", _args(),
                                           open_positions={}, resting_coins=set())
    assert broker.bracket_calls[0][2] == pytest.approx(5.0)   # tranche 1 size
    assert broker.limit_calls[0][2] == pytest.approx(5.0)     # tranche 2 size, same


# ============================================================
# Row shape -- tp2 bridging, tp1_sz/tp2_sz, tranche2 fields
# ============================================================

def test_tranche_row_carries_two_leg_quantile_ladder(monkeypatch):
    # 2026-10-06: momentum now exits in two halves (MOMENTUM_TP_QUANTILES) --
    # tp2 is a real second target, no longer a copy of tp1.
    monkeypatch.setattr(live_executor, "_momentum_quantile_tp_ladder", lambda c, d, e, s: (90.0, 85.0))
    broker = _FakeBroker()
    plan = _plan(tp1=88.5)
    row = live_executor._process_momentum_ticker(plan, broker, "LIVE", _args(),
                                                  open_positions={}, resting_coins=set())
    assert row["tp1"] == pytest.approx(90.0)
    assert row["tp2"] == pytest.approx(85.0)


def test_cascade_continuation_keeps_single_target(monkeypatch):
    # cascade_continuation has its own 1h time-stop exit design -- untouched.
    monkeypatch.setattr(live_executor, "_momentum_quantile_tp_ladder",
                        lambda *a: pytest.fail("ladder must not be used for cascade_continuation"))
    broker = _FakeBroker()
    plan = _plan(tp1=88.5)
    plan["signal_type"] = "cascade_continuation"
    row = live_executor._process_momentum_ticker(plan, broker, "LIVE", _args(),
                                                  open_positions={}, resting_coins=set())
    assert row["tp1"] == pytest.approx(88.5) and row["tp2"] == pytest.approx(88.5)


def test_tranche_row_has_tp1_sz_and_tp2_sz_summing_to_tranche_size():
    broker = _FakeBroker()
    plan = _plan(shares=10.0)
    row = live_executor._process_momentum_ticker(plan, broker, "LIVE", _args(),
                                                  open_positions={}, resting_coins=set())
    assert row["tp1_sz"] + row["tp2_sz"] == pytest.approx(row["size"])
    assert row["size"] == pytest.approx(5.0)


def test_tranche_row_records_tranche2_oid_and_resting_status():
    broker = _FakeBroker()
    plan = _plan()
    row = live_executor._process_momentum_ticker(plan, broker, "LIVE", _args(),
                                                  open_positions={}, resting_coins=set())
    assert row["tranche2_status"] == "RESTING"
    assert row["tranche2_oid"] is not None
    assert row["tranche2_trigger_px"] is not None
    assert row["status"] == "PENDING"


# ============================================================
# Failure handling -- tranche 1 protected regardless of tranche 2's fate
# ============================================================

def test_tranche2_failure_does_not_fail_tranche1():
    broker = _FakeBroker(limit_fails=True)
    plan = _plan()
    row = live_executor._process_momentum_ticker(plan, broker, "LIVE", _args(),
                                                  open_positions={}, resting_coins=set())
    assert row["status"] == "PENDING"   # tranche 1 still fine
    assert row["tranche2_status"] == "FAILED"
    assert row["sl_oid"] is not None    # tranche 1's SL still recovered


def test_tranche1_failure_never_attempts_tranche2():
    broker = _FakeBroker(bracket_fails=True)
    plan = _plan()
    row = live_executor._process_momentum_ticker(plan, broker, "LIVE", _args(),
                                                  open_positions={}, resting_coins=set())
    assert row["status"] == "ERROR"
    assert broker.limit_calls == []   # never even attempted


# ============================================================
# Fallback behavior -- disabled profile, dry-run, rounds-to-zero
# ============================================================

def test_conservative_profile_disables_tranches():
    broker = _FakeBroker()
    plan = _plan(shares=10.0)
    row = live_executor._process_momentum_ticker(plan, broker, "LIVE", _args(profile="conservative"),
                                                  open_positions={}, resting_coins=set())
    assert broker.limit_calls == []
    assert row["size"] == pytest.approx(10.0)   # full size, not halved
    assert "tranche2_status" not in row


def test_dry_run_places_no_orders_at_all():
    broker = _FakeBroker()
    plan = _plan()
    row = live_executor._process_momentum_ticker(plan, broker, "LIVE", _args(live=False),
                                                  open_positions={}, resting_coins=set())
    assert broker.bracket_calls == []
    assert broker.limit_calls == []
    assert row["status"] == "DRY_RUN"


def test_tiny_size_rounding_to_zero_falls_back_to_single_tranche(monkeypatch):
    # round_size(coin, sz/2) rounding to exactly 0 must fall back to a
    # normal single-tranche entry, same fallback shape as meanrevert's own.
    # Threshold set so the FULL size (2.0) survives round_size unchanged
    # (and clears MIN_TRADE_NOTIONAL_FLOOR/MIN_TRADE_MARGIN_FLOOR at
    # entry=100/leverage=3) but HALF of it (1.0) rounds down to 0.
    broker = _FakeBroker()
    monkeypatch.setattr(broker, "round_size", lambda coin, qty: 0.0 if qty < 1.5 else round(qty, 6))
    plan = _plan(shares=2.0)
    row = live_executor._process_momentum_ticker(plan, broker, "LIVE", _args(),
                                                  open_positions={}, resting_coins=set())
    assert broker.limit_calls == []            # no tranche 2 attempted
    assert broker.bracket_calls[0][2] == 2.0   # full size used for tranche 1
    assert "tranche2_status" not in row
