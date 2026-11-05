"""
Tests for the order-book-imbalance size scaler (2026-09-14, explicit user
request: "if we see a big sell in our order book, more sellers than
buyers, it's obvious we'll see a major downfall, and vice versa... we
should know that at that moment it is not a good time to enter" --
followed by "build the order book part and live wire it after a dry test
run"). REDESIGNED 2026-09-15 (explicit user request, "make our gates less
strict... whichever one is mathematically sound") from a hard veto (block
entirely past ORDERBOOK_IMBALANCE_VETO_THRESHOLD -- a single discontinuous
cliff, treating a book at 0.36 the same as one at 0.99) into a continuous
size multiplier: below the threshold, no penalty; at/above it, size tapers
LINEARLY from 1.0 down to ORDERBOOK_IMBALANCE_MIN_MULT as |imbalance| runs
from the threshold to its theoretical max of 1.0. Never flips a signal's
direction or sizes a trade up, and never reaches exactly 0 on its own --
only ever shrinks a trade the rest of the pipeline already decided to
take, same fail-open contract as every other confirmation layer in this
file.

No live network anywhere -- broker.get_order_book_imbalance is
mocked/stubbed throughout; the entry-path integration tests below
monkeypatch live_executor._orderbook_imbalance_size_multiplier directly
(its own correctness has its own dedicated unit tests in the first
section). get_order_book_imbalance()'s own math has its own dedicated
tests in tests/test_broker_math.py.
"""
import importlib
from types import SimpleNamespace

import clock

import numpy as np
import pandas as pd
import pytest

live_executor = importlib.import_module("30_live_executor")


@pytest.fixture(autouse=True)
def _isolate(tmp_path, monkeypatch):
    monkeypatch.setattr(live_executor, "ORDERBOOK_IMBALANCE_LOG_PATH", str(tmp_path / "ob_log.csv"))
    monkeypatch.setattr(live_executor, "ORDERBOOK_IMBALANCE_WEIGHTED_LOG_PATH", str(tmp_path / "ob_weighted_log.csv"))
    monkeypatch.setattr(live_executor, "BOOK_PRESSURE_LOG_PATH", str(tmp_path / "book_pressure_log.csv"))
    monkeypatch.setattr(live_executor, "LOG_PATH", str(tmp_path / "orders_log.csv"))
    monkeypatch.setattr(live_executor, "ENTRY_LOCK_DIR", str(tmp_path / ".entry_locks"))
    monkeypatch.setattr(live_executor, "PENDING_NEWS_FLIP_STATE_PATH", str(tmp_path / "pending_flips.json"))
    monkeypatch.setattr(live_executor.news_feed, "get_position_news_signal",
                        lambda ticker, direction: {"adverse": False, "favorable": False,
                                                   "severity": None, "reason": ""})


# ============================================================
# _orderbook_imbalance_size_multiplier -- pure continuous-taper logic
# ============================================================

class _StubBroker:
    def __init__(self, ob=None, raises=False):
        self._ob = ob
        self._raises = raises

    def get_order_book_imbalance(self, coin, depth_levels=10):
        if self._raises:
            raise RuntimeError("network down")
        return self._ob


def _ob(imbalance):
    return {"imbalance": imbalance, "bid_volume": 1, "ask_volume": 1, "levels_used": 10}


def test_multiplier_is_one_when_book_data_missing():
    assert live_executor._orderbook_imbalance_size_multiplier("BTC", "BTC", "LONG", _StubBroker(ob=None)) == 1.0


def test_multiplier_is_one_on_broker_exception():
    assert live_executor._orderbook_imbalance_size_multiplier("BTC", "BTC", "LONG", _StubBroker(raises=True)) == 1.0


def test_multiplier_is_one_below_the_threshold():
    threshold = live_executor.ORDERBOOK_IMBALANCE_VETO_THRESHOLD
    broker = _StubBroker(ob=_ob(-(threshold - 0.05)))   # sell-heavy but under the threshold, LONG
    assert live_executor._orderbook_imbalance_size_multiplier("BTC", "BTC", "LONG", broker) == 1.0


def test_multiplier_is_one_at_the_threshold_boundary():
    threshold = live_executor.ORDERBOOK_IMBALANCE_VETO_THRESHOLD
    broker = _StubBroker(ob=_ob(-threshold))
    # AT the threshold (not past it) -- taper hasn't started yet.
    assert live_executor._orderbook_imbalance_size_multiplier("BTC", "BTC", "LONG", broker) == 1.0


def test_multiplier_tapers_below_one_just_past_the_threshold():
    threshold = live_executor.ORDERBOOK_IMBALANCE_VETO_THRESHOLD
    broker = _StubBroker(ob=_ob(-(threshold + 0.01)))
    mult = live_executor._orderbook_imbalance_size_multiplier("BTC", "BTC", "LONG", broker)
    assert mult < 1.0
    assert mult > live_executor.ORDERBOOK_IMBALANCE_MIN_MULT   # a mild breach, not near the floor yet


def test_multiplier_reaches_the_floor_at_max_possible_imbalance():
    broker = _StubBroker(ob=_ob(-1.0))   # fully one-sided sell book, LONG
    mult = live_executor._orderbook_imbalance_size_multiplier("BTC", "BTC", "LONG", broker)
    assert mult == pytest.approx(live_executor.ORDERBOOK_IMBALANCE_MIN_MULT)


def test_multiplier_never_goes_below_the_floor_even_past_theoretical_max():
    # imbalance can't really exceed +-1.0, but the clip must hold regardless.
    broker = _StubBroker(ob=_ob(-5.0))
    mult = live_executor._orderbook_imbalance_size_multiplier("BTC", "BTC", "LONG", broker)
    assert mult == pytest.approx(live_executor.ORDERBOOK_IMBALANCE_MIN_MULT)


def test_multiplier_is_monotonic_in_the_adverse_direction():
    mild = live_executor._orderbook_imbalance_size_multiplier(
        "BTC", "BTC", "LONG", _StubBroker(ob=_ob(-0.5)))
    severe = live_executor._orderbook_imbalance_size_multiplier(
        "BTC", "BTC", "LONG", _StubBroker(ob=_ob(-0.9)))
    assert mild > severe   # more adverse imbalance -> smaller multiplier, monotonically


def test_favorable_imbalance_never_scales_size_up():
    broker = _StubBroker(ob=_ob(0.9))   # heavily buy-side, favorable for a LONG
    assert live_executor._orderbook_imbalance_size_multiplier("BTC", "BTC", "LONG", broker) == 1.0


def test_short_direction_mirrors_long():
    threshold = live_executor.ORDERBOOK_IMBALANCE_VETO_THRESHOLD
    broker = _StubBroker(ob=_ob(1.0))   # max buy-side imbalance, adverse for a SHORT
    mult = live_executor._orderbook_imbalance_size_multiplier("BTC", "BTC", "SHORT", broker)
    assert mult == pytest.approx(live_executor.ORDERBOOK_IMBALANCE_MIN_MULT)
    broker_favorable = _StubBroker(ob=_ob(-1.0))   # max sell-side, favorable for a SHORT
    assert live_executor._orderbook_imbalance_size_multiplier("BTC", "BTC", "SHORT", broker_favorable) == 1.0


def test_multiplier_never_raises_on_malformed_ob_dict():
    class _BadBroker:
        def get_order_book_imbalance(self, coin, depth_levels=10):
            return {"unexpected": "shape"}   # missing "imbalance" key
    assert live_executor._orderbook_imbalance_size_multiplier("BTC", "BTC", "LONG", _BadBroker()) == 1.0


def test_multiplier_feeds_the_monitoring_log_as_scaled(monkeypatch):
    calls = []
    monkeypatch.setattr(live_executor, "_log_orderbook_imbalance",
                        lambda ticker, coin, direction, ob, vetoed: calls.append(
                            (ticker, coin, direction, vetoed)))
    broker = _StubBroker(ob=_ob(-1.0))
    live_executor._orderbook_imbalance_size_multiplier("BTC", "BTC", "LONG", broker)
    assert calls == [("BTC", "BTC", "LONG", True)]   # vetoed=True now means "was scaled down"


def test_multiplier_logs_not_scaled_when_below_threshold(monkeypatch):
    calls = []
    monkeypatch.setattr(live_executor, "_log_orderbook_imbalance",
                        lambda ticker, coin, direction, ob, vetoed: calls.append(vetoed))
    broker = _StubBroker(ob=_ob(0.9))
    live_executor._orderbook_imbalance_size_multiplier("BTC", "BTC", "LONG", broker)
    assert calls == [False]


# ============================================================
# _orderbook_imbalance_size_multiplier -- LIVE 2026-09-30: acts on
# imbalance_weighted (order-count-aware), not raw imbalance, when a
# broker provides it. Real HyperliquidBroker.get_order_book_imbalance()
# always includes both fields now -- these tests confirm the SIZING
# DECISION actually follows the weighted one, and that a broker/fake
# without it (the pre-existing _ob() helper above, and any older test
# double) still works exactly as before via the raw fallback.
# ============================================================

def _ob_both(imbalance, imbalance_weighted):
    return {"imbalance": imbalance, "imbalance_weighted": imbalance_weighted,
            "bid_volume": 1, "ask_volume": 1, "bid_volume_weighted": 1, "ask_volume_weighted": 1,
            "levels_used": 10}


def test_multiplier_uses_weighted_imbalance_when_present_not_raw():
    threshold = live_executor.ORDERBOOK_IMBALANCE_VETO_THRESHOLD
    # Raw says balanced (no veto); weighted says heavily against a LONG.
    # If the multiplier is still reading raw, this returns 1.0 (wrong);
    # reading weighted, it should taper below 1.0.
    broker = _StubBroker(ob=_ob_both(imbalance=0.0, imbalance_weighted=-(threshold + 0.3)))
    mult = live_executor._orderbook_imbalance_size_multiplier("BTC", "BTC", "LONG", broker)
    assert mult < 1.0


def test_multiplier_ignores_raw_imbalance_when_weighted_says_favorable():
    threshold = live_executor.ORDERBOOK_IMBALANCE_VETO_THRESHOLD
    # Mirror case: raw says heavily against a LONG (would taper if used);
    # weighted says favorable/neutral. Correct behavior (reading weighted)
    # is full size, no penalty.
    broker = _StubBroker(ob=_ob_both(imbalance=-(threshold + 0.3), imbalance_weighted=0.0))
    mult = live_executor._orderbook_imbalance_size_multiplier("BTC", "BTC", "LONG", broker)
    assert mult == 1.0


def test_multiplier_falls_back_to_raw_imbalance_when_weighted_field_absent():
    # The pre-existing _ob() helper (used throughout this file's earlier
    # tests) never sets imbalance_weighted -- must still work exactly as
    # it always did, not silently no-op via a KeyError swallowed by the
    # fail-open try/except.
    threshold = live_executor.ORDERBOOK_IMBALANCE_VETO_THRESHOLD
    broker = _StubBroker(ob=_ob(-(threshold + 0.3)))   # only "imbalance", no weighted key
    mult = live_executor._orderbook_imbalance_size_multiplier("BTC", "BTC", "LONG", broker)
    assert mult < 1.0


# ============================================================
# _log_orderbook_imbalance -- logging only, never blocks/raises
# ============================================================

def test_log_orderbook_imbalance_writes_a_row(tmp_path, monkeypatch):
    log_path = str(tmp_path / "ob_log2.csv")
    monkeypatch.setattr(live_executor, "ORDERBOOK_IMBALANCE_LOG_PATH", log_path)
    live_executor._log_orderbook_imbalance(
        "BTC", "BTC", "LONG",
        {"imbalance": 0.2, "bid_volume": 6, "ask_volume": 4, "levels_used": 10}, vetoed=False)
    df = pd.read_csv(log_path)
    assert len(df) == 1
    assert df.iloc[0]["ticker"] == "BTC"
    assert df.iloc[0]["imbalance"] == pytest.approx(0.2)
    assert bool(df.iloc[0]["vetoed"]) is False


def test_log_orderbook_imbalance_handles_none_ob(tmp_path, monkeypatch):
    log_path = str(tmp_path / "ob_log3.csv")
    monkeypatch.setattr(live_executor, "ORDERBOOK_IMBALANCE_LOG_PATH", log_path)
    live_executor._log_orderbook_imbalance("BTC", "BTC", "LONG", None, vetoed=False)
    df = pd.read_csv(log_path)
    assert len(df) == 1
    assert pd.isna(df.iloc[0]["imbalance"])


def test_log_orderbook_imbalance_never_raises_on_bad_path(monkeypatch):
    monkeypatch.setattr(live_executor, "ORDERBOOK_IMBALANCE_LOG_PATH",
                        "Z:/definitely/nonexistent/deeply/nested/path.csv")
    live_executor._log_orderbook_imbalance("BTC", "BTC", "LONG", None, vetoed=False)   # must not raise


# ============================================================
# _log_orderbook_imbalance -- order-count-weighted second write
# (2026-09-30). ORDERBOOK_IMBALANCE_WEIGHTED_LOG_PATH's own comment has
# the full reasoning: a SEPARATE file, never the original's columns,
# because that one has real production rows on disk since 2026-09-16
# with a fixed schema that appending new columns to would silently
# misalign.
# ============================================================

def _weighted_ob(imbalance=0.2, imbalance_weighted=0.1):
    return {"imbalance": imbalance, "imbalance_weighted": imbalance_weighted,
            "bid_volume": 6, "ask_volume": 4, "bid_volume_weighted": 5, "ask_volume_weighted": 4.5,
            "levels_used": 10}


def test_log_orderbook_imbalance_also_writes_the_weighted_log(tmp_path, monkeypatch):
    old_path = str(tmp_path / "ob_log.csv")
    weighted_path = str(tmp_path / "ob_weighted_log.csv")
    monkeypatch.setattr(live_executor, "ORDERBOOK_IMBALANCE_LOG_PATH", old_path)
    monkeypatch.setattr(live_executor, "ORDERBOOK_IMBALANCE_WEIGHTED_LOG_PATH", weighted_path)
    live_executor._log_orderbook_imbalance("BTC", "BTC", "LONG", _weighted_ob(), vetoed=False)
    df = pd.read_csv(weighted_path)
    assert len(df) == 1
    assert df.iloc[0]["imbalance"] == pytest.approx(0.2)
    assert df.iloc[0]["imbalance_weighted"] == pytest.approx(0.1)
    assert df.iloc[0]["bid_volume_weighted"] == pytest.approx(5)
    assert df.iloc[0]["ask_volume_weighted"] == pytest.approx(4.5)


def test_log_orderbook_imbalance_original_file_schema_is_unchanged(tmp_path, monkeypatch):
    """Regression check for the exact risk this whole two-file design
    exists to avoid: the ORIGINAL log's columns must be byte-identical to
    what they were before this feature existed, even though `ob` now
    carries extra *_weighted keys it could theoretically have picked up."""
    old_path = str(tmp_path / "ob_log.csv")
    monkeypatch.setattr(live_executor, "ORDERBOOK_IMBALANCE_LOG_PATH", old_path)
    monkeypatch.setattr(live_executor, "ORDERBOOK_IMBALANCE_WEIGHTED_LOG_PATH", str(tmp_path / "unused.csv"))
    live_executor._log_orderbook_imbalance("BTC", "BTC", "LONG", _weighted_ob(), vetoed=False)
    df = pd.read_csv(old_path)
    assert list(df.columns) == ["timestamp", "ticker", "coin", "direction",
                                 "imbalance", "bid_volume", "ask_volume", "levels_used", "vetoed"]


def test_log_orderbook_imbalance_weighted_handles_none_ob(tmp_path, monkeypatch):
    monkeypatch.setattr(live_executor, "ORDERBOOK_IMBALANCE_LOG_PATH", str(tmp_path / "ob_log.csv"))
    weighted_path = str(tmp_path / "ob_weighted_log.csv")
    monkeypatch.setattr(live_executor, "ORDERBOOK_IMBALANCE_WEIGHTED_LOG_PATH", weighted_path)
    live_executor._log_orderbook_imbalance("BTC", "BTC", "LONG", None, vetoed=False)
    df = pd.read_csv(weighted_path)
    assert len(df) == 1
    assert pd.isna(df.iloc[0]["imbalance_weighted"])


def test_log_orderbook_imbalance_weighted_write_failure_does_not_affect_the_original(tmp_path, monkeypatch):
    """The two writes have independent try/except -- a failure writing the
    NEW file must never take down the (already-succeeded) write to the
    original, already-live log."""
    old_path = str(tmp_path / "ob_log.csv")
    monkeypatch.setattr(live_executor, "ORDERBOOK_IMBALANCE_LOG_PATH", old_path)
    monkeypatch.setattr(live_executor, "ORDERBOOK_IMBALANCE_WEIGHTED_LOG_PATH",
                        "Z:/definitely/nonexistent/deeply/nested/path.csv")
    live_executor._log_orderbook_imbalance("BTC", "BTC", "LONG", _weighted_ob(), vetoed=False)   # must not raise
    df = pd.read_csv(old_path)
    assert len(df) == 1   # the original write still succeeded


# ============================================================
# Entry-path wiring -- every live entry-placing path actually applies the
# multiplier to size (the real risk here: forgetting to wire it into one
# of them, same dead-code-audit concern already caught twice elsewhere
# this session). Uses profile="conservative" (enable_tranche_averaging=
# False) so the size actually sent to bracket_entry is a direct,
# un-split reflection of the multiplier -- easy to assert on precisely.
# ============================================================

class _RecordingBroker:
    """Records bracket_entry calls instead of raising/rejecting -- lets a
    test assert on the EXACT size sent downstream, proving the multiplier
    was actually applied to it (not just that some gate fired)."""
    def __init__(self, equity=1_000_000.0):
        self.bracket_calls = []
        self.equity = equity
        self._next_oid = 100

    def get_open_positions(self):
        return {}

    def get_open_orders(self):
        return []

    def get_best_bid_ask(self, coin):
        return None, None

    def get_book_pressure(self, coin):
        return None   # 2026-09-29: same "book fetch failed" fail-open as get_best_bid_ask above

    def round_size(self, coin, shares):
        return round(shares, 4)

    def round_price(self, coin, px):
        return round(px, 4)

    def resolve_native_coin(self, ticker):
        return ticker

    def set_leverage(self, coin, leverage):
        pass

    def bracket_entry(self, coin, is_buy, sz, entry_px, sl_px):
        self.bracket_calls.append({"coin": coin, "is_buy": is_buy, "sz": sz,
                                   "entry_px": entry_px, "sl_px": sl_px})
        self._next_oid += 1
        return {"response": {"data": {"statuses": [{"resting": {"oid": self._next_oid}}]}}}

    def get_equity(self):
        return self.equity


def _make_fake_dl():
    fake_symbols = {"FAKE": "FAKE/USDC:USDC"}
    return SimpleNamespace(SYMBOLS=fake_symbols, COMMON_SYMBOLS={})


def _meanrevert_plan(shares=100.0):
    return {"ticker": "FAKE", "direction": "SHORT", "entry": 1.0, "sl1": 1.05,
            "tp1": 0.85, "tp2": 0.80, "leverage": 2.0, "shares": shares,
            "conviction": 0.7, "regime": "test", "fc_source": "test", "fc_total": 0.0,
            "quantile_signal": False}


def _momentum_plan(shares=100.0):
    return {"ticker": "FAKE", "direction": "SHORT", "entry": 1.0, "sl1": 1.05,
            "tp1": 0.85, "leverage": 2.0, "shares": shares, "conviction": 0.7,
            "swing_score": 70.0, "day_score": 65.0}


def _news_plan(shares=100.0):
    return {"ticker": "FAKE", "direction": "SHORT", "entry": 1.0, "sl1": 1.05,
            "tp1": 0.85, "leverage": 2.0, "shares": shares, "conviction": 0.7}


@pytest.fixture
def live_args():
    return SimpleNamespace(live=True, profile="conservative")


def test_process_ticker_scales_size_down_when_book_leans_against_it(live_args, monkeypatch):
    monkeypatch.setattr(live_executor, "_orderbook_imbalance_size_multiplier", lambda *a, **kw: 0.5)
    broker = _RecordingBroker()
    dl = _make_fake_dl()
    live_executor._process_ticker(_meanrevert_plan(shares=100.0), broker, dl, "LIVE", live_args,
                                  open_positions={}, resting_coins=set())
    assert len(broker.bracket_calls) == 1
    assert broker.bracket_calls[0]["sz"] == pytest.approx(50.0)


def test_process_ticker_full_size_when_book_neutral(live_args, monkeypatch):
    monkeypatch.setattr(live_executor, "_orderbook_imbalance_size_multiplier", lambda *a, **kw: 1.0)
    broker = _RecordingBroker()
    dl = _make_fake_dl()
    live_executor._process_ticker(_meanrevert_plan(shares=100.0), broker, dl, "LIVE", live_args,
                                  open_positions={}, resting_coins=set())
    assert broker.bracket_calls[0]["sz"] == pytest.approx(100.0)


def test_process_ticker_skipped_when_scaled_size_rounds_to_zero(live_args, monkeypatch):
    monkeypatch.setattr(live_executor, "_orderbook_imbalance_size_multiplier", lambda *a, **kw: 0.25)
    broker = _RecordingBroker()
    dl = _make_fake_dl()
    # 0.0001 shares * 0.25 = 0.000025 -> rounds to 0.0 at RecordingBroker's 4dp.
    result = live_executor._process_ticker(_meanrevert_plan(shares=0.0001), broker, dl, "LIVE", live_args,
                                           open_positions={}, resting_coins=set())
    assert result["status"] == "SKIPPED"
    assert "order book" in result["detail"]
    assert broker.bracket_calls == []


def test_process_momentum_ticker_scales_size_down(live_args, monkeypatch):
    monkeypatch.setattr(live_executor, "_orderbook_imbalance_size_multiplier", lambda *a, **kw: 0.5)
    broker = _RecordingBroker()
    live_executor._process_momentum_ticker(_momentum_plan(shares=100.0), broker, "LIVE", live_args,
                                           open_positions={}, resting_coins=set())
    assert broker.bracket_calls[0]["sz"] == pytest.approx(50.0)


def test_process_momentum_ticker_full_size_when_neutral(live_args, monkeypatch):
    monkeypatch.setattr(live_executor, "_orderbook_imbalance_size_multiplier", lambda *a, **kw: 1.0)
    broker = _RecordingBroker()
    live_executor._process_momentum_ticker(_momentum_plan(shares=100.0), broker, "LIVE", live_args,
                                           open_positions={}, resting_coins=set())
    assert broker.bracket_calls[0]["sz"] == pytest.approx(100.0)


def test_process_news_ticker_scales_size_down(live_args, monkeypatch):
    monkeypatch.setattr(live_executor, "_orderbook_imbalance_size_multiplier", lambda *a, **kw: 0.5)
    broker = _RecordingBroker()
    live_executor._process_news_ticker(_news_plan(shares=100.0), broker, "LIVE", live_args,
                                       open_positions={}, resting_coins=set())
    assert broker.bracket_calls[0]["sz"] == pytest.approx(50.0)


def test_process_news_ticker_full_size_when_neutral(live_args, monkeypatch):
    monkeypatch.setattr(live_executor, "_orderbook_imbalance_size_multiplier", lambda *a, **kw: 1.0)
    broker = _RecordingBroker()
    live_executor._process_news_ticker(_news_plan(shares=100.0), broker, "LIVE", live_args,
                                       open_positions={}, resting_coins=set())
    assert broker.bracket_calls[0]["sz"] == pytest.approx(100.0)


# ============================================================
# Entry-path wiring -- micro-price tightening, LIVE 2026-09-30 (see
# get_book_pressure()'s own docstring). All three plans above are SHORT
# (a sell), so tolerant_entry_px tightens UPWARD (a better/higher sell
# price) via max(); heavy BID size (support) pulls micro_price up toward
# the ask, past what best_bid alone would tighten to -- that gap is what
# these tests confirm actually reaches the submitted order.
# ============================================================

def _bp_pulled_toward_ask(best_bid=0.998, best_ask=1.0, bid_sz=99.0, ask_sz=1.0):
    """Heavy resting BUY size relative to sell -- micro_price sits close
    to best_ask, well past best_bid alone."""
    return {"best_bid": best_bid, "best_ask": best_ask, "bid_sz": bid_sz, "ask_sz": ask_sz,
            "mid": (best_bid + best_ask) / 2,
            "micro_price": (best_bid * ask_sz + best_ask * bid_sz) / (bid_sz + ask_sz),
            "spread_pct": (best_ask - best_bid) / best_bid}


def _bp_pulled_toward_bid(best_bid=1.0, best_ask=1.002, bid_sz=1.0, ask_sz=99.0):
    """Mirror shape for a LONG (buy): heavy resting SELL size pulls
    micro_price down close to best_bid, well past best_ask alone."""
    return {"best_bid": best_bid, "best_ask": best_ask, "bid_sz": bid_sz, "ask_sz": ask_sz,
            "mid": (best_bid + best_ask) / 2,
            "micro_price": (best_bid * ask_sz + best_ask * bid_sz) / (bid_sz + ask_sz),
            "spread_pct": (best_ask - best_bid) / best_bid}


def test_process_ticker_micro_price_tightens_short_entry_past_best_bid_alone(live_args, monkeypatch):
    monkeypatch.setattr(live_executor, "_orderbook_imbalance_size_multiplier", lambda *a, **kw: 1.0)
    broker = _RecordingBroker()
    bp = _bp_pulled_toward_ask()
    monkeypatch.setattr(broker, "get_book_pressure", lambda coin: bp)
    dl = _make_fake_dl()
    live_executor._process_ticker(_meanrevert_plan(shares=100.0), broker, dl, "LIVE", live_args,
                                  open_positions={}, resting_coins=set())
    entry_px = broker.bracket_calls[0]["entry_px"]
    assert entry_px == pytest.approx(bp["micro_price"], abs=1e-4)
    assert entry_px > bp["best_bid"]   # tighter than best_bid alone would have given


def test_process_momentum_ticker_micro_price_tightens_short_entry(live_args, monkeypatch):
    monkeypatch.setattr(live_executor, "_orderbook_imbalance_size_multiplier", lambda *a, **kw: 1.0)
    broker = _RecordingBroker()
    bp = _bp_pulled_toward_ask()
    monkeypatch.setattr(broker, "get_book_pressure", lambda coin: bp)
    live_executor._process_momentum_ticker(_momentum_plan(shares=100.0), broker, "LIVE", live_args,
                                           open_positions={}, resting_coins=set())
    entry_px = broker.bracket_calls[0]["entry_px"]
    assert entry_px == pytest.approx(bp["micro_price"], abs=1e-4)
    assert entry_px > bp["best_bid"]


def test_process_news_ticker_micro_price_tightens_short_entry(live_args, monkeypatch):
    monkeypatch.setattr(live_executor, "_orderbook_imbalance_size_multiplier", lambda *a, **kw: 1.0)
    broker = _RecordingBroker()
    bp = _bp_pulled_toward_ask()
    monkeypatch.setattr(broker, "get_book_pressure", lambda coin: bp)
    live_executor._process_news_ticker(_news_plan(shares=100.0), broker, "LIVE", live_args,
                                       open_positions={}, resting_coins=set())
    entry_px = broker.bracket_calls[0]["entry_px"]
    assert entry_px == pytest.approx(bp["micro_price"], abs=1e-4)
    assert entry_px > bp["best_bid"]


def test_process_ticker_micro_price_tightens_long_entry_past_best_ask_alone(live_args, monkeypatch):
    # Mirror case: a LONG (buy) plan, book pulled toward the bid.
    monkeypatch.setattr(live_executor, "_orderbook_imbalance_size_multiplier", lambda *a, **kw: 1.0)
    broker = _RecordingBroker()
    bp = _bp_pulled_toward_bid()
    monkeypatch.setattr(broker, "get_book_pressure", lambda coin: bp)
    dl = _make_fake_dl()
    # stop mirrored below entry -- a LONG with the SHORT fixture's 1.05 stop
    # is now (correctly) skipped by _stale_stop_reason
    long_plan = {**_meanrevert_plan(shares=100.0), "direction": "LONG", "sl1": 0.95}
    live_executor._process_ticker(long_plan, broker, dl, "LIVE", live_args,
                                  open_positions={}, resting_coins=set())
    entry_px = broker.bracket_calls[0]["entry_px"]
    assert entry_px == pytest.approx(bp["micro_price"], abs=1e-4)
    assert entry_px < bp["best_ask"]   # tighter than best_ask alone would have given


def test_process_ticker_micro_price_never_used_when_book_pressure_unavailable(live_args, monkeypatch):
    # get_book_pressure() failing/returning None must fall back cleanly to
    # the pre-existing tolerance/anchor logic, same fail-open contract as
    # every other confirmation layer in this file -- not a crash, not a
    # skip.
    monkeypatch.setattr(live_executor, "_orderbook_imbalance_size_multiplier", lambda *a, **kw: 1.0)
    broker = _RecordingBroker()   # default get_book_pressure returns None
    dl = _make_fake_dl()
    result = live_executor._process_ticker(_meanrevert_plan(shares=100.0), broker, dl, "LIVE", live_args,
                                           open_positions={}, resting_coins=set())
    assert result["status"] == "PENDING"   # GTC bracket resting -- not filled instantly, still a real success
    assert len(broker.bracket_calls) == 1


# ============================================================
# _execute_confirmed_news_flips -- the 4th (reactive/human-confirmed)
# entry path, separate control flow (a for-loop over pending flips using
# `continue`, not a per-ticker function returning a status dict).
# ============================================================

def _pending_flip_state():
    return {"FAKE": {"ticker": "FAKE", "from_side": "LONG", "to_direction": "SHORT",
                     "margin_used": 50.0, "leverage": 2.0, "strategy": "news",
                     "reason": "test", "created_iso": clock.utc_now_naive().isoformat()}}


def _synthetic_intraday_df():
    idx = pd.date_range("2026-09-14", periods=30, freq="15min")
    closes = 100.0 + np.cumsum(np.random.default_rng(0).normal(0, 0.1, 30))
    return pd.DataFrame({"close": closes}, index=idx)


@pytest.fixture
def _flip_isolate(monkeypatch):
    monkeypatch.setattr(live_executor, "_load_pending_news_flips_state", _pending_flip_state)
    monkeypatch.setattr(live_executor, "fetch_intraday", lambda symbol, interval="15m", limit=60: _synthetic_intraday_df())


def test_confirmed_news_flip_scales_size_down(_flip_isolate, monkeypatch):
    monkeypatch.setattr(live_executor, "_orderbook_imbalance_size_multiplier", lambda *a, **kw: 0.5)
    broker = _RecordingBroker()
    live_executor._execute_confirmed_news_flips(broker, [], {"FAKE": 100.0}, live=True)
    assert len(broker.bracket_calls) == 1
    unscaled_sz = broker.round_size("FAKE", (50.0 * 2.0) / 100.0)   # margin_used * leverage / entry_px
    assert broker.bracket_calls[0]["sz"] == pytest.approx(unscaled_sz * 0.5)


def test_confirmed_news_flip_full_size_when_neutral(_flip_isolate, monkeypatch):
    monkeypatch.setattr(live_executor, "_orderbook_imbalance_size_multiplier", lambda *a, **kw: 1.0)
    broker = _RecordingBroker()
    live_executor._execute_confirmed_news_flips(broker, [], {"FAKE": 100.0}, live=True)
    unscaled_sz = broker.round_size("FAKE", (50.0 * 2.0) / 100.0)
    assert broker.bracket_calls[0]["sz"] == pytest.approx(unscaled_sz)
