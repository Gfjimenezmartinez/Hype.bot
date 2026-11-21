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


# ============================================================
# get_order_book_imbalance -- 2026-09-14, explicit user request: "if we
# see a big sell in our order book, more sellers than buyers, it's
# obvious we'll see a major downfall, and vice versa." A second,
# independent l2_snapshot read from get_best_bid_ask() above -- same
# stub shape (levels[0]=bids desc, levels[1]=asks asc, each level a
# {"px", "sz", "n"} dict), confirmed live against Hyperliquid's own
# /info l2Book response (see get_best_bid_ask's own test above).
# ============================================================

def _book(bid_sizes, ask_sizes):
    return {"coin": "BTC",
            "levels": [
                [{"px": str(100.0 - i), "sz": str(sz), "n": 1} for i, sz in enumerate(bid_sizes)],
                [{"px": str(101.0 + i), "sz": str(sz), "n": 1} for i, sz in enumerate(ask_sizes)],
            ], "time": 0}


def test_get_order_book_imbalance_more_buyers_is_positive(broker):
    broker.info = _StubInfoLive(broker.info.coin_to_asset, broker.info.asset_to_sz_decimals,
                                 l2_books={"BTC": _book([10, 10], [2, 2])})
    ob = broker.get_order_book_imbalance("BTC", depth_levels=10)
    assert ob["imbalance"] > 0
    assert ob["bid_volume"] == pytest.approx(20.0)
    assert ob["ask_volume"] == pytest.approx(4.0)


def test_get_order_book_imbalance_more_sellers_is_negative(broker):
    broker.info = _StubInfoLive(broker.info.coin_to_asset, broker.info.asset_to_sz_decimals,
                                 l2_books={"BTC": _book([2, 2], [10, 10])})
    ob = broker.get_order_book_imbalance("BTC", depth_levels=10)
    assert ob["imbalance"] < 0


def test_get_order_book_imbalance_balanced_book_is_near_zero(broker):
    broker.info = _StubInfoLive(broker.info.coin_to_asset, broker.info.asset_to_sz_decimals,
                                 l2_books={"BTC": _book([5, 5], [5, 5])})
    ob = broker.get_order_book_imbalance("BTC", depth_levels=10)
    assert ob["imbalance"] == pytest.approx(0.0)


def test_get_order_book_imbalance_bounded_between_negative_one_and_one(broker):
    broker.info = _StubInfoLive(broker.info.coin_to_asset, broker.info.asset_to_sz_decimals,
                                 l2_books={"BTC": _book([100], [0.001])})
    ob = broker.get_order_book_imbalance("BTC", depth_levels=10)
    assert -1.0 <= ob["imbalance"] <= 1.0


def test_get_order_book_imbalance_respects_depth_levels_cap(broker):
    # 10 levels on each side, all equal size -- but only look at the
    # first 2, where bids happen to be heavier.
    bid_sizes = [10, 10] + [1] * 8
    ask_sizes = [1, 1] + [10] * 8
    broker.info = _StubInfoLive(broker.info.coin_to_asset, broker.info.asset_to_sz_decimals,
                                 l2_books={"BTC": _book(bid_sizes, ask_sizes)})
    ob_shallow = broker.get_order_book_imbalance("BTC", depth_levels=2)
    ob_deep = broker.get_order_book_imbalance("BTC", depth_levels=10)
    assert ob_shallow["imbalance"] > 0    # top 2 levels: bids heavier
    assert ob_deep["imbalance"] < 0       # full 10 levels: asks heavier overall


def test_get_order_book_imbalance_empty_book_returns_none(broker):
    empty_book = {"coin": "BTC", "levels": [[], []], "time": 0}
    broker.info = _StubInfoLive(broker.info.coin_to_asset, broker.info.asset_to_sz_decimals,
                                 l2_books={"BTC": empty_book})
    assert broker.get_order_book_imbalance("BTC") is None


def test_get_order_book_imbalance_unknown_coin_returns_none_not_raises(broker):
    broker.info = _StubInfoLive(broker.info.coin_to_asset, broker.info.asset_to_sz_decimals, l2_books={})
    assert broker.get_order_book_imbalance("NOPE") is None


def test_get_order_book_imbalance_one_sided_book_returns_extreme_not_error(broker):
    # Bids present, zero resting asks -- a real (if rare) book state, must
    # not divide by zero or raise.
    broker.info = _StubInfoLive(broker.info.coin_to_asset, broker.info.asset_to_sz_decimals,
                                 l2_books={"BTC": _book([5, 5], [])})
    ob = broker.get_order_book_imbalance("BTC")
    assert ob["imbalance"] == pytest.approx(1.0)


# ============================================================
# get_order_book_imbalance -- order-count-weighted fields (2026-09-30,
# explicit user request to think like an HFT: pro-rata/order-count
# awareness). Additive to the raw fields tested above -- these tests only
# cover *_weighted; the raw imbalance/bid_volume/ask_volume tests above
# are the regression check that adding this never changed them.
# ============================================================

def _book_n(bid_levels, ask_levels):
    """Like _book() above but each level is (sz, n) instead of just sz --
    needed to exercise order-count weighting specifically."""
    return {"coin": "BTC",
            "levels": [
                [{"px": str(100.0 - i), "sz": str(sz), "n": n} for i, (sz, n) in enumerate(bid_levels)],
                [{"px": str(101.0 + i), "sz": str(sz), "n": n} for i, (sz, n) in enumerate(ask_levels)],
            ], "time": 0}


def test_weighted_matches_raw_when_every_level_has_the_same_order_count(broker):
    # Uniform n on both sides -- the discount cancels out proportionally,
    # so the weighted imbalance should equal the raw one.
    broker.info = _StubInfoLive(broker.info.coin_to_asset, broker.info.asset_to_sz_decimals,
                                 l2_books={"BTC": _book_n([(10, 3), (10, 3)], [(4, 3), (4, 3)])})
    ob = broker.get_order_book_imbalance("BTC")
    assert ob["imbalance_weighted"] == pytest.approx(ob["imbalance"])


def test_spoofed_single_order_wall_is_discounted_vs_the_same_size_spread_across_many_orders():
    """The actual real-world case this exists for: a bid wall and an ask
    wall of IDENTICAL total size (so raw imbalance = 0, perfectly
    balanced) -- but the bid wall is ONE order (n=1, classic spoof shape)
    while the ask wall is the same size spread across many orders (n=20,
    much likelier to be real interest). The weighted imbalance should
    tilt bearish (favor the ask side / discount the suspicious bid)."""
    b = HyperliquidBroker.__new__(HyperliquidBroker)
    b.info = _StubInfoLive(coin_to_asset={"BTC": 0}, asset_to_sz_decimals={0: 5},
                            l2_books={"BTC": _book_n([(100, 1)], [(100, 20)])})
    ob = b.get_order_book_imbalance("BTC")
    assert ob["imbalance"] == pytest.approx(0.0)   # raw: perfectly balanced, sees no spoof
    assert ob["imbalance_weighted"] < 0             # weighted: correctly leans bearish (discounts the n=1 wall)


def test_order_count_shrinkage_pseudocount_controls_discount_strength():
    # Sanity-check the formula itself: n / (n + K) at K = ORDER_COUNT_SHRINKAGE_PSEUDOCOUNT.
    k = HyperliquidBroker.ORDER_COUNT_SHRINKAGE_PSEUDOCOUNT
    b = HyperliquidBroker.__new__(HyperliquidBroker)
    b.info = _StubInfoLive(coin_to_asset={"BTC": 0}, asset_to_sz_decimals={0: 5},
                            l2_books={"BTC": _book_n([(100, 1)], [(100, 1)])})
    ob = b.get_order_book_imbalance("BTC")
    expected_weight = 1.0 / (1.0 + k)
    assert ob["bid_volume_weighted"] == pytest.approx(100 * expected_weight)
    assert ob["ask_volume_weighted"] == pytest.approx(100 * expected_weight)


def test_weighted_volume_never_exceeds_raw_volume(broker):
    # The weight n/(n+K) is always in (0, 1) for finite n>0 -- weighted
    # volume can never be larger than raw, at any n.
    broker.info = _StubInfoLive(broker.info.coin_to_asset, broker.info.asset_to_sz_decimals,
                                 l2_books={"BTC": _book_n([(50, 1), (50, 2), (50, 50)], [(30, 1)])})
    ob = broker.get_order_book_imbalance("BTC")
    assert ob["bid_volume_weighted"] <= ob["bid_volume"]
    assert ob["ask_volume_weighted"] <= ob["ask_volume"]


def test_missing_n_field_falls_back_to_one_order_not_a_crash():
    # Defensive: an older/different book shape without "n" at all must
    # still work, treating the level as if it were a single order (the
    # most conservative assumption -- never OVER-trusts a level it can't
    # actually verify the order count for).
    book = {"coin": "BTC", "levels": [
        [{"px": "100.0", "sz": "10"}], [{"px": "101.0", "sz": "10"}],
    ], "time": 0}
    b = HyperliquidBroker.__new__(HyperliquidBroker)
    b.info = _StubInfoLive(coin_to_asset={"BTC": 0}, asset_to_sz_decimals={0: 5}, l2_books={"BTC": book})
    ob = b.get_order_book_imbalance("BTC")
    k = HyperliquidBroker.ORDER_COUNT_SHRINKAGE_PSEUDOCOUNT
    assert ob["bid_volume_weighted"] == pytest.approx(10 * (1.0 / (1.0 + k)))


def test_weighted_fields_present_alongside_unchanged_raw_fields(broker):
    # Regression check: adding the weighted fields must never change the
    # raw ones this method already returned before this feature existed.
    broker.info = _StubInfoLive(broker.info.coin_to_asset, broker.info.asset_to_sz_decimals,
                                 l2_books={"BTC": _book([10, 10], [2, 2])})
    ob = broker.get_order_book_imbalance("BTC", depth_levels=10)
    assert ob["imbalance"] > 0
    assert ob["bid_volume"] == pytest.approx(20.0)
    assert ob["ask_volume"] == pytest.approx(4.0)
    assert "imbalance_weighted" in ob and "bid_volume_weighted" in ob and "ask_volume_weighted" in ob


# ============================================================
# get_book_pressure -- 2026-09-29, explicit user request to use more of
# the order book (L1 spread, L2 depth). Same stub shape as get_best_bid_
# ask/get_order_book_imbalance above -- a THIRD independent l2_snapshot
# read, same "duplicate rather than thread a shared helper through a
# live, working entry path" precedent as get_order_book_imbalance's own
# comment.
# ============================================================

def test_get_book_pressure_parses_bid_ask_and_sizes(broker):
    book = {"coin": "BTC", "levels": [
        [{"px": "63332.0", "sz": "6.82024", "n": 19}],
        [{"px": "63333.0", "sz": "2.24784", "n": 21}],
    ], "time": 0}
    broker.info = _StubInfoLive(broker.info.coin_to_asset, broker.info.asset_to_sz_decimals,
                                 l2_books={"BTC": book})
    bp = broker.get_book_pressure("BTC")
    assert bp["best_bid"] == 63332.0
    assert bp["best_ask"] == 63333.0
    assert bp["bid_sz"] == pytest.approx(6.82024)
    assert bp["ask_sz"] == pytest.approx(2.24784)


def test_get_book_pressure_spread_pct_matches_the_formula_already_live_at_every_entry_site(broker):
    # (ask - bid) / bid -- kept byte-identical to the inline calculation
    # this method replaces at every _process_*_ticker() call site.
    broker.info = _StubInfoLive(broker.info.coin_to_asset, broker.info.asset_to_sz_decimals,
                                 l2_books={"BTC": _book([10], [10])})   # bid=100, ask=101 (see _book())
    bp = broker.get_book_pressure("BTC")
    assert bp["spread_pct"] == pytest.approx((101.0 - 100.0) / 100.0)


def test_get_book_pressure_balanced_sizes_micro_price_equals_mid(broker):
    broker.info = _StubInfoLive(broker.info.coin_to_asset, broker.info.asset_to_sz_decimals,
                                 l2_books={"BTC": _book([10], [10])})   # equal size both sides
    bp = broker.get_book_pressure("BTC")
    assert bp["micro_price"] == pytest.approx(bp["mid"])


def test_get_book_pressure_heavy_ask_size_pulls_micro_price_toward_bid(broker):
    # Heavy resting SELL size (ask) is downward pressure -- fair value
    # should lean toward the bid (that supply has to be absorbed first).
    broker.info = _StubInfoLive(broker.info.coin_to_asset, broker.info.asset_to_sz_decimals,
                                 l2_books={"BTC": _book([1], [99])})   # bid=100 sz=1, ask=101 sz=99
    bp = broker.get_book_pressure("BTC")
    assert bp["micro_price"] < bp["mid"]
    assert bp["micro_price"] == pytest.approx(bp["best_bid"], abs=0.5)   # heavily pulled toward the bid


def test_get_book_pressure_heavy_bid_size_pulls_micro_price_toward_ask(broker):
    # Mirror case: heavy resting BUY size (bid) is upward support --
    # fair value should lean toward the ask.
    broker.info = _StubInfoLive(broker.info.coin_to_asset, broker.info.asset_to_sz_decimals,
                                 l2_books={"BTC": _book([99], [1])})
    bp = broker.get_book_pressure("BTC")
    assert bp["micro_price"] > bp["mid"]
    assert bp["micro_price"] == pytest.approx(bp["best_ask"], abs=0.5)


def test_get_book_pressure_empty_book_returns_none(broker):
    empty_book = {"coin": "BTC", "levels": [[], []], "time": 0}
    broker.info = _StubInfoLive(broker.info.coin_to_asset, broker.info.asset_to_sz_decimals,
                                 l2_books={"BTC": empty_book})
    assert broker.get_book_pressure("BTC") is None


def test_get_book_pressure_one_sided_book_returns_none_not_error(broker):
    # Bids present, zero resting asks -- must not divide by zero or raise;
    # a one-sided book has no meaningful spread/micro-price to report.
    broker.info = _StubInfoLive(broker.info.coin_to_asset, broker.info.asset_to_sz_decimals,
                                 l2_books={"BTC": _book([5], [])})
    assert broker.get_book_pressure("BTC") is None


def test_get_book_pressure_unknown_coin_returns_none_not_raises(broker):
    broker.info = _StubInfoLive(broker.info.coin_to_asset, broker.info.asset_to_sz_decimals, l2_books={})
    assert broker.get_book_pressure("NOPE") is None


def test_get_book_pressure_zero_size_both_sides_falls_back_to_plain_mid(broker):
    # Degenerate but real (if rare) shape: a level can report sz=0 --
    # total_sz=0 must not divide by zero.
    broker.info = _StubInfoLive(broker.info.coin_to_asset, broker.info.asset_to_sz_decimals,
                                 l2_books={"BTC": _book([0], [0])})
    bp = broker.get_book_pressure("BTC")
    assert bp["micro_price"] == pytest.approx(bp["mid"])


# ============================================================
# nudge_stop_away_from_round_number -- avoids resting a stop exactly on
# an obvious stop-hunt level (see that method's own docstring: "The
# CryptoCartel Guidebook's How Not To Be Shaken Out" lesson)
# ============================================================

def test_nudge_pushes_stop_further_when_suspiciously_close_to_round_number(broker):
    # 77800 is 0.257% from 78000 -- inside the default 0.3% buffer.
    original = 77800.0
    nudged = broker.nudge_stop_away_from_round_number("BTC", original, is_buy=True)
    assert nudged != original


def test_nudge_leaves_stop_alone_when_far_from_any_round_number(broker):
    # 100.5 is ~0.5% from 100 -- outside the default 0.3% buffer.
    original = 100.5
    nudged = broker.nudge_stop_away_from_round_number("BTC", original, is_buy=True)
    assert nudged == original


def test_nudge_long_pushes_stop_down_away_from_price(broker):
    # is_buy=True means the POSITION is long (see _process_momentum_ticker's
    # own call: nudge_stop_away_from_round_number(coin, plan["sl1"],
    # plan["direction"] == "LONG")) -- a long's stop sits BELOW price, and
    # "away" means further down (more room), never tighter.
    original = 77800.0
    nudged = broker.nudge_stop_away_from_round_number("BTC", original, is_buy=True)
    assert nudged < original


def test_nudge_short_pushes_stop_up_away_from_price(broker):
    original = 77800.0
    nudged = broker.nudge_stop_away_from_round_number("BTC", original, is_buy=False)
    assert nudged > original


def test_nudge_is_scale_aware_for_a_small_cap_price(broker):
    # 0.0033 sits exactly on a round micro-level at ITS OWN scale -- the
    # method must check round-ness relative to the price's own magnitude,
    # not a fixed absolute grid that would never flag a sub-cent price.
    original = 0.0033
    nudged = broker.nudge_stop_away_from_round_number("kPEPE", original, is_buy=True)
    assert nudged != original


def test_nudge_never_widens_past_the_buffer_itself(broker):
    # The push is bounded by buffer_pct -- never a large, unbounded jump.
    # Some slack beyond the raw buffer_pct is expected: the final
    # round_price() tick-size rounding (BTC's tick is whole dollars at this
    # price level) can nudge the realized push slightly past the raw
    # buffer_pct math alone -- this checks "bounded," not "exact to the cent."
    original = 77000.5
    nudged = broker.nudge_stop_away_from_round_number("BTC", original, is_buy=True, buffer_pct=0.003)
    assert abs(nudged - original) / original <= 0.003 * 1.5


def test_nudge_non_positive_stop_returned_unchanged(broker):
    assert broker.nudge_stop_away_from_round_number("BTC", 0.0, is_buy=True) == 0.0
    assert broker.nudge_stop_away_from_round_number("BTC", -5.0, is_buy=True) == -5.0


# ============================================================
# _with_retry -- exponential backoff on transient Hyperliquid API errors
# (2026-09-11: Info(...)'s construction-time meta fetch hit a bare 429
# under heavy load and crashed the whole process instantly)
# ============================================================

def test_with_retry_succeeds_first_try_no_sleep(monkeypatch):
    monkeypatch.setattr(hyperliquid_broker.time, "sleep", lambda s: (_ for _ in ()).throw(
        AssertionError("should never sleep on a first-try success")))
    calls = []
    result = hyperliquid_broker._with_retry(lambda: calls.append(1) or "ok")
    assert result == "ok"
    assert len(calls) == 1


def test_with_retry_retries_on_retryable_status_then_succeeds(monkeypatch):
    sleeps = []
    monkeypatch.setattr(hyperliquid_broker.time, "sleep", lambda s: sleeps.append(s))
    attempts = {"n": 0}

    def flaky():
        attempts["n"] += 1
        if attempts["n"] < 3:
            raise hyperliquid_broker.ClientError(429, "rate_limited", "too many requests", {})
        return "ok"

    result = hyperliquid_broker._with_retry(flaky, attempts=4, base_delay=1.0)
    assert result == "ok"
    assert attempts["n"] == 3
    assert len(sleeps) == 2   # slept before retry 2 and retry 3, not before the final success


def test_with_retry_raises_immediately_on_non_retryable_status(monkeypatch):
    monkeypatch.setattr(hyperliquid_broker.time, "sleep", lambda s: (_ for _ in ()).throw(
        AssertionError("must not sleep/retry a non-retryable status")))

    def bad_request():
        raise hyperliquid_broker.ClientError(400, "bad_request", "malformed", {})

    with pytest.raises(hyperliquid_broker.ClientError):
        hyperliquid_broker._with_retry(bad_request, attempts=4, base_delay=1.0)


def test_with_retry_exhausts_attempts_then_raises(monkeypatch):
    monkeypatch.setattr(hyperliquid_broker.time, "sleep", lambda s: None)
    calls = {"n": 0}

    def always_fails():
        calls["n"] += 1
        raise hyperliquid_broker.ClientError(503, "unavailable", "down", {})

    with pytest.raises(hyperliquid_broker.ClientError):
        hyperliquid_broker._with_retry(always_fails, attempts=3, base_delay=1.0)
    assert calls["n"] == 3   # tried exactly `attempts` times, no more


def test_with_retry_retries_on_connection_error(monkeypatch):
    import requests
    monkeypatch.setattr(hyperliquid_broker.time, "sleep", lambda s: None)
    attempts = {"n": 0}

    def flaky():
        attempts["n"] += 1
        if attempts["n"] < 2:
            raise requests.exceptions.ConnectionError("blip")
        return "ok"

    assert hyperliquid_broker._with_retry(flaky, attempts=3, base_delay=1.0) == "ok"


# ============================================================
# get_total_withdrawals -- withdrawal-only peak-equity correction (2026-
# 08-06: a real withdrawal was misread as a 47.5% trading drawdown and
# fired the kill switch; separately, netting deposits here double-counted
# a deposit already reflected via the caller's own peak-tracking)
# ============================================================

class _StubInfoLedger:
    def __init__(self, updates):
        self._updates = updates

    def user_non_funding_ledger_updates(self, address, since_ms):
        return self._updates


def _ledger_broker(broker, updates):
    broker.info = _StubInfoLedger(updates)
    broker.account_address = "0xAAAA"
    return broker


def test_get_total_withdrawals_counts_withdraw_type(broker):
    _ledger_broker(broker, [{"delta": {"type": "withdraw", "usdc": "50.0"}}])
    assert broker.get_total_withdrawals(0) == pytest.approx(50.0)


def test_get_total_withdrawals_counts_send_to_sink_address(broker):
    sink = broker._WITHDRAW_SINK_ADDRESS
    _ledger_broker(broker, [{"delta": {"type": "send", "destination": sink.upper(), "usdcValue": "25.0"}}])
    assert broker.get_total_withdrawals(0) == pytest.approx(25.0)   # case-insensitive match


def test_get_total_withdrawals_ignores_send_to_other_address(broker):
    _ledger_broker(broker, [{"delta": {"type": "send", "destination": "0xSomeoneElse", "usdcValue": "25.0"}}])
    assert broker.get_total_withdrawals(0) == 0.0


def test_get_total_withdrawals_ignores_deposits_never_nets_them(broker):
    # Real historical bug (2026-08-06): netting a deposit against withdrawals
    # here double-counted it on top of the caller's own peak already having
    # risen to reflect it, fabricating an ~80% drawdown off one deposit.
    _ledger_broker(broker, [{"delta": {"type": "deposit", "usdc": "1000.0"}}])
    assert broker.get_total_withdrawals(0) == 0.0


def test_get_total_withdrawals_ignores_unrelated_ledger_types(broker):
    _ledger_broker(broker, [
        {"delta": {"type": "vaultDeposit", "usdc": "10.0"}},
        {"delta": {"type": "liquidation", "usdc": "10.0"}},
        {"delta": {"type": "accountClassTransfer", "usdc": "10.0"}},
    ])
    assert broker.get_total_withdrawals(0) == 0.0


def test_get_total_withdrawals_sums_multiple_real_withdrawals(broker):
    _ledger_broker(broker, [
        {"delta": {"type": "withdraw", "usdc": "50.0"}},
        {"delta": {"type": "withdraw", "usdc": "30.5"}},
    ])
    assert broker.get_total_withdrawals(0) == pytest.approx(80.5)


def test_get_total_withdrawals_skips_malformed_amount_without_raising(broker):
    _ledger_broker(broker, [
        {"delta": {"type": "withdraw", "usdc": "not-a-number"}},
        {"delta": {"type": "withdraw", "usdc": "10.0"}},
    ])
    assert broker.get_total_withdrawals(0) == pytest.approx(10.0)


def test_get_total_withdrawals_fails_open_to_zero_on_fetch_exception(broker):
    class _RaisingInfo:
        def user_non_funding_ledger_updates(self, address, since_ms):
            raise RuntimeError("rate limited")
    broker.info = _RaisingInfo()
    broker.account_address = "0xAAAA"
    assert broker.get_total_withdrawals(0) == 0.0


# ============================================================
# get_frontend_open_orders -- 2026-10-01, real bug found live:
# check_stop_coverage_gaps() classifies a resting order as a genuine stop
# via `"Stop" in order.get("orderType", "")`, but its caller was feeding
# it get_open_orders()'s plain list, which never carries an orderType key
# at all -- so stop_sz was always computed as 0 regardless of real
# coverage. frontend_open_orders (the SDK's richer endpoint) does carry
# it; this is the new broker method that exposes it.
# ============================================================

def test_get_frontend_open_orders_passes_through_the_raw_list(broker):
    class _FrontendInfo:
        def frontend_open_orders(self, address):
            assert address == "0xDEADBEEF"
            return [{"coin": "ETH", "orderType": "Stop Market", "sz": "0.4434", "reduceOnly": True}]
    broker.info = _FrontendInfo()
    broker.account_address = "0xDEADBEEF"
    orders = broker.get_frontend_open_orders()
    assert orders == [{"coin": "ETH", "orderType": "Stop Market", "sz": "0.4434", "reduceOnly": True}]


def test_get_frontend_open_orders_carries_order_type_unlike_plain_open_orders(broker):
    # The actual bug, reproduced directly: the plain endpoint's shape has
    # no orderType key, the frontend one does -- this is the field
    # check_stop_coverage_gaps() depends on to tell a stop from a TP.
    class _BothInfo:
        def open_orders(self, address):
            return [{"coin": "ETH", "sz": "0.4434", "reduceOnly": True}]   # no orderType

        def frontend_open_orders(self, address):
            return [{"coin": "ETH", "sz": "0.4434", "reduceOnly": True, "orderType": "Stop Market"}]
    broker.info = _BothInfo()
    broker.account_address = "0xDEADBEEF"
    plain = broker.get_open_orders()
    rich = broker.get_frontend_open_orders()
    assert "orderType" not in plain[0]
    assert rich[0]["orderType"] == "Stop Market"


def test_get_withdrawals_returns_ids_and_raises_on_fetch_failure(broker):
    sink = broker._WITHDRAW_SINK_ADDRESS
    _ledger_broker(broker, [{"time": 5, "hash": "0xabc",
                             "delta": {"type": "send", "destination": sink, "usdcValue": "324.74"}},
                            {"time": 6, "hash": "0xdef", "delta": {"type": "deposit", "usdc": "10"}}])
    assert broker.get_withdrawals(0) == [{"id": "0xabc", "time": 5, "amount": 324.74}]

    class Boom:
        def user_non_funding_ledger_updates(self, address, since_ms):
            raise ValueError("bad request")   # non-retryable: raised straight through
    broker.info = Boom()
    with pytest.raises(ValueError):
        broker.get_withdrawals(0)
    assert broker.get_total_withdrawals(0) == 0.0   # the summed helper still fails open
