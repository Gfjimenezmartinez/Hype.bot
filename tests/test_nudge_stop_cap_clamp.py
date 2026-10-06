"""
Regression tests for _clamp_nudged_stop_to_strategy_cap() (30_live_
executor.py) -- 2026-10-02, real finding: nudge_stop_away_from_round_
number() runs INSIDE _process_ticker()/_process_momentum_ticker(), AFTER
_apply_meanrevert_max_stop_veto()/_apply_momentum_max_stop_veto() already
ran upstream on `trades`/`momentum_plans`. The nudge only ever WIDENS a
stop (never tightens, by its own docstring), so a candidate that cleared
the veto by a hair can come out the other side of the nudge OVER the cap,
with nothing downstream to catch it.

Confirmed live: CHIP's meanrevert LONG (entry=0.04154) cleared the veto
at an un-nudged ~9.99% (sl1~0.037390, 0.29% from the round 0.0375 level --
inside the nudge's own 0.3% trigger buffer), then got nudged to sl1=
0.037278 (10.26%) -- over the 10% cap -- and was placed as-is, three
separate times, in a process already confirmed to be running the current
10%-cap code throughout. This clamp is called right after the nudge at
both call sites, pulling the final stop back to the strategy's own cap
(same cap sources/cascade_continuation exemption as reconcile_tranches()'s
tranche-2 finalize clamp) instead of letting the nudge's widening escape
the cap the veto already enforced.
"""
import importlib

import pytest

live_executor = importlib.import_module("30_live_executor")


def test_chip_real_shape_clamped_to_meanrevert_cap():
    # Real 2026-10-02 numbers: pre-nudge sl1 ~0.037390 (9.99%, passed the
    # veto), nudged to 0.037278 (10.26%, over the 10% cap).
    entry = 0.04154
    nudged_sl1 = 0.037278
    clamped = live_executor._clamp_nudged_stop_to_strategy_cap(entry, nudged_sl1, True, "meanrevert", None)
    stop_pct = abs(entry - clamped) / entry
    assert stop_pct <= live_executor.MEANREVERT_MAX_STOP_PCT + 1e-9


def test_meanrevert_nudge_within_cap_is_untouched():
    entry = 100.0
    nudged_sl1 = 91.0   # 9% -- still under the 10% cap, nudge should pass through unclamped
    clamped = live_executor._clamp_nudged_stop_to_strategy_cap(entry, nudged_sl1, True, "meanrevert", None)
    assert clamped == nudged_sl1


def test_momentum_generic_signal_type_clamped_to_three_pct():
    entry = 100.0
    nudged_sl1 = 95.5   # 4.5%, over momentum's generic 3% cap
    clamped = live_executor._clamp_nudged_stop_to_strategy_cap(entry, nudged_sl1, True, "momentum", None)
    stop_pct = abs(entry - clamped) / entry
    assert stop_pct == pytest.approx(live_executor.MOMENTUM_MAX_STOP_PCT)


def test_momentum_daily_breakout_gets_its_own_wider_cap():
    entry = 100.0
    nudged_sl1 = 94.0   # 6%, over the generic 3% cap but under daily_breakout's 5%... actually over both
    clamped = live_executor._clamp_nudged_stop_to_strategy_cap(entry, nudged_sl1, True, "momentum", "daily_breakout")
    stop_pct = abs(entry - clamped) / entry
    assert abs(stop_pct - live_executor.MOMENTUM_BREAKOUT_MAX_STOP_PCT) < 1e-9


def test_momentum_cascade_continuation_exempt_even_past_any_cap():
    entry = 100.0
    nudged_sl1 = 80.0   # 20% -- would be clamped hard for any other signal_type
    clamped = live_executor._clamp_nudged_stop_to_strategy_cap(entry, nudged_sl1, True, "momentum", "cascade_continuation")
    assert clamped == nudged_sl1


def test_short_direction_clamps_upward_not_downward():
    entry = 100.0
    nudged_sl1 = 111.0   # 11%, over meanrevert's 10% cap, SHORT so sl1 sits above entry
    clamped = live_executor._clamp_nudged_stop_to_strategy_cap(entry, nudged_sl1, False, "meanrevert", None)
    assert clamped == pytest.approx(110.0)


def test_unknown_strategy_passes_through_unclamped():
    clamped = live_executor._clamp_nudged_stop_to_strategy_cap(100.0, 50.0, True, "news", None)
    assert clamped == 50.0


def test_clamp_is_called_after_nudge_in_meanrevert_process_ticker(monkeypatch, tmp_path):
    # Wires a fake broker whose nudge ALWAYS widens past the cap, and
    # confirms the logged sl1 (what actually gets sent to the exchange)
    # never exceeds MEANREVERT_MAX_STOP_PCT -- the exact live gap this
    # whole fix closes, exercised through _process_ticker() itself rather
    # than the helper in isolation.
    monkeypatch.setattr(live_executor, "LOG_PATH", str(tmp_path / "orders_log.csv"))

    class _FakeDL:
        pass

    class _FakeBroker:
        def get_live_mids(self):
            return {}

        def nudge_stop_away_from_round_number(self, coin, stop_px, is_buy):
            # Mirrors the real bug precisely: pushes just past the cap
            # from a pre-nudge value that was just under it.
            return stop_px * 0.997 if is_buy else stop_px * 1.003

        def round_size(self, coin, qty):
            return round(qty, 2)

        def get_book_pressure(self, coin):
            return None

        def round_price(self, coin, px):
            return round(px, 6)

    import types
    live_executor_resolve = live_executor.resolve_coin
    monkeypatch.setattr(live_executor, "resolve_coin", lambda ticker, dl, broker: "CHIP")
    monkeypatch.setattr(live_executor, "_orderbook_imbalance_size_multiplier", lambda *a, **k: 1.0)
    monkeypatch.setattr(live_executor, "_log_book_pressure", lambda *a, **k: None)
    monkeypatch.setattr(live_executor.news_feed, "get_position_news_signal", lambda *a, **k: {"reason": None})
    monkeypatch.setattr(live_executor.llm_advisor, "get_llm_conviction_adjustment", lambda *a, **k: {"active": False, "conviction_mult": 1.0})
    monkeypatch.setattr(live_executor.llm_advisor, "get_llm_bear_case_check", lambda *a, **k: {"active": False})
    monkeypatch.setattr(live_executor.llm_advisor, "combine_lenses", lambda *a, **k: {"active": False, "conviction_mult": 1.0, "reasoning": ""})

    entry = 0.04154
    pre_nudge_sl1 = entry - entry * 0.0999   # 9.99%, clears the veto pre-nudge
    plan = {"ticker": "CHIP", "direction": "LONG", "entry": entry, "sl1": pre_nudge_sl1,
            "tp1": entry * 1.15, "tp2": entry * 1.15, "shares": 1000.0, "leverage": 1.0,
            "conviction": 0.45, "regime": None, "fc_source": None, "fc_total": None,
            "ml": None, "bayes_detect": None, "quantile_signal": False}

    args = types.SimpleNamespace(live=False, profile="main")
    row = live_executor._process_ticker(plan, _FakeBroker(), _FakeDL(), "LIVE", args,
                                         open_positions={}, resting_coins=set(), live_mids={})
    # size will round to 0 well before any order attempt (no real sizing
    # context here) -- what matters is base_row's sl1, computed BEFORE
    # that point, already reflects the clamped (not raw-nudged) value.
    stop_pct = abs(entry - row["sl1"]) / entry
    assert stop_pct <= live_executor.MEANREVERT_MAX_STOP_PCT + 1e-9
