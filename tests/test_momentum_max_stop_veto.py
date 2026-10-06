"""
Regression tests for 30_live_executor.py's _apply_momentum_max_stop_veto()
-- 2026-09-30, real finding bucketing all 111 closed momentum trades in
live_orders_log.csv by their own stop distance: 0-1.5% stop -> net
+$33.81 (42 trades), 1.5-3% -> +$2.17 (7 trades), 3%+ -> net -$104.84 (68
trades). Not a single bad day (spans 10 of 15 trading days) and barely
moves even excluding the 2026-09-24 concentration cluster fixed
separately. structure_fade SHORT specifically: wide-stop trades went
0-for-12 (100% loss rate); tight-stop went 17-for-19. This is a VETO
(skip the trade), deliberately not a resize of the stop itself -- see
MOMENTUM_MAX_STOP_PCT's own comment for why resizing would reintroduce a
DIFFERENT, already-fixed failure mode (noise stop-outs from a stop sized
too tight for an hours-long hold, 2026-07-30).
"""
import importlib

live_executor = importlib.import_module("30_live_executor")


def _plan(ticker="FAKE", direction="SHORT", entry=100.0, stop_pct=0.02, signal_type="structure_fade"):
    sign = 1 if direction == "LONG" else -1
    sl1 = entry * (1 - stop_pct * sign)
    return {"ticker": ticker, "direction": direction, "entry": entry, "sl1": sl1,
            "conviction": 0.6, "signal_type": signal_type}


def test_tight_stop_passes_through():
    plans = [_plan(stop_pct=0.01)]
    kept = live_executor._apply_momentum_max_stop_veto(plans)
    assert len(kept) == 1


def test_exactly_at_cap_passes_through():
    plans = [_plan(stop_pct=live_executor.MOMENTUM_MAX_STOP_PCT)]
    kept = live_executor._apply_momentum_max_stop_veto(plans)
    assert len(kept) == 1


def test_wide_stop_short_is_vetoed():
    plans = [_plan(direction="SHORT", stop_pct=0.045)]
    kept = live_executor._apply_momentum_max_stop_veto(plans)
    assert kept == []


def test_wide_stop_long_is_vetoed():
    plans = [_plan(direction="LONG", stop_pct=0.05)]
    kept = live_executor._apply_momentum_max_stop_veto(plans)
    assert kept == []


def test_real_incident_shape_structure_fade_short():
    """BCH's real shape: entry 266.44, sl1 278.39 (stop ~4.49%) -- this
    exact trade lost $20.87, the single worst structure_fade SHORT."""
    plans = [_plan(ticker="BCH", direction="SHORT", entry=266.44, stop_pct=0.0449,
                   signal_type="structure_fade")]
    kept = live_executor._apply_momentum_max_stop_veto(plans)
    assert kept == []


def test_cascade_continuation_is_exempt_even_with_a_wide_stop():
    plans = [_plan(signal_type="cascade_continuation", stop_pct=0.10)]
    kept = live_executor._apply_momentum_max_stop_veto(plans)
    assert len(kept) == 1


def test_mixed_batch_only_wide_ones_dropped():
    plans = [_plan(ticker="TIGHT", stop_pct=0.01),
             _plan(ticker="WIDE", stop_pct=0.08),
             _plan(ticker="CASCADE", signal_type="cascade_continuation", stop_pct=0.08)]
    kept = live_executor._apply_momentum_max_stop_veto(plans)
    assert {p["ticker"] for p in kept} == {"TIGHT", "CASCADE"}


def test_returns_a_new_list_does_not_mutate_input():
    plans = [_plan(ticker="WIDE", stop_pct=0.08)]
    plans_id = id(plans)
    kept = live_executor._apply_momentum_max_stop_veto(plans)
    assert id(plans) == plans_id   # input object itself untouched
    assert len(plans) == 1          # original list still has the "vetoed" entry
    assert kept == []               # returned list does not


def test_missing_entry_or_sl_fails_open_not_crash():
    plans = [{"ticker": "BROKEN", "direction": "SHORT", "entry": None, "sl1": 95.0,
              "conviction": 0.5, "signal_type": "structure_fade"},
             {"ticker": "BROKEN2", "direction": "SHORT", "entry": 100.0, "sl1": None,
              "conviction": 0.5, "signal_type": "structure_fade"}]
    kept = live_executor._apply_momentum_max_stop_veto(plans)
    assert len(kept) == 2


def test_no_signal_type_key_treated_as_momentum_not_cascade():
    plans = [{"ticker": "PLAIN", "direction": "SHORT", "entry": 100.0, "sl1": 108.0,
              "conviction": 0.5}]   # no signal_type at all
    kept = live_executor._apply_momentum_max_stop_veto(plans)
    assert kept == []   # 8% stop, no signal_type -- still vetoed, not treated as cascade


def test_empty_list_is_a_noop():
    assert live_executor._apply_momentum_max_stop_veto([]) == []


def test_custom_threshold_override():
    plans = [_plan(stop_pct=0.02)]
    kept = live_executor._apply_momentum_max_stop_veto(plans, max_stop_pct=0.01)
    assert kept == []


# ============================================================
# Signal-type-specific cap -- 2026-10-01, real finding: daily_breakout/
# major_breakout's own stop formula caps itself at 5% by design; the flat
# 3% veto was cutting off the upper half of a range that formula was
# deliberately built to use. Checked by signal_type (not aggregated):
# daily_breakout's own 3-5% bucket nets +$0.87 (8 trades, near-breakeven,
# not a loser), the real damage sits above 5% (-$62.04, 39 trades) --
# almost certainly tranche-2 blending, not the entry formula itself.
# structure_fade stays on the tighter 3% (bad even at 3-5%: -$24.88).
# ============================================================

def test_daily_breakout_gets_the_wider_five_pct_cap():
    assert live_executor.MOMENTUM_BREAKOUT_MAX_STOP_PCT == 0.05
    plans = [_plan(stop_pct=0.045, signal_type="daily_breakout")]   # over 3%, under 5%
    kept = live_executor._apply_momentum_max_stop_veto(plans)
    assert len(kept) == 1


def test_major_breakout_gets_the_wider_five_pct_cap():
    plans = [_plan(stop_pct=0.045, signal_type="major_breakout")]
    kept = live_executor._apply_momentum_max_stop_veto(plans)
    assert len(kept) == 1


def test_daily_breakout_still_vetoed_beyond_its_own_five_pct_cap():
    plans = [_plan(stop_pct=0.06, signal_type="daily_breakout")]
    kept = live_executor._apply_momentum_max_stop_veto(plans)
    assert kept == []


def test_structure_fade_still_uses_the_tighter_three_pct_cap():
    # Same 4.5% stop that daily_breakout (above) now clears -- structure_fade
    # must still be vetoed at it, confirming the two signal_types really do
    # use different ceilings, not a global loosening.
    plans = [_plan(stop_pct=0.045, signal_type="structure_fade")]
    kept = live_executor._apply_momentum_max_stop_veto(plans)
    assert kept == []


def test_plain_momentum_no_signal_type_still_uses_the_tighter_cap():
    plans = [{"ticker": "PLAIN", "direction": "SHORT", "entry": 100.0, "sl1": 104.5,
              "conviction": 0.5}]   # 4.5% stop, no signal_type
    kept = live_executor._apply_momentum_max_stop_veto(plans)
    assert kept == []


def test_mixed_signal_types_each_use_their_own_cap():
    plans = [_plan(ticker="BREAKOUT", stop_pct=0.045, signal_type="daily_breakout"),
             _plan(ticker="FADE", stop_pct=0.045, signal_type="structure_fade")]
    kept = live_executor._apply_momentum_max_stop_veto(plans)
    assert {p["ticker"] for p in kept} == {"BREAKOUT"}
