"""
Regression tests for reconcile_tranches()'s finalize branch (30_live_
executor.py) -- 2026-10-01, real finding: preserving tranche-2's
"same total risk as a single-entry trade" invariant EXACTLY (final_stop
= avg_price + (sl1_orig - entry_orig)) can push the BLENDED stop's %
distance from avg_price past MOMENTUM_MAX_STOP_PCT/MEANREVERT_MAX_STOP_PCT
even when tranche 1's own entry comfortably cleared the entry-side veto
at the time. Confirmed live: ICP/ASTER/STX (momentum) all finalized at
5.3%/5.6%/6.1% blended stops after passing the entry veto cleanly. The
fix clamps the final stop to EACH strategy's own cap (momentum's
cascade_continuation exempt), accepting less than the original dollar
risk rather than preserving it at a stop distance already proven bad.

No live network -- broker is a fake stub.
"""
import importlib

import pandas as pd
import pytest

live_executor = importlib.import_module("30_live_executor")


class _FakeBroker:
    def __init__(self):
        self.sl_calls = []
        self.tp_calls = []
        self.cancel_calls = []
        self._next_oid = 500

    def _oid(self):
        self._next_oid += 1
        return self._next_oid

    def round_size(self, coin, qty):
        return round(qty, 6)

    def stop_loss(self, coin, is_buy_side, sz, px):
        self.sl_calls.append((coin, is_buy_side, sz, px))
        return {"response": {"data": {"statuses": [{"resting": {"oid": self._oid()}}]}}}

    def take_profit(self, coin, is_buy_side, sz, px):
        self.tp_calls.append((coin, is_buy_side, sz, px))
        return {"response": {"data": {"statuses": [{"resting": {"oid": self._oid()}}]}}}

    def cancel_order(self, coin, oid):
        self.cancel_calls.append((coin, oid))

    def get_open_orders(self):
        return []


@pytest.fixture(autouse=True)
def _isolate(tmp_path, monkeypatch):
    monkeypatch.setattr(live_executor, "LOG_PATH", str(tmp_path / "orders_log.csv"))


def _row(direction="LONG", entry_orig=100.0, sl1_orig=97.5, trigger_px=50.0,
         strategy="momentum", signal_type=None, tp1_orig=None, tp2_orig=None):
    if tp1_orig is None:
        tp1_orig = entry_orig + 10.0 if direction == "LONG" else entry_orig - 10.0
    if tp2_orig is None:
        tp2_orig = tp1_orig
    return {"mode": "LIVE", "ticker": "FAKE", "coin": "FAKE", "direction": direction,
            "entry_price": entry_orig, "size": 10.0, "sl1": sl1_orig, "tp1": tp1_orig, "tp2": tp2_orig,
            "status": "SL_ONLY", "closed": False, "tranche2_status": "RESTING",
            "tranche2_oid": 111, "tranche2_trigger_px": trigger_px, "sl_oid": 222,
            "strategy": strategy, "signal_type": signal_type}


def _run(row, current_sz=20.0):
    """Writes one SL_ONLY/RESTING row, runs reconcile_tranches() with a
    fake broker reporting the position doubled (tranche 2 filled), and
    returns (finalized_row, broker)."""
    live_executor._save_log(pd.DataFrame([row]))
    broker = _FakeBroker()
    open_positions = {"FAKE": {"szi": current_sz if row["direction"] == "LONG" else -current_sz}}
    log_df, finalized = live_executor.reconcile_tranches(broker, open_positions=open_positions,
                                                         open_orders=[], live=True)
    return log_df.iloc[0], broker


def test_momentum_wide_blended_stop_gets_clamped_long():
    # avg=(100+50)/2=75; uncapped final_stop=75+(97.5-100)=72.5 -> 3.33% (over 3%)
    row = _row(direction="LONG", entry_orig=100.0, sl1_orig=97.5, trigger_px=50.0, strategy="momentum")
    result, broker = _run(row)
    avg_price = 75.0
    expected_clamped = avg_price - avg_price * live_executor.MOMENTUM_MAX_STOP_PCT
    assert result["sl1"] == pytest.approx(expected_clamped)
    stop_pct = abs(avg_price - result["sl1"]) / avg_price
    assert stop_pct <= live_executor.MOMENTUM_MAX_STOP_PCT + 1e-9


def test_momentum_wide_blended_stop_gets_clamped_short():
    # avg=(100+50)/2=75; uncapped final_stop=75+(102.5-100)=77.5 -> 3.33% (over 3%)
    row = _row(direction="SHORT", entry_orig=100.0, sl1_orig=102.5, trigger_px=50.0, strategy="momentum")
    result, broker = _run(row)
    avg_price = 75.0
    expected_clamped = avg_price + avg_price * live_executor.MOMENTUM_MAX_STOP_PCT
    assert result["sl1"] == pytest.approx(expected_clamped)


def test_momentum_compliant_blended_stop_is_untouched():
    # avg=(100+90)/2=95; uncapped final_stop=95+(98-100)=93 -> 2.1% (well under 3%)
    row = _row(direction="LONG", entry_orig=100.0, sl1_orig=98.0, trigger_px=90.0, strategy="momentum")
    result, _ = _run(row)
    assert result["sl1"] == pytest.approx(93.0)


def test_meanrevert_under_its_own_cap_is_not_clamped():
    # Same shape as the LONG momentum case above (3.33% uncapped), but
    # strategy=meanrevert -- meanrevert's OWN cap is 10% (raised from 5%
    # the same day, see MEANREVERT_MAX_STOP_PCT's own comment), wider
    # than momentum's 3%, so this specific blend doesn't trip it.
    row = _row(direction="LONG", entry_orig=100.0, sl1_orig=97.5, trigger_px=50.0, strategy="meanrevert")
    result, _ = _run(row)
    assert result["sl1"] == pytest.approx(72.5)   # uncapped value, untouched


def test_meanrevert_wide_blended_stop_gets_clamped_at_its_own_cap():
    # avg=(100+20)/2=60; uncapped final_stop=60+(90-100)=50 -> 16.67%
    # (over meanrevert's 10% cap, though momentum's 3% cap would also
    # fire here -- this isolates meanrevert's OWN threshold specifically).
    row = _row(direction="LONG", entry_orig=100.0, sl1_orig=90.0, trigger_px=20.0, strategy="meanrevert")
    result, _ = _run(row)
    avg_price = 60.0
    expected_clamped = avg_price - avg_price * live_executor.MEANREVERT_MAX_STOP_PCT
    assert result["sl1"] == pytest.approx(expected_clamped)
    stop_pct = abs(avg_price - result["sl1"]) / avg_price
    assert stop_pct <= live_executor.MEANREVERT_MAX_STOP_PCT + 1e-9


def test_momentum_and_meanrevert_use_different_caps_on_the_same_shape():
    # Same exact entry/trigger shape (3.33% uncapped) clamped differently
    # per strategy -- momentum's 3% cap binds, meanrevert's 10% cap doesn't.
    mom_row = _row(direction="LONG", entry_orig=100.0, sl1_orig=97.5, trigger_px=50.0, strategy="momentum")
    mr_row = _row(direction="LONG", entry_orig=100.0, sl1_orig=97.5, trigger_px=50.0, strategy="meanrevert")
    mom_result, _ = _run(mom_row)
    mr_result, _ = _run(mr_row)
    assert mom_result["sl1"] != pytest.approx(mr_result["sl1"])
    assert mr_result["sl1"] == pytest.approx(72.5)   # meanrevert: untouched


def test_cascade_continuation_is_exempt_even_with_a_wide_blended_stop():
    row = _row(direction="LONG", entry_orig=100.0, sl1_orig=97.5, trigger_px=50.0,
              strategy="momentum", signal_type="cascade_continuation")
    result, _ = _run(row)
    assert result["sl1"] == pytest.approx(72.5)   # uncapped value, untouched


def test_clamped_stop_still_actually_sent_to_the_broker():
    row = _row(direction="LONG", entry_orig=100.0, sl1_orig=97.5, trigger_px=50.0, strategy="momentum")
    result, broker = _run(row)
    assert len(broker.sl_calls) == 1
    _, _, _, sl_px_sent = broker.sl_calls[0]
    assert sl_px_sent == pytest.approx(result["sl1"])


def test_take_profit_unaffected_by_the_stop_clamp():
    # TP keeps the ORIGINAL reward distance regardless of the stop clamp --
    # clamping the stop tighter only improves R:R, never touches the reward side.
    row = _row(direction="LONG", entry_orig=100.0, sl1_orig=97.5, trigger_px=50.0,
              strategy="momentum", tp1_orig=110.0, tp2_orig=110.0)
    result, _ = _run(row)
    avg_price = 75.0
    assert result["tp1"] == pytest.approx(avg_price + (110.0 - 100.0))


def test_finalized_status_is_placed():
    row = _row(direction="LONG", entry_orig=100.0, sl1_orig=97.5, trigger_px=50.0, strategy="momentum")
    result, _ = _run(row)
    assert result["status"] == "PLACED"
    assert result["tranche2_status"] == "FILLED"


# ============================================================
# Signal-type-specific cap -- 2026-10-01, same real finding as
# MOMENTUM_BREAKOUT_MAX_STOP_PCT's own comment: daily_breakout's own
# -$62.04/39-trade damage sat almost entirely ABOVE 5%, a ceiling its
# own entry formula should never produce -- i.e. largely THIS exact
# tranche-2 blending effect, just capped at the wrong ceiling.
# ============================================================

def test_daily_breakout_under_its_own_five_pct_cap_is_not_clamped():
    # Same 3.33%-uncapped shape that generic momentum (no signal_type)
    # DOES clamp at 3% -- daily_breakout's own wider 5% cap leaves it
    # untouched.
    row = _row(direction="LONG", entry_orig=100.0, sl1_orig=97.5, trigger_px=50.0,
              strategy="momentum", signal_type="daily_breakout")
    result, _ = _run(row)
    assert result["sl1"] == pytest.approx(72.5)   # uncapped value, untouched


def test_daily_breakout_still_clamped_beyond_its_own_five_pct_cap():
    # avg=(100+20)/2=60; uncapped final_stop=60+(94-100)=54 -> 10% (over
    # daily_breakout's own 5% cap too).
    row = _row(direction="LONG", entry_orig=100.0, sl1_orig=94.0, trigger_px=20.0,
              strategy="momentum", signal_type="daily_breakout")
    result, _ = _run(row)
    avg_price = 60.0
    expected_clamped = avg_price - avg_price * live_executor.MOMENTUM_BREAKOUT_MAX_STOP_PCT
    assert result["sl1"] == pytest.approx(expected_clamped)


def test_generic_momentum_and_daily_breakout_clamp_differently_on_the_same_shape():
    generic_row = _row(direction="LONG", entry_orig=100.0, sl1_orig=97.5, trigger_px=50.0,
                       strategy="momentum", signal_type=None)
    breakout_row = _row(direction="LONG", entry_orig=100.0, sl1_orig=97.5, trigger_px=50.0,
                        strategy="momentum", signal_type="daily_breakout")
    generic_result, _ = _run(generic_row)
    breakout_result, _ = _run(breakout_row)
    assert generic_result["sl1"] != pytest.approx(breakout_result["sl1"])
    assert breakout_result["sl1"] == pytest.approx(72.5)   # daily_breakout: untouched


def test_major_breakout_also_gets_the_wider_cap():
    row = _row(direction="LONG", entry_orig=100.0, sl1_orig=97.5, trigger_px=50.0,
              strategy="momentum", signal_type="major_breakout")
    result, _ = _run(row)
    assert result["sl1"] == pytest.approx(72.5)   # same wider cap as daily_breakout, untouched


class _RejectingBroker(_FakeBroker):
    def stop_loss(self, coin, is_buy_side, sz, px):
        self.sl_calls.append((coin, is_buy_side, sz, px))
        return {"status": "ok", "response": {"data": {"statuses": [{"error": "Order would immediately trigger"}]}}}


@pytest.mark.parametrize("current_sz", [20.0, 12.0])   # full finalize, partial-fill widen
def test_rejected_new_stop_never_cancels_the_old_one(current_sz):
    # 2026-11-06 audit: a rejected SL comes back as a normal response, not an
    # exception -- the old stop (sl_oid 222) was cancelled anyway, leaving
    # the position with no stop at all.
    row = _row()
    live_executor._save_log(pd.DataFrame([row]))
    broker = _RejectingBroker()
    open_positions = {"FAKE": {"szi": current_sz}}
    log_df, finalized = live_executor.reconcile_tranches(broker, open_positions=open_positions,
                                                         open_orders=[], live=True)
    assert broker.sl_calls
    assert ("FAKE", 222) not in broker.cancel_calls
    assert finalized == []
    out = log_df.iloc[0]
    assert out["status"] == "SL_ONLY" and int(out["sl_oid"]) == 222
