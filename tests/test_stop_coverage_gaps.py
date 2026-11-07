"""
Regression tests for the 2026-09-22 "manual add left unprotected" bug.

Two real, confirmed same-day losses, identical shape: a manual market add
grew a bot-tracked position well past what its own stop was ever sized for
(BCH: bot 0.45, manual add to 1.384, -$20.87; XRP: bot 20, manual add to
190, -$10.11). adopt_unprotected_positions()'s own `existing` check only
verifies SOME resting order exists for the coin -- both trades had a real
stop resting (for the bot's own original tranche) the whole time, so it
never fired.

check_stop_coverage_gaps() (30_live_executor.py) is a separate, narrower
check: alerts via send_alert() the moment resting reduce-only Stop Market
size for a coin falls short of its live position size, rate-limited so an
unchanged gap doesn't re-alert every cycle, and clears once resolved.
"""
import importlib

import pytest

live_executor = importlib.import_module("30_live_executor")
check_gaps = live_executor.check_stop_coverage_gaps


@pytest.fixture(autouse=True)
def _isolated_state(tmp_path, monkeypatch):
    monkeypatch.setattr(live_executor, "STOP_COVERAGE_ALERT_STATE_PATH", str(tmp_path / "state.json"))
    sent = []
    monkeypatch.setattr(live_executor, "send_alert", lambda msg: sent.append(msg))
    return sent


def _pos(coin, sz):
    return {coin: {"szi": -sz}}   # short -- sign shouldn't matter, check_stop_coverage_gaps uses abs()


def _stop(coin, sz):
    return {"coin": coin, "reduceOnly": True, "orderType": "Stop Market", "sz": sz}


def _tp(coin, sz):
    return {"coin": coin, "reduceOnly": True, "orderType": "Take Profit Market", "sz": sz}


def test_fully_covered_position_is_silent(_isolated_state):
    check_gaps(_pos("ETH", 1.0), [_stop("ETH", 1.0)])
    assert _isolated_state == []


def test_ui_position_stop_with_zero_size_covers_full_position(_isolated_state):
    # 2026-11-06 BTC: position-panel stop rests with sz 0 but closes everything.
    check_gaps(_pos("BTC", 0.11256), [{**_stop("BTC", "0.0"), "isPositionTpsl": True}])
    assert _isolated_state == []


def test_bch_shaped_gap_alerts(_isolated_state):
    """The actual incident: bot's own 0.45 stop, real position grew to
    1.384 via a manual add -- 0.934 (67%) uncovered."""
    check_gaps(_pos("BCH", 1.384), [_stop("BCH", 0.45)])
    assert len(_isolated_state) == 1
    assert "BCH" in _isolated_state[0]
    assert "0.934" in _isolated_state[0] or "0.934" in _isolated_state[0].replace(".0", "")


def test_xrp_shaped_gap_alerts(_isolated_state):
    """20 XRP bot stop, real position 190 -- 170 (89%) uncovered."""
    check_gaps(_pos("XRP", 190), [_stop("XRP", 20), _tp("XRP", 10), _tp("XRP", 10)])
    assert len(_isolated_state) == 1
    assert "XRP" in _isolated_state[0]
    assert "89%" in _isolated_state[0]


def test_no_stop_at_all_alerts(_isolated_state):
    """Zero resting stop for an open position -- the most severe case."""
    check_gaps(_pos("SOL", 5.0), [_tp("SOL", 5.0)])
    assert len(_isolated_state) == 1


def test_small_lot_size_rounding_gap_does_not_alert(_isolated_state):
    """A gap within STOP_COVERAGE_ALERT_TOLERANCE_PCT is rounding noise
    (broker.round_size floors to the coin's lot size), not a real gap."""
    check_gaps(_pos("BTC", 1.0), [_stop("BTC", 0.99)])
    assert _isolated_state == []


def test_unchanged_gap_does_not_re_alert_next_cycle(_isolated_state):
    """Same gap, same size, called again (simulating the next ~6min cycle)
    -- must not spam a second identical alert."""
    check_gaps(_pos("BCH", 1.384), [_stop("BCH", 0.45)])
    assert len(_isolated_state) == 1
    check_gaps(_pos("BCH", 1.384), [_stop("BCH", 0.45)])
    assert len(_isolated_state) == 1   # still just the one


def test_growing_gap_re_alerts(_isolated_state):
    """Position grows further while still uncovered -- must alert again,
    not stay silently suppressed by the first alert's state entry."""
    check_gaps(_pos("BCH", 0.5), [_stop("BCH", 0.45)])
    assert len(_isolated_state) == 1
    check_gaps(_pos("BCH", 1.384), [_stop("BCH", 0.45)])
    assert len(_isolated_state) == 2


def test_gap_resolving_then_recurring_alerts_fresh(_isolated_state):
    """Gap fixed (stop widened to cover it), then LATER a fresh gap opens
    on the same coin -- must alert again, not stay suppressed by the old
    now-cleared state entry."""
    check_gaps(_pos("BCH", 1.384), [_stop("BCH", 0.45)])
    assert len(_isolated_state) == 1
    check_gaps(_pos("BCH", 1.384), [_stop("BCH", 1.384)])   # widened -- resolved
    assert len(_isolated_state) == 1   # no new alert, and the resolve itself doesn't alert
    check_gaps(_pos("BCH", 2.0), [_stop("BCH", 1.384)])     # a NEW gap opens later
    assert len(_isolated_state) == 2


def test_position_closed_is_dropped_from_state(_isolated_state, monkeypatch):
    """A coin's state entry must not grow the file forever once the
    position (and its gap) is gone."""
    check_gaps(_pos("BCH", 1.384), [_stop("BCH", 0.45)])
    assert live_executor._load_stop_coverage_alert_state() == {"BCH:stop": pytest.approx(0.934)}
    check_gaps({}, [])   # BCH fully closed, no longer in open_positions
    assert live_executor._load_stop_coverage_alert_state() == {}


def test_non_reduce_only_orders_do_not_count_as_coverage(_isolated_state):
    """A fresh, non-reduce-only entry order resting on the same coin (a
    pending bracket for a NEW trade, say) must never be mistaken for
    protection on the CURRENT position."""
    check_gaps(_pos("JTO", 26), [{"coin": "JTO", "reduceOnly": False, "orderType": "Limit", "sz": 26}])
    assert len(_isolated_state) == 1


def test_take_profit_alone_does_not_count_as_stop_coverage(_isolated_state):
    """A TP is not a stop -- covers upside, not downside. A position with
    ONLY a full-size TP resting is still fully exposed to an adverse move."""
    check_gaps(_pos("ETH", 1.0), [_tp("ETH", 1.0)])
    assert len(_isolated_state) == 1


def test_live_false_never_sends_but_still_prints(_isolated_state, capsys):
    check_gaps(_pos("BCH", 1.384), [_stop("BCH", 0.45)], live=False)
    assert _isolated_state == []   # send_alert never called
    assert "BCH" in capsys.readouterr().out


def test_multiple_coins_alert_independently(_isolated_state):
    check_gaps(_pos("BCH", 1.384) | _pos("XRP", 190),
               [_stop("BCH", 0.45), _stop("XRP", 20)])
    assert len(_isolated_state) == 2
    coins_alerted = {msg.split()[1] for msg in _isolated_state}
    assert coins_alerted == {"BCH", "XRP"}
