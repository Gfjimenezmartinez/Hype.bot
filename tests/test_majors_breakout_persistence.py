"""
2026-11-12: BTC/ETH majors-breakout signals enter after 2 consecutive scans;
every other momentum signal still needs MOMENTUM_SIGNAL_PERSISTENCE_SCANS (3).
"""
import importlib

live_executor = importlib.import_module("30_live_executor")


def _scan(plans):
    return [p["ticker"] for p in live_executor._filter_by_signal_persistence(plans, open_positions={})]


def test_majors_breakout_enters_on_second_scan(tmp_path, monkeypatch):
    monkeypatch.setattr(live_executor, "SIGNAL_STREAK_STATE_PATH", str(tmp_path / "streak.json"))
    plan = {"ticker": "BTC", "direction": "SHORT", "signal_type": "major_breakout"}
    assert _scan([dict(plan)]) == []
    assert _scan([dict(plan)]) == ["BTC"]


def test_other_momentum_signals_still_need_three(tmp_path, monkeypatch):
    monkeypatch.setattr(live_executor, "SIGNAL_STREAK_STATE_PATH", str(tmp_path / "streak.json"))
    plan = {"ticker": "SOL", "direction": "SHORT", "signal_type": None}
    assert _scan([dict(plan)]) == []
    assert _scan([dict(plan)]) == []
    assert _scan([dict(plan)]) == ["SOL"]


def test_cascade_on_eth_still_needs_three(tmp_path, monkeypatch):
    monkeypatch.setattr(live_executor, "SIGNAL_STREAK_STATE_PATH", str(tmp_path / "streak.json"))
    plan = {"ticker": "ETH", "direction": "SHORT", "signal_type": "cascade_continuation"}
    assert _scan([dict(plan)]) == [] and _scan([dict(plan)]) == []
    assert _scan([dict(plan)]) == ["ETH"]


def test_broken_streak_restarts(tmp_path, monkeypatch):
    monkeypatch.setattr(live_executor, "SIGNAL_STREAK_STATE_PATH", str(tmp_path / "streak.json"))
    plan = {"ticker": "BTC", "direction": "SHORT", "signal_type": "major_breakout"}
    assert _scan([dict(plan)]) == []
    assert _scan([]) == []              # signal gone this scan
    assert _scan([dict(plan)]) == []    # counting from 1 again
