import os
import sys

# Numbered scripts (17_trade_planner.py, 30_live_executor.py, ...) aren't
# valid `import` targets by name, but importlib.import_module works fine on
# them as long as the suite dir is on sys.path -- same pattern
# dashboard/_shared.py already relies on (import_module("17_trade_planner")).
SUITE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if SUITE_DIR not in sys.path:
    sys.path.insert(0, SUITE_DIR)

import pytest


@pytest.fixture(autouse=True)
def _no_real_llm_calls(monkeypatch):
    """Global safety net (2026-09-14, found via a real leak): 30_live_
    executor.py calls llm_advisor.get_llm_conviction_adjustment/
    get_llm_bear_case_check UNCONDITIONALLY whenever a candidate clears
    its own gates, and those functions only no-op on a MISSING API key --
    with a real ANTHROPIC_API_KEY already in .env (needed for actual live
    use), any test that exercises the full pipeline end-to-end (confirmed:
    tests/test_live_executor_momentum_only_cycle.py, via its ticker
    "FAKE" candidate) was silently making REAL Anthropic API calls and
    writing them into the REAL llm_advisor_usage_log.csv on every single
    suite run -- small real cost, plus log pollution that stayed
    invisible until 2026-09-14's verdict-logging change started writing
    the model's actual free-text reasoning into that file, and one row's
    em-dash corrupted the file's encoding (see llm_advisor.py's own
    _log_usage -- not opened with encoding="utf-8" -- also fixed the same
    day this was found). Blanking the key here makes every llm_advisor.*
    call fail open (its own documented, tested, "no API key" behavior)
    for the whole suite by default -- a test that specifically needs to
    exercise the "key present" path (see tests/test_llm_advisor.py) sets
    its own fake key locally in its own fixture, which still works: a
    test-local monkeypatch.setattr overrides this fixture's within the
    same test."""
    import llm_advisor
    monkeypatch.setattr(llm_advisor, "ANTHROPIC_API_KEY", "")


@pytest.fixture(autouse=True)
def _alt_strategy_shadow_isolated(monkeypatch, tmp_path):
    """2026-10-20: 30_live_executor.run_once() now calls the alt-strategy
    router every cycle. Without this, any end-to-end test would hit the
    real Hyperliquid API and append to the REAL shadow_alt_strategies_log.csv
    (same leak class as the 9/17 orderbook_imbalance_log pollution). Paths go
    to tmp and no scanner runs unless a test installs its own."""
    import importlib
    router = importlib.import_module("67_alt_strategy_router")
    monkeypatch.setattr(router, "LOG_PATH", str(tmp_path / "shadow_alt_strategies_log.csv"))
    monkeypatch.setattr(router, "STATE_PATH", str(tmp_path / "shadow_alt_strategies_state.json"))
    monkeypatch.setattr(router, "SCANNERS", ())
    import alt_executor
    monkeypatch.setattr(alt_executor, "_state_path", lambda profile: str(tmp_path / f"{profile}_alt_positions.json"))
    live_executor = importlib.import_module("30_live_executor")
    monkeypatch.setattr(live_executor, "ALERT_DEDUPE_PATH", str(tmp_path / "alert_dedupe_state.json"))
