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
def _no_live_candle_guards(monkeypatch):
    """2026-11-21: entry_guards' squeeze and chop checks fetch live 1h candles.
    Left live, end-to-end tests pass or fail with the real market (first seen:
    a real BTC spike at 13:00 UTC blocked test_momentum_tranche_averaging's
    BTC short). Stubbed to pass here; tests/test_entry_guards.py exercises
    the real logic on fixed data."""
    import entry_guards
    monkeypatch.setattr(entry_guards, "recent_spike", lambda *a, **k: None)
    monkeypatch.setattr(entry_guards, "check_chop_er", lambda *a, **k: (False, ""))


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
    # 2026-11-13: manage() appends completed trades to the trade ledger, which
    # reads the real order log and the real account's fills. Ledger to tmp, no account lookup.
    import alt_pnl_report

    def _no_account(profile):
        raise RuntimeError("no account lookups in tests")
    monkeypatch.setattr(alt_pnl_report, "_ledger_path", lambda profile: str(tmp_path / f"{profile}_trades_log.csv"))
    monkeypatch.setattr(alt_pnl_report, "_orders_log_path", lambda profile: str(tmp_path / f"{profile}_orders_log.csv"))
    monkeypatch.setattr(alt_pnl_report, "_entry_stops_path", lambda profile: str(tmp_path / f"{profile}_entry_stops.csv"))
    monkeypatch.setattr(alt_pnl_report, "_address", _no_account)
    live_executor = importlib.import_module("30_live_executor")
    monkeypatch.setattr(live_executor, "ALERT_DEDUPE_PATH", str(tmp_path / "alert_dedupe_state.json"))


@pytest.fixture(autouse=True)
def _token_unlocks_isolated(monkeypatch, tmp_path):
    """2026-10-22: entries call token_unlocks.refresh_in_background_if_stale(),
    which would otherwise start a real network refresh that overwrites the
    REAL token_unlock_calendar.csv. Paths go to tmp and the refresh is a no-op
    unless a test installs its own."""
    import token_unlocks
    monkeypatch.setattr(token_unlocks, "CALENDAR_PATH", str(tmp_path / "token_unlock_calendar.csv"))
    monkeypatch.setattr(token_unlocks, "PROTOCOL_MAP_PATH", str(tmp_path / "token_unlock_protocol_map.json"))
    monkeypatch.setattr(token_unlocks, "refresh_in_background_if_stale", lambda *a, **k: False)


@pytest.fixture(autouse=True)
def _key_levels_isolated(monkeypatch, tmp_path):
    """2026-11-08: the executor's per-cycle key-level check writes state/log
    files, fetches daily bars and can spawn the weekly research refresh
    (which rewrites the REAL key_levels.json). All paths go to tmp, no fetch,
    no spawn, unless a test installs its own."""
    import key_levels
    for name in ("LEVELS_PATH", "STATE_PATH", "LOG_PATH", "REPORT_PATH"):
        monkeypatch.setattr(key_levels, name, str(tmp_path / os.path.basename(getattr(key_levels, name))))
    monkeypatch.setattr(key_levels, "maybe_spawn_weekly_refresh", lambda *a, **k: False)
    monkeypatch.setattr(key_levels, "fetch_daily_closes", lambda *a, **k: None)


# Read-only config, not something the bot writes -- tests may rely on its contents.
_LIVE_EXECUTOR_PATHS_KEPT_REAL = {"ALERTS_CONFIG_PATH"}


@pytest.fixture(autouse=True)
def _live_executor_files_isolated(monkeypatch, tmp_path):
    """2026-10-20: FAKE rows found in the REAL shadow_allocator_log.csv (8)
    and shadow_efficiency_ratio_log.csv (56), one batch per suite run --
    same leak class as 9/17's orderbook_imbalance_log. Naming paths one at a
    time kept missing each newly added log, so redirect EVERY module-level
    *_PATH constant in 30_live_executor that points at a .csv/.json inside
    the suite dir. A test that sets its own path still overrides this."""
    import importlib
    live_executor = importlib.import_module("30_live_executor")
    suite_dir = os.path.normcase(os.path.abspath(live_executor.SUITE_DIR))
    for name, value in list(vars(live_executor).items()):
        if (not name.isupper() or not name.endswith("_PATH") or not isinstance(value, str)
                or name in _LIVE_EXECUTOR_PATHS_KEPT_REAL):
            continue
        if (os.path.normcase(os.path.dirname(os.path.abspath(value))) == suite_dir
                and value.lower().endswith((".csv", ".json"))):
            monkeypatch.setattr(live_executor, name, str(tmp_path / os.path.basename(value)))


@pytest.fixture(autouse=True)
def _meanrevert_trend_filter_off(monkeypatch):
    """2026-11-12: the meanrevert 4h trend filter fetches real 1h candles.
    Off by default so existing entry-path tests stay offline and unaffected;
    tests/test_meanrevert_trend_filter.py turns it back on with fake bars."""
    import importlib
    live_executor = importlib.import_module("30_live_executor")
    monkeypatch.setattr(live_executor, "MEANREVERT_TREND_FILTER", False)
    monkeypatch.setattr(live_executor, "_TREND_CACHE", {})


@pytest.fixture(autouse=True)
def _trade_context_no_fetch(monkeypatch):
    """2026-11-14: every live entry logs trade_context.entry_context(), which
    fetches daily bars. No market data in tests unless a test passes its own
    `df` or patches _daily_bars itself."""
    import trade_context
    monkeypatch.setattr(trade_context, "_daily_bars", lambda *a, **k: None)
