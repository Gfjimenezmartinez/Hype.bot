"""
Unit tests for risk_guards.py -- previously covered only indirectly via
guard_backtest.py (an economic-effect replay, not a correctness test:
it assumes these functions behave correctly and measures downstream
effect). These tests check the guards' own logic directly: window math,
bot_entry-only scoping, fail-open behavior on malformed data, and the
Kelly shrinkage math (currently disabled live via KELLY_SHRINKAGE_
DISABLED, but the math itself is real, documented-working code the
module's own comment says may be re-enabled later -- kept correct here
even while dormant).
"""
import pandas as pd
import pytest

import risk_guards as rg


def _log_row(coin, strategy="meanrevert", origin="bot_entry", closed=True,
            exit_time=None, realized_pnl=None):
    return {"coin": coin, "strategy": strategy, "origin": origin, "closed": closed,
           "exit_time": exit_time, "realized_pnl": realized_pnl}


NOW = pd.Timestamp("2026-09-13T12:00:00")


# ============================================================
# _check_cooldown_guard
# ============================================================

def test_cooldown_empty_log_never_blocks():
    blocked, reason = rg._check_cooldown_guard("BTC", "meanrevert", pd.DataFrame(), as_of=NOW)
    assert blocked is False and reason == ""


def test_cooldown_blocks_within_window_after_a_bot_entry_exit():
    exit_time = (NOW - pd.Timedelta(minutes=90)).isoformat()   # 90min ago, cooldown=2h
    log_df = pd.DataFrame([_log_row("BTC", exit_time=exit_time)])
    blocked, reason = rg._check_cooldown_guard("BTC", "meanrevert", log_df, as_of=NOW)
    assert blocked is True
    assert "cooling off until" in reason


def test_cooldown_clears_after_the_window_elapses():
    exit_time = (NOW - pd.Timedelta(hours=3)).isoformat()   # 3h ago, past the 2h cooldown
    log_df = pd.DataFrame([_log_row("BTC", exit_time=exit_time)])
    blocked, reason = rg._check_cooldown_guard("BTC", "meanrevert", log_df, as_of=NOW)
    assert blocked is False


def test_cooldown_ignores_adopted_manual_exits():
    exit_time = (NOW - pd.Timedelta(minutes=5)).isoformat()
    log_df = pd.DataFrame([_log_row("BTC", origin="adopted", exit_time=exit_time)])
    blocked, reason = rg._check_cooldown_guard("BTC", "meanrevert", log_df, as_of=NOW)
    assert blocked is False, "manual/adopted exits must never influence the bot's own cooldown"


def test_cooldown_scoped_to_same_coin_only():
    exit_time = (NOW - pd.Timedelta(minutes=5)).isoformat()
    log_df = pd.DataFrame([_log_row("ETH", exit_time=exit_time)])   # different coin
    blocked, reason = rg._check_cooldown_guard("BTC", "meanrevert", log_df, as_of=NOW)
    assert blocked is False


def test_cooldown_applies_across_strategies_on_the_same_coin(monkeypatch):
    # 2026-10-05: a momentum exit on BTC must also cool down a meanrevert re-entry --
    # cross-strategy re-entries inside the old 1h window lost -$55 over 19 real trips.
    exit_time = (NOW - pd.Timedelta(minutes=5)).isoformat()
    log_df = pd.DataFrame([_log_row("BTC", strategy="momentum", exit_time=exit_time)])
    blocked, reason = rg._check_cooldown_guard("BTC", "meanrevert", log_df, as_of=NOW)
    assert blocked is True and "(momentum)" in reason
    monkeypatch.setattr(rg, "COOLDOWN_GUARD_ANY_STRATEGY", False)
    assert rg._check_cooldown_guard("BTC", "meanrevert", log_df, as_of=NOW)[0] is False


def test_cooldown_ignores_still_open_rows():
    log_df = pd.DataFrame([_log_row("BTC", closed=False, exit_time=None)])
    blocked, reason = rg._check_cooldown_guard("BTC", "meanrevert", log_df, as_of=NOW)
    assert blocked is False


def test_cooldown_missing_columns_fail_open():
    blocked, reason = rg._check_cooldown_guard("BTC", "meanrevert", pd.DataFrame({"foo": [1]}), as_of=NOW)
    assert blocked is False and reason == ""


def test_cooldown_malformed_exit_time_does_not_crash():
    log_df = pd.DataFrame([_log_row("BTC", exit_time="not-a-date")])
    blocked, reason = rg._check_cooldown_guard("BTC", "meanrevert", log_df, as_of=NOW)
    assert blocked is False   # coerced to NaT, filtered out, never raises


# ============================================================
# _check_loss_streak_guard
# ============================================================

def test_loss_streak_no_block_below_threshold():
    recent = (NOW - pd.Timedelta(hours=1)).isoformat()
    log_df = pd.DataFrame([_log_row("BTC", exit_time=recent, realized_pnl=-5.0)])   # only 1 loss, needs 2
    blocked, reason = rg._check_loss_streak_guard("BTC", "meanrevert", log_df, as_of=NOW)
    assert blocked is False


def test_loss_streak_blocks_at_threshold_within_cooldown():
    t1 = (NOW - pd.Timedelta(hours=2)).isoformat()
    t2 = (NOW - pd.Timedelta(hours=1)).isoformat()
    log_df = pd.DataFrame([
        _log_row("BTC", exit_time=t1, realized_pnl=-5.0),
        _log_row("BTC", exit_time=t2, realized_pnl=-3.0),
    ])
    blocked, reason = rg._check_loss_streak_guard("BTC", "meanrevert", log_df, as_of=NOW)
    assert blocked is True
    assert "losses on BTC" in reason


def test_loss_streak_clears_after_cooldown_hours_past_last_loss():
    t1 = (NOW - pd.Timedelta(hours=14)).isoformat()
    t2 = (NOW - pd.Timedelta(hours=13)).isoformat()   # last loss 13h ago, cooldown is 12h
    log_df = pd.DataFrame([
        _log_row("BTC", exit_time=t1, realized_pnl=-5.0),
        _log_row("BTC", exit_time=t2, realized_pnl=-3.0),
    ])
    blocked, reason = rg._check_loss_streak_guard("BTC", "meanrevert", log_df, as_of=NOW)
    assert blocked is False


def test_loss_streak_ignores_losses_outside_lookback_window():
    old = (NOW - pd.Timedelta(hours=30)).isoformat()   # older than 24h lookback
    recent = (NOW - pd.Timedelta(hours=1)).isoformat()
    log_df = pd.DataFrame([
        _log_row("BTC", exit_time=old, realized_pnl=-5.0),
        _log_row("BTC", exit_time=recent, realized_pnl=-3.0),
    ])
    blocked, reason = rg._check_loss_streak_guard("BTC", "meanrevert", log_df, as_of=NOW)
    assert blocked is False   # only 1 loss counts within the window


def test_loss_streak_wins_do_not_count():
    t1 = (NOW - pd.Timedelta(hours=2)).isoformat()
    t2 = (NOW - pd.Timedelta(hours=1)).isoformat()
    log_df = pd.DataFrame([
        _log_row("BTC", exit_time=t1, realized_pnl=5.0),    # win
        _log_row("BTC", exit_time=t2, realized_pnl=-3.0),   # loss
    ])
    blocked, reason = rg._check_loss_streak_guard("BTC", "meanrevert", log_df, as_of=NOW)
    assert blocked is False   # only 1 real loss


def test_loss_streak_ignores_adopted_manual_losses():
    t1 = (NOW - pd.Timedelta(hours=2)).isoformat()
    t2 = (NOW - pd.Timedelta(hours=1)).isoformat()
    log_df = pd.DataFrame([
        _log_row("BTC", origin="adopted", exit_time=t1, realized_pnl=-5.0),
        _log_row("BTC", origin="adopted", exit_time=t2, realized_pnl=-3.0),
    ])
    blocked, reason = rg._check_loss_streak_guard("BTC", "meanrevert", log_df, as_of=NOW)
    assert blocked is False


def test_loss_streak_missing_columns_fail_open():
    blocked, reason = rg._check_loss_streak_guard("BTC", "meanrevert", pd.DataFrame({"foo": [1]}), as_of=NOW)
    assert blocked is False and reason == ""


# ============================================================
# _kelly_size_multiplier
# ============================================================

def test_kelly_returns_1_when_shrinkage_disabled():
    # Real current live state (risk_guards.KELLY_SHRINKAGE_DISABLED == True,
    # per its own comment: three separate real-money checks all showed
    # Kelly-sized P&L worse than not sizing at all). Must be a true no-op
    # regardless of what the log contains.
    assert rg.KELLY_SHRINKAGE_DISABLED is True
    rows = [_log_row("BTC", closed=True, realized_pnl=p) for p in (10, -5, 8, -3, 12, -4, 9, -2, 11, -6)]
    log_df = pd.DataFrame(rows)
    assert rg._kelly_size_multiplier("BTC", "meanrevert", log_df) == 1.0


def test_kelly_math_when_enabled(monkeypatch):
    monkeypatch.setattr(rg, "KELLY_SHRINKAGE_DISABLED", False)
    # Strategy-wide pool: 10 trades, 60% win rate, avg win 10, avg loss 5 --
    # a real, clearly positive edge -- with NO coin-specific history for BTC,
    # so weight=0 and the blend is 100% pool stats.
    pool = [10.0, -5.0, 10.0, -5.0, 10.0, -5.0, 10.0, -5.0, 10.0, 10.0]  # 6 wins/4 losses
    log_df = pd.DataFrame([_log_row("ETH", closed=True, realized_pnl=p) for p in pool])
    mult = rg._kelly_size_multiplier("BTC", "meanrevert", log_df)
    win_rate, avg_win, avg_loss = 0.6, 10.0, 5.0
    rr = avg_win / avg_loss
    full_kelly = win_rate - (1 - win_rate) / rr
    expected = max(rg.KELLY_MIN_MULTIPLIER, min(rg.KELLY_MAX_MULTIPLIER,
                                                1.0 + rg.KELLY_FRACTION * full_kelly))
    assert mult == pytest.approx(expected)
    assert mult > 1.0   # a real positive edge should size UP, not down


def test_kelly_insufficient_pool_history_returns_1(monkeypatch):
    monkeypatch.setattr(rg, "KELLY_SHRINKAGE_DISABLED", False)
    rows = [_log_row("BTC", closed=True, realized_pnl=p) for p in (10, -5, 8)]   # only 3, need 10
    log_df = pd.DataFrame(rows)
    assert rg._kelly_size_multiplier("BTC", "meanrevert", log_df) == 1.0


def test_kelly_clamped_to_min_bound_on_a_bad_pool(monkeypatch):
    """
    NOTE on the UPPER clamp (KELLY_MAX_MULTIPLIER=1.5): full_kelly =
    win_rate - (1-win_rate)/rr is mathematically bounded above by
    win_rate itself (<=1, and strictly <1 since _win_rate_avg_win_loss
    requires at least one win AND one loss, so win_rate can never hit
    exactly 1.0) -- with KELLY_FRACTION=0.25, the multiplier's own
    ceiling is therefore ~1.25, structurally BELOW 1.5 for any real
    input. KELLY_MAX_MULTIPLIER=1.5 is inert as currently wired (never
    the tightest bound) -- not a bug (never produces a wrong result,
    just a ceiling that can't bind), worth knowing rather than assuming
    it's load-bearing. The MIN clamp (0.5), tested here, is genuinely
    reachable: a poor win-rate/reward-ratio pool pushes full_kelly
    sharply negative.
    """
    monkeypatch.setattr(rg, "KELLY_SHRINKAGE_DISABLED", False)
    pool = [1.0] * 1 + [-100.0] * 9   # 10% win rate, tiny win vs huge loss -> deeply negative edge
    log_df = pd.DataFrame([_log_row("BTC", closed=True, realized_pnl=p) for p in pool])
    mult = rg._kelly_size_multiplier("BTC", "meanrevert", log_df)
    assert mult == pytest.approx(rg.KELLY_MIN_MULTIPLIER)


def test_kelly_bot_entry_only_scoping(monkeypatch):
    monkeypatch.setattr(rg, "KELLY_SHRINKAGE_DISABLED", False)
    # Manual/adopted trades dominate the log with a great record -- must
    # be completely excluded from the pool (real user request: manual
    # sizing decisions must never influence the bot's own Kelly estimate).
    manual_rows = [_log_row("ETH", origin="adopted", closed=True, realized_pnl=p)
                   for p in [100.0] * 15]
    log_df = pd.DataFrame(manual_rows)   # no bot_entry rows at all
    assert rg._kelly_size_multiplier("BTC", "meanrevert", log_df) == 1.0


def test_kelly_all_win_pool_has_no_avg_loss_returns_1(monkeypatch):
    monkeypatch.setattr(rg, "KELLY_SHRINKAGE_DISABLED", False)
    log_df = pd.DataFrame([_log_row("BTC", closed=True, realized_pnl=p) for p in [5.0] * 12])
    assert rg._kelly_size_multiplier("BTC", "meanrevert", log_df) == 1.0


def test_kelly_malformed_data_fails_open(monkeypatch):
    monkeypatch.setattr(rg, "KELLY_SHRINKAGE_DISABLED", False)
    assert rg._kelly_size_multiplier("BTC", "meanrevert", pd.DataFrame({"foo": [1]})) == 1.0
