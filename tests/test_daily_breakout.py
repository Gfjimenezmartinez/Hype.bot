"""
Tests for majors_breakout.py's scan_daily_breakout() / _compute_daily_
breakout() -- 2026-09-22, the same self-referential z-score idea as the
existing BTC/ETH-only 2h signal, generalized to the full scanned universe
with a DAILY window instead. See majors_breakout.py's own module docstring
("scan_daily_breakout()" section) for the real incident this closes: a
broad alt rally (BCH +30%, NIL +26%, MINA +23%, UNI +19%, TIA +16%, ZRO
+20%, PENGU +15%, ...) that the cross-sectional screener almost entirely
missed and that the EXISTING 2h breakout signal also would not have caught
(replayed live: closest was UNI at z=1.83, below the 2.5 floor) -- but a
daily-window version of the exact same z-score DOES catch it (BCH z=6.45,
MINA z=4.15, TIA z=3.91, ZRO z=3.42, NIL z=2.68, UNI z=2.55, PENGU z=2.96,
all real numbers from that day, reproduced here as fixed synthetic series
rather than replayed live).

No live network -- fetch_intraday_parallel is monkeypatched throughout.
"""
import importlib

import numpy as np
import pandas as pd
import pytest

mb = importlib.import_module("majors_breakout")


def _daily_df(n_history=90, daily_return=0.0, vol_multiple=1.0, seed=0, forming_return=0.0):
    """n_history+2 daily bars: n_history quiet bars (tiny, fixed noise) +
    one bar with `daily_return`/`vol_multiple` (the "closed" bar this
    function should judge) + one final still-forming bar (`forming_return`,
    excluded by _compute_daily_breakout -- should never affect the result)."""
    rng = np.random.RandomState(seed)
    quiet_returns = rng.normal(0, 0.01, n_history)   # ~1% daily noise, boring history
    returns = np.concatenate([quiet_returns, [daily_return, forming_return]])
    closes = 100.0 * np.cumprod(1 + returns)
    closes = np.concatenate([[100.0], closes])   # seed price before the first return
    vol = np.full(len(closes), 1_000_000.0)
    vol[-2] *= vol_multiple   # the "closed" bar's own volume
    idx = pd.date_range("2026-01-01", periods=len(closes), freq="1D")
    return pd.DataFrame({"close": closes, "volume": vol}, index=idx)


# ============================================================
# _compute_daily_breakout -- pure numeric correctness
# ============================================================

def test_real_incident_bch_clears_as_long():
    """BCH's real shape that day: +30% closed bar, well volume-confirmed."""
    df = _daily_df(daily_return=0.29, vol_multiple=4.2, forming_return=-0.005)
    sig = mb._compute_daily_breakout("BCH", df)
    assert sig is not None
    assert sig["direction"] == "LONG"
    assert sig["breakout_zscore"] >= mb.DAILY_BREAKOUT_ZSCORE_MIN
    assert sig["breakout_vol_z"] >= mb.DAILY_BREAKOUT_VOLZ_MIN
    assert sig["signal_type"] == "daily_breakout"
    assert sig["sl1"] < sig["entry"] < sig["tp1"]


def test_real_incident_met_fails_volume_confirmation():
    """MET's real shape that day: a genuine z-clearing move (z~2.4) but
    vol_z of only ~0.1 -- must NOT fire despite the price move alone
    clearing the z floor. This is the exact case that confirms the
    volume gate does real work, not just the price gate."""
    df = _daily_df(daily_return=0.16, vol_multiple=1.0)   # price move alone would clear z, flat volume
    sig = mb._compute_daily_breakout("MET", df)
    assert sig is None


def test_small_move_does_not_clear_zscore_floor():
    df = _daily_df(daily_return=0.008, vol_multiple=1.2)   # inside the ~1% daily noise band
    sig = mb._compute_daily_breakout("QUIET", df)
    assert sig is None


def test_negative_return_fires_as_short():
    df = _daily_df(daily_return=-0.25, vol_multiple=3.0)
    sig = mb._compute_daily_breakout("DUMP", df)
    assert sig is not None
    assert sig["direction"] == "SHORT"
    assert sig["breakout_zscore"] < 0
    assert sig["tp1"] < sig["entry"] < sig["sl1"]


def test_still_forming_bar_is_excluded_from_the_judged_return():
    """The move is on the SECOND-to-last bar; a huge move on the LAST
    (still-forming) bar must be ignored entirely -- confirms iloc[-2]/
    iloc[-1] handling, the exact bug the analysis session caught in its
    own first draft of this same idea."""
    df = _daily_df(daily_return=0.29, vol_multiple=4.2, forming_return=0.50)   # huge forming-bar move
    sig = mb._compute_daily_breakout("BCH", df)
    assert sig is not None
    # If the still-forming bar leaked in, this would either fail to fire
    # (wrong pair compared) or report a wildly different z/return than the
    # closed-bar-only case above.
    df_noforming = _daily_df(daily_return=0.29, vol_multiple=4.2, forming_return=0.0)
    sig_noforming = mb._compute_daily_breakout("BCH", df_noforming)
    assert sig["breakout_zscore"] == pytest.approx(sig_noforming["breakout_zscore"], rel=0.05)


def test_insufficient_history_returns_none():
    df = _daily_df(n_history=10, daily_return=0.29, vol_multiple=4.0)
    assert mb._compute_daily_breakout("NEW", df) is None


def test_degenerate_zero_variance_history_returns_none():
    """All-identical historical closes -> std=0 -> factor_library.zscore
    returns None -- must not raise (ZeroDivisionError) or fabricate a
    z-score."""
    closes = [100.0] * 92 + [130.0, 130.0]
    vol = [1_000_000.0] * 94
    idx = pd.date_range("2026-01-01", periods=94, freq="1D")
    df = pd.DataFrame({"close": closes, "volume": vol}, index=idx)
    assert mb._compute_daily_breakout("FLAT", df) is None


def test_entry_price_is_the_live_last_bar_not_the_closed_bar():
    """Entry should reflect where the market IS now (the still-forming
    bar's close), not the bar whose return triggered the signal."""
    df = _daily_df(daily_return=0.29, vol_multiple=4.2, forming_return=0.10)
    sig = mb._compute_daily_breakout("BCH", df)
    assert sig["entry"] == pytest.approx(float(df["close"].iloc[-1]))
    assert sig["entry"] != pytest.approx(float(df["close"].iloc[-2]))


# ============================================================
# scan_daily_breakout -- orchestration
# ============================================================

def test_scan_daily_breakout_uses_1d_interval_and_cache(monkeypatch):
    calls = {}

    def fake_fetch(tickers, interval, limit, use_cache, verbose):
        calls.update(tickers=tickers, interval=interval, limit=limit, use_cache=use_cache)
        return {}

    monkeypatch.setattr(mb, "fetch_intraday_parallel", fake_fetch)
    mb.scan_daily_breakout({"BCH": "BCH/USDC:USDC"})
    assert calls["interval"] == "1d"
    assert calls["use_cache"] is True   # daily bars are cheap to cache -- see the function's own docstring
    assert calls["limit"] == mb.DAILY_BREAKOUT_HISTORY_BARS
    assert calls["tickers"] == {"BCH": "BCH/USDC:USDC"}


def test_scan_daily_breakout_filters_to_only_qualifying_candidates(monkeypatch):
    fake_data = {
        "BCH": _daily_df(daily_return=0.29, vol_multiple=4.2),    # qualifies
        "QUIET": _daily_df(daily_return=0.005, vol_multiple=1.0),  # too small -- filtered
        "MET": _daily_df(daily_return=0.16, vol_multiple=1.0),     # z clears, volume doesn't -- filtered
    }
    monkeypatch.setattr(mb, "fetch_intraday_parallel",
                        lambda tickers, interval, limit, use_cache, verbose: fake_data)
    plans = mb.scan_daily_breakout({k: f"{k}/USDC:USDC" for k in fake_data})
    assert {p["ticker"] for p in plans} == {"BCH"}


def test_scan_daily_breakout_empty_universe_returns_empty(monkeypatch):
    monkeypatch.setattr(mb, "fetch_intraday_parallel",
                        lambda tickers, interval, limit, use_cache, verbose: {})
    assert mb.scan_daily_breakout({}) == []


# ============================================================
# DAILY_BREAKOUT_MIN_KEPT -- breakout already given back (2026-10-22 ALT)
# ============================================================

def test_real_incident_alt_fully_given_back_does_not_fire():
    """ALT 10/21 closed +29% (0.0100 -> 0.0130, vol 3.6x); on 10/22 it fell
    to ~0.0083, below the breakout's own base. The bot bought it three times
    on 10/22 off the stale 10/21 bar."""
    df = _daily_df(daily_return=0.29, vol_multiple=3.6, forming_return=-0.36)
    assert mb._compute_daily_breakout("ALT", df) is None


@pytest.mark.parametrize("forming_return,fires", [
    (-0.05, True),    # 0.29 move, ~76% still kept
    (-0.10, True),    # ~56% kept -- above the 50% floor
    (-0.14, False),   # ~42% kept -- most of it gone
])
def test_long_breakout_partial_giveback(forming_return, fires):
    df = _daily_df(daily_return=0.29, vol_multiple=4.2, forming_return=forming_return)
    assert (mb._compute_daily_breakout("BCH", df) is not None) is fires


def test_short_breakdown_fully_reversed_does_not_fire():
    df = _daily_df(daily_return=-0.25, vol_multiple=3.0, forming_return=0.40)   # back above the base
    assert mb._compute_daily_breakout("DUMP", df) is None
    df = _daily_df(daily_return=-0.25, vol_multiple=3.0, forming_return=0.05)   # most of the drop held
    assert mb._compute_daily_breakout("DUMP", df)["direction"] == "SHORT"


# ============================================================
# 2026-11-09: long breakout bars that closed off their highs are skipped
# ============================================================

def _with_bar_range(df, high_mult, low_mult):
    df = df.copy()
    df["high"] = df["close"] * 1.001
    df["low"] = df["close"] * 0.999
    c = df["close"].iloc[-2]
    df.iloc[-2, df.columns.get_loc("high")] = c * high_mult
    df.iloc[-2, df.columns.get_loc("low")] = c * low_mult
    return df


def test_long_breakout_closing_near_its_high_still_fires():
    df = _with_bar_range(_daily_df(daily_return=0.15, vol_multiple=3.0), 1.01, 0.88)
    sig = mb._compute_daily_breakout("UP", df)
    assert sig is not None and sig["direction"] == "LONG"


def test_long_breakout_closing_mid_range_is_skipped():
    # NXPC 11/9 shape: closed at ~50% of the day's range
    df = _with_bar_range(_daily_df(daily_return=0.15, vol_multiple=3.0), 1.04, 0.96)
    assert mb._compute_daily_breakout("WICK", df) is None


def test_long_breakout_giving_back_more_than_5pct_is_skipped():
    # close location 0.75 passes, but the close is 6% under the high
    df = _with_bar_range(_daily_df(daily_return=0.15, vol_multiple=3.0), 1.06, 0.82)
    assert mb._compute_daily_breakout("FADE", df) is None


def test_short_breakout_is_not_filtered_by_close_location():
    df = _with_bar_range(_daily_df(daily_return=-0.15, vol_multiple=3.0), 1.04, 0.96)
    sig = mb._compute_daily_breakout("DOWN", df)
    assert sig is not None and sig["direction"] == "SHORT"
