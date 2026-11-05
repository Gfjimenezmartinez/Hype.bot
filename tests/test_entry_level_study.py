import numpy as np
import pandas as pd

import entry_level_study as els


def _arr(*bars):
    hi, lo, cl = zip(*bars)
    return np.array(hi, float), np.array(lo, float), np.array(cl, float)


def test_market_short_hits_both_targets():
    # P0 = 100 (entry), SL 110, TP1 95, TP2 90
    hi, lo, cl = _arr((101, 96, 97), (97, 94, 95), (93, 89, 90))
    filled, R, pct, entry = els._simulate(hi, lo, cl, True, None, 100.0, 110.0, 95.0, 90.0, 12)
    assert filled and entry == 100.0
    gross = 0.5 * 5 + 0.5 * 10
    fees = els.TAKER * 100 + 0.5 * els.MAKER * 95 + 0.5 * els.MAKER * 90
    assert abs(R - (gross - fees) / 10) < 1e-12


def test_limit_short_fills_at_level_and_risk_shrinks():
    # limit at 104 fills on bar 1, then price falls through both targets
    hi, lo, cl = _arr((102, 99, 101), (104.5, 101, 103), (103, 89, 90))
    filled, R, _, entry = els._simulate(hi, lo, cl, True, 104.0, 100.0, 110.0, 95.0, 90.0, 12)
    assert filled and entry == 104.0
    gross = 0.5 * 9 + 0.5 * 14
    fees = els.MAKER * 104 + 0.5 * els.MAKER * 95 + 0.5 * els.MAKER * 90
    assert abs(R - (gross - fees) / 6) < 1e-12


def test_unfilled_limit_scores_zero_and_tp1_cancels_it():
    hi, lo, cl = _arr((101, 94, 95), (106, 95, 105))   # TP1 trades before the level does
    assert els._simulate(hi, lo, cl, True, 105.0, 100.0, 110.0, 95.0, 90.0, 12) == (False, 0.0, 0.0, els.np.nan) or \
        els._simulate(hi, lo, cl, True, 105.0, 100.0, 110.0, 95.0, 90.0, 12)[:3] == (False, 0.0, 0.0)


def test_fill_bar_can_stop_out_but_never_take_profit():
    hi, lo, cl = _arr((111, 80, 85),)                  # fills 104, same bar spans SL and both TPs
    filled, R, _, _ = els._simulate(hi, lo, cl, True, 104.0, 100.0, 110.0, 95.0, 90.0, 12)
    assert filled and R < -1.0                         # full stop + fees, worst case


def test_long_mirror():
    hi, lo, cl = _arr((101, 97.5, 99), (111, 98, 110))
    filled, R, _, entry = els._simulate(hi, lo, cl, False, 98.0, 100.0, 90.0, 105.0, 110.0, 12)
    assert filled and entry == 98.0 and R > 0


def test_levels_use_only_bars_closed_before_the_signal():
    idx = pd.date_range("2026-06-01", periods=24 * 120, freq="h")
    rng = np.random.default_rng(1)
    c = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, len(idx))))
    h = pd.DataFrame({"open": c, "high": c * 1.005, "low": c * 0.995, "close": c}, index=idx)
    t = idx[24 * 100] + pd.Timedelta(minutes=20)
    p0 = float(h.open[h.index >= t.ceil("h")].iloc[0])
    base = els._levels(h, t, p0, True, p0 * 1.2)
    spiked = h.copy()
    spiked.loc[spiked.index >= t.floor("h"), ["high", "close"]] *= 1.15   # the in-progress bar and everything after
    assert els._levels(spiked, t, p0, True, p0 * 1.2) == base


def test_level_past_80pct_of_stop_falls_back_to_market():
    idx = pd.date_range("2026-06-01", periods=24 * 40, freq="h")
    h = pd.DataFrame({"open": 100.0, "high": 100.5, "low": 99.5, "close": 100.0}, index=idx)
    h.iloc[-10:-5, h.columns.get_loc("high")] = 109.0                   # 24h-ago spike near the stop
    t = idx[-1] + pd.Timedelta(minutes=5)
    lv = els._levels(h, t, 100.0, True, 110.0)
    assert lv["high_24h"] is None and lv["atr_0.5"] is not None


def test_forward_test_only_reads_signals_after_its_start():
    sig = els._signals(els.FORWARD_START)
    assert sig.empty or (sig.ts >= pd.Timestamp(els.FORWARD_START)).all()
