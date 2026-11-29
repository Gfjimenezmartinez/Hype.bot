"""firm/alpha_book.py (added 2026-11-28): risk-budget CVaR LP, strategy return streams, daily booking."""
import json
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from firm import alpha_book as ab  # noqa: E402


def cvar(x, a=0.95):
    q = np.quantile(-x, a)
    return q + np.mean(np.maximum(-x - q, 0)) / (1 - a)


def test_lp_funds_positive_alpha_holds_cash_otherwise_and_respects_the_budget():
    rng = np.random.default_rng(0)
    H = np.c_[rng.normal(0.002, 0.01, 500), rng.normal(-0.001, 0.01, 500)]
    w, price, _ = ab.cvar_lp(H, H.mean(axis=0), cvar_cap=0.011)
    assert w[0] > 0 and w[1] == 0
    assert cvar(H @ w) <= 0.011 + 1e-3 and price > 0
    w0, _, _ = ab.cvar_lp(-np.abs(H), -np.abs(H).mean(axis=0))
    assert w0.sum() == 0                                        # nothing has alpha -> all cash


def test_lp_caps_each_bot():
    rng = np.random.default_rng(1)
    H = rng.normal(0.003, 0.001, (400, 3))                    # tiny risk: only the caps bind
    w, _, _ = ab.cvar_lp(H, H.mean(axis=0), w_bot=2.0, w_sum=5.0)
    assert (w <= 2.0 + 1e-6).all() and w.sum() <= 5.0 + 1e-6


def write_eq(path, days, vals):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    pd.DataFrame({"time": pd.date_range("2026-01-01 12:00", periods=days, freq="D"), "equity": vals}).to_csv(path, index=False)


def test_strategy_returns_prefers_shadow_and_cuts_a_halted_main_book(tmp_path):
    a = tmp_path / "bA"
    write_eq(str(a / "equity.csv"), 10, np.linspace(100, 90, 10))
    write_eq(str(a / "shadow" / "equity.csv"), 10, np.linspace(100, 110, 10))
    assert (ab.strategy_returns(str(a)) > 0).all()               # the shadow stream
    b = tmp_path / "bB"
    write_eq(str(b / "equity.csv"), 10, [100, 101, 102, 75, 75, 75, 75, 75, 75, 75])
    json.dump({"halted": "2026-01-04T00:02:00 equity 75 < 75% of peak 102"}, open(b / "state.json", "w"))
    r = ab.strategy_returns(str(b))
    assert r.index.max() <= pd.Timestamp("2026-01-05") and len(r) == 3   # flat days after the halt dropped


def test_book_days_is_idempotent(tmp_path, monkeypatch):
    monkeypatch.setattr(ab, "OUT", str(tmp_path))
    days = pd.date_range("2026-03-02", periods=5, freq="D")
    liv = pd.DataFrame({"bA": [0.01, -0.005, 0.0, 0.02, 0.01]}, index=days)
    monkeypatch.setattr(ab, "live_returns", lambda today: liv[liv.index <= today])
    monkeypatch.setattr(ab, "btc_returns", lambda: pd.Series(0.01, index=days))
    state = {"computed": "2026-03-01T00:00:00", "bots": ["bA"], "weights": [2.0], "beta": [0.5], "scale": 1.0}
    e1 = ab.book_days(state, days[-1])
    e2 = ab.book_days(state, days[-1])
    assert len(e1) == len(e2) == 5
    assert e1["alpha_ret"].iloc[0] == pytest.approx(2.0 * (0.01 - 0.5 * 0.01))


def test_promotion_grades_btc_exposure_as_beta_not_proven():
    from firm import promotion as pr
    rng = np.random.default_rng(2)
    r = pd.Series(rng.normal(0.4, 0.8, 120))
    base = pd.Series(rng.normal(0.0, 1.0, 120))
    assert pr.grade_trades(r, base, (0.01, 0.2))[0] == "BETA"        # profitable, but not after the hedge
    assert pr.grade_trades(r, base, (0.35, 3.0))[0] == "PROVEN"
    assert pr.grade_trades(r, base, (np.nan, np.nan))[0] == "BETA"   # no hedged evidence -> not proven


def test_venue_check_flags_negative_alpha_on_the_traded_venue(tmp_path, monkeypatch):
    run = tmp_path / "replay" / "runs" / "r1"
    hist = tmp_path / "replay" / "hist"
    hist.mkdir(parents=True)
    days = pd.date_range("2026-01-01", periods=120, freq="D")
    rng = np.random.default_rng(3)
    btc = pd.DataFrame({"c": 30_000 * np.cumprod(1 + rng.normal(0, 0.02, 120))}, index=days)
    btc.to_pickle(str(hist / "BTC_1d.pkl"))
    for bot, drift in (("bGood", 0.004), ("bBad", -0.004)):
        eq = 10_000 * np.cumprod(1 + rng.normal(drift, 0.005, 120))
        write_eq(str(run / bot / "shadow" / "equity.csv"), 120, eq)
    monkeypatch.setattr(ab, "HL_REPLAY", str(run))
    t = ab.venue_check(["bGood", "bBad", "bMissing"])
    assert t["bGood"] > 2 and t["bBad"] < -2 and "bMissing" not in t
