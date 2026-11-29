"""b72 (added 2026-11-29): FOMC first-move follow on BTC/ETH."""
import os

import numpy as np
import pandas as pd
import pytest

from test_strategies import load

HIST = os.path.join(os.path.expanduser("~"), ".cryptobotslab", "replay_bn", "hist")


def test_decision_times_are_2pm_new_york_in_utc():
    m = load("b72_fomc_follow")
    t = m.decision_times()
    assert pd.Timestamp("2026-12-09 19:00") in t            # EST: 14:00 NY = 19:00 UTC
    assert pd.Timestamp("2027-06-09 18:00") in t            # EDT: 14:00 NY = 18:00 UTC
    assert all(x.hour in (18, 19) for x in t)


def test_follow_side_and_rule_returns():
    m = load("b72_fomc_follow")
    A = pd.Timestamp("2026-12-09 19:00")
    idx = pd.date_range(A - pd.Timedelta(hours=24), A + pd.Timedelta(hours=27), freq="h")
    o = pd.Series(100.0, idx)
    o[A + pd.Timedelta(hours=2):] = 102.0                    # +2% first move
    o[A + pd.Timedelta(hours=8):] = 103.0
    h1 = pd.DataFrame({"o": o, "h": o, "l": o, "c": o})
    r = m.rule_returns(h1, A)
    assert m.first_move_side(100.0, 102.0) == 1 and m.first_move_side(100, 99) == -1
    assert r["FOLLOW6"] == pytest.approx(103 / 102 - 1) and r["PRE"] == 0.0


@pytest.mark.skipif(not os.path.exists(os.path.join(HIST, "BTC_1h.pkl")), reason="no replay history")
def test_bot_rule_matches_the_study_on_real_meetings():
    import importlib.util
    m = load("b72_fomc_follow")
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    spec = importlib.util.spec_from_file_location("mes", os.path.join(root, "research", "macro", "macro_events_study.py"))
    S = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(S)
    e = S.events()
    A = pd.DatetimeIndex(e.loc[e.kind == "FOMC", "A"])[:12]
    study = S.rule_returns(S.prices(), A)
    btc = pd.read_pickle(os.path.join(HIST, "BTC_1h.pkl"))
    for a in A:
        r = m.rule_returns(btc, a)
        assert r["FOLLOW6"] - S.COST == pytest.approx(study.loc[a, "FOLLOW6_BTC"], abs=1e-9)
    assert np.isfinite(study["FOLLOW6"]).all()
