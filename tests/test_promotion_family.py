"""Promotion across the whole lab (added 2026-11-29): BH family gate and twin comparisons."""
import numpy as np
import pandas as pd

from firm import promotion as pr


def test_family_gate_turns_a_lucky_pass_into_unconfirmed():
    rng = np.random.default_rng(1)
    graded = {f"null{i}": ("NOT YET", "", float(t)) for i, t in enumerate(rng.normal(0, 1, 60))}
    graded["lucky"] = ("PROVEN", "", 1.9)          # passes alone (t > 1.65) ...
    graded["real"] = ("PROVEN", "", 5.0)
    graded["young"] = ("NOT YET", "", np.nan)      # no sample yet: still counts as a try
    out = pr.family_gate(graded)
    assert out["lucky"][0] == "UNCONFIRMED"         # ... but not against 63 tries
    assert out["real"][0] == "PROVEN"
    assert "of 63" in out["real"][1] and out["young"][0] == "NOT YET"


def test_twin_compare_needs_days_then_finds_the_better_rule():
    rng = np.random.default_rng(2)
    idx = pd.date_range("2026-01-01", periods=120, freq="D")
    parent = pd.Series(rng.normal(0, 0.01, 120), idx)
    new = parent + 0.004 + rng.normal(0, 0.005, 120)
    assert pr.twin_compare(new.iloc[:30], parent.iloc[:30])["verdict"] == "TOO EARLY"
    r = pr.twin_compare(new, parent)
    assert r["verdict"] == "NEW BETTER" and r["days"] == 120 and r["diff_bp"] > 30
    assert pr.twin_compare(parent + rng.normal(0, 0.005, 120), parent)["verdict"] == "NO DIFFERENCE"
    assert pr.twin_compare(None, parent)["verdict"] == "NO DATA"


def test_every_twin_parent_is_a_real_bot():
    import os
    for new, parent in pr.TWINS.items():
        assert os.path.exists(os.path.join(pr.ROOT, "bots", parent, "bot.py")), parent
