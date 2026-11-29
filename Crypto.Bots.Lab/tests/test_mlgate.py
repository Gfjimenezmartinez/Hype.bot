"""The frozen models used live by b50 (gate) and b51 (sizing) load and score any feature dict."""
import os

import numpy as np

from core import mlgate

LAB = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_gate_model_scores_and_has_threshold():
    art = mlgate.load(os.path.join(LAB, "bots", "b50_td_sequential_mlgate"))
    assert art["kind"] == "gate" and 0 < art["thr"] < 1
    assert not {"log_day_vlm", "side_funding_apy"} & set(art["features"])      # venue-dependent: dropped
    p = mlgate.proba(art, {"side": 1.0})                                       # missing features -> imputed
    assert 0 <= p <= 1


def test_size_model_predicts_finite_r():
    art = mlgate.load(os.path.join(LAB, "bots", "b51_spike_continuation_mlsize"))
    assert art["kind"] == "size" and art["mean_R"] > 0
    r = mlgate.predicted_r(art, {"side": 1.0, "vol_24h": 0.05, "extra_key_ignored": 3.0})
    assert np.isfinite(r)


def test_b59_b60_gate_models_load_and_score():
    for bot, design in (("b59_weekly_rsi_short_mlgate", "D"), ("b60_pullback_mlgate", "E")):
        art = mlgate.load(os.path.join(LAB, "bots", bot))
        assert art["kind"] == "gate" and art["design"] == design and 0 < art["thr"] < 1
        assert not {"log_day_vlm", "side_funding_apy"} & set(art["features"])
        assert 0 <= mlgate.proba(art, {"side": -1.0}) <= 1
