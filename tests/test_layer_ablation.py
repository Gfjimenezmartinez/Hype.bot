"""
layer_ablation_report.py's counterfactual sizing math + 30_live_executor's
lt_* trace flattening (2026-10-05, architecture review #1).
"""
import importlib

import pytest

ab = importlib.import_module("layer_ablation_report")
live_executor = importlib.import_module("30_live_executor")


def _row(**kw):
    base = {"strategy": "meanrevert", "direction": "LONG", "conviction": 0.6,
            "lt_conv_base": 0.5, "lt_ml_factor": 1.0, "lt_bayes_factor": 1.2,
            "lt_control_factor": 1.0, "lt_macro_factor": 1.0, "lt_conv_final": 0.6,
            "lt_hit_prob_factor": 1.1, "lt_kelly_mult": 1.0, "lt_llm_mult": 0.8, "lt_ob_mult": 1.0}
    base.update(kw)
    return base


def test_conviction_boost_clipped_at_one():
    assert ab._conviction(0.9, [1.3, 1.0]) == 1.0
    assert ab._conviction(0.9, [1.3, 0.5]) == pytest.approx(0.5)   # clip, then cut


def test_size_ratio_without_bayes_boost():
    f, cb, _ = ab.layer_factors(_row())
    # with bayes: conv 0.6 -> risk 1.1; without: conv 0.5 -> risk 1.0
    assert ab.size_ratio_without("bayes", f, cb) == pytest.approx(1.0 / 1.1)


def test_size_ratio_for_plain_multipliers():
    f, cb, _ = ab.layer_factors(_row())
    assert ab.size_ratio_without("llm_mult", f, cb) == pytest.approx(1.25)
    assert ab.size_ratio_without("hit_prob_factor", f, cb) == pytest.approx(1 / 1.1)
    assert ab.size_ratio_without("ml", f, cb) == pytest.approx(1.0)   # inactive layer


def test_missing_values_are_neutral():
    f, cb, _ = ab.layer_factors(_row(lt_llm_mult=None, lt_ob_mult=float("nan")))
    assert f["llm_mult"] == 1.0 and f["ob_mult"] == 1.0


def test_legacy_row_reconstructs_bayes_from_signal():
    legacy = {"strategy": "meanrevert", "direction": "SHORT", "conviction": 0.42,
              "bayes_signal": "LONG", "bayes_confidence": 0.5}
    f, cb, cf = ab.layer_factors(legacy)
    assert f["bayes_factor"] == pytest.approx(1 - ab.FIXED_W * 0.5)
    assert cb == pytest.approx(0.42 / f["bayes_factor"]) and cf == 0.42
    # neutralizing a cut layer makes the counterfactual BIGGER
    assert ab.size_ratio_without("bayes", f, cb) > 1.0


def test_layer_trace_cols_flatten_and_tolerate_missing():
    cols = live_executor._layer_trace_cols({"layer_trace": {"conv_base": 0.4, "ml_factor": 1.1}})
    assert cols["lt_conv_base"] == 0.4 and cols["lt_ml_factor"] == 1.1
    assert cols["lt_bayes_factor"] is None
    assert set(cols) == {f"lt_{k}" for k in live_executor.LAYER_TRACE_KEYS}
    assert all(v is None for v in live_executor._layer_trace_cols({}).values())
