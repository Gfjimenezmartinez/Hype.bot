"""Regression test (2026-11-24): the ML model must get its Bayesian features no
matter which module is imported first.

The live executor imports 17_trade_planner first. 17 -> 25 -> 24 -> 23 used to
grab 17's bayes_posterior while 17 was still half-loaded, so inside the live bot
bayes_p_up/bayes_confidence were all-NaN, add_features() dropped every row and
the ML model never trained (FLAT, model_used=None, on every live call).
Runs each import order in a fresh interpreter, since import order is
process-global state.
"""
import os
import subprocess
import sys

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

PROBE = r"""
import sys, io, contextlib, importlib
sys.argv = ["x"]
first = sys.argv_first = {first!r}
with contextlib.redirect_stdout(io.StringIO()):
    importlib.import_module(first)
    r23 = importlib.import_module("23_ml_alpha_model")
fn = r23._resolve_bayes_posterior()
print("RESOLVED" if callable(fn) else "MISSING")
"""


@pytest.mark.parametrize("first", ["17_trade_planner", "25_ml_forecast_signal", "23_ml_alpha_model"])
def test_bayes_posterior_resolves_regardless_of_import_order(first):
    out = subprocess.run([sys.executable, "-W", "ignore", "-c", PROBE.format(first=first)],
                         cwd=REPO, capture_output=True, text=True, timeout=600)
    assert "RESOLVED" in out.stdout, (out.stdout[-2000:], out.stderr[-2000:])
