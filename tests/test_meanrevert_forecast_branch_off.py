"""
Meanrevert changes from meanrevert_param_study.py (2026-11-14): the mean-revert
regime's Kalman+MRAC forecast branch is off (fc_total_threshold=inf at the
live generate_plan() call) and the stale-thesis exit is 3 days.
"""
import importlib
import inspect

live_executor = importlib.import_module("30_live_executor")


def test_forecast_branch_off_by_default():
    assert live_executor.MEANREVERT_FORECAST_BRANCH is False


def test_live_plan_call_passes_infinite_threshold_when_off():
    src = inspect.getsource(live_executor)
    i = src.index("if not MEANREVERT_FORECAST_BRANCH:")
    block = src[i:i + 400]
    assert '"fc_total_threshold": float("inf")' in block
    # 2026-11-24: the call is now `plan = generate_plan(...)` followed by an
    # optional re-plan of actionable tickers; both use the same
    # ticker_plan_kwargs, so the inf threshold reaches every live plan call.
    assert "plan = generate_plan(" in block
    assert "**ticker_plan_kwargs" in block


def test_meanrevert_stale_exit_is_three_days():
    assert live_executor.MAX_ADVERSE_HOLD_DAYS_BY_STRATEGY["meanrevert"] == 3.0
    assert live_executor.MAX_ADVERSE_HOLD_DAYS_BY_STRATEGY["momentum"] == 1.5
