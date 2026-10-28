"""OI snapshot logging for the short-squeeze study (2026-10-27)."""
import importlib
import os
from types import SimpleNamespace

import pandas as pd

live_executor = importlib.import_module("30_live_executor")


def _broker(calls, boom=False):
    def meta_and_asset_ctxs():
        calls.append(1)
        if boom:
            raise RuntimeError("api down")
        return ({"universe": [{"name": "BTC"}, {"name": "OLD", "isDelisted": True}, {"name": "BCH"}]},
                [{"openInterest": "100", "funding": "0.0000125", "markPx": "80000", "dayNtlVlm": "1e9"},
                 {"openInterest": "0", "funding": "0", "markPx": "1", "dayNtlVlm": "0"},
                 {"openInterest": "50", "funding": "-0.0001", "markPx": "295", "dayNtlVlm": "2e7"}])
    return SimpleNamespace(info=SimpleNamespace(meta_and_asset_ctxs=meta_and_asset_ctxs))


def test_writes_one_row_per_live_perp_and_skips_delisted():
    live_executor._log_oi_snapshot(_broker([]))
    df = pd.read_csv(live_executor.OI_SNAPSHOT_LOG_PATH)
    assert list(df.coin) == ["BTC", "BCH"]
    assert df.loc[df.coin == "BCH", "funding"].iloc[0] == -0.0001


def test_throttled_within_interval():
    calls = []
    live_executor._log_oi_snapshot(_broker(calls))
    live_executor._log_oi_snapshot(_broker(calls))
    assert calls == [1]
    assert len(pd.read_csv(live_executor.OI_SNAPSHOT_LOG_PATH)) == 2


def test_logs_again_after_interval():
    calls = []
    live_executor._log_oi_snapshot(_broker(calls))
    old = os.path.getmtime(live_executor.OI_SNAPSHOT_LOG_PATH) - (live_executor.OI_SNAPSHOT_INTERVAL_MINUTES + 1) * 60
    os.utime(live_executor.OI_SNAPSHOT_LOG_PATH, (old, old))
    live_executor._log_oi_snapshot(_broker(calls))
    assert calls == [1, 1]
    assert len(pd.read_csv(live_executor.OI_SNAPSHOT_LOG_PATH)) == 4


def test_api_failure_never_raises():
    live_executor._log_oi_snapshot(_broker([], boom=True))
    assert not os.path.exists(live_executor.OI_SNAPSHOT_LOG_PATH)
