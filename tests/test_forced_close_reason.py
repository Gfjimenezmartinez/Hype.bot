"""Every forced close records WHY in the log's detail column (2026-10-07)."""
import importlib

import pandas as pd

live_executor = importlib.import_module("30_live_executor")


class _Broker:
    def get_fills_since(self, coin, since_ms):
        return []


def test_reason_written_to_detail():
    log_df = pd.DataFrame([{"timestamp": "2026-10-07T17:23:13", "coin": "GRIFFAIN", "detail": "x"}])
    out = live_executor._finalize_forced_close(log_df, 0, _Broker(), "GRIFFAIN", reason="stale-thesis time-stop")
    assert out.loc[0, "detail"] == "force-closed: stale-thesis time-stop"


def test_no_reason_leaves_detail_alone():
    log_df = pd.DataFrame([{"timestamp": "2026-10-07T17:23:13", "coin": "GRIFFAIN", "detail": "x"}])
    out = live_executor._finalize_forced_close(log_df, 0, _Broker(), "GRIFFAIN")
    assert out.loc[0, "detail"] == "x"
