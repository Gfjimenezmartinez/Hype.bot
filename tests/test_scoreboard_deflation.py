"""Scoreboard multiple-testing columns (added 2026-11-28): psr, dsr, fdr, verdict."""
import importlib.util
import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
spec = importlib.util.spec_from_file_location("scoreboard", os.path.join(ROOT, "scoreboard.py"))
sb = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sb)


def frame(series, vs=None):
    return pd.DataFrame({"bot": [f"b{i}" for i in range(len(series))], "_x": series,
                         "_kind": ["trade"] * len(series), "vs_random_R": vs or [0.1] * len(series)})


def test_noise_luck_and_edge():
    rng = np.random.default_rng(0)
    nulls = [rng.normal(0, 1, 60) for _ in range(28)]
    strong = rng.normal(0.6, 1, 200)                       # a real, large edge with plenty of trades
    tiny = np.array([0.3, 0.25, 0.28, 0.31])               # 4-for-4: perfect but meaningless
    df = sb.add_multiple_testing(frame(nulls + [strong, tiny]))
    assert df.at[28, "verdict"] == "EDGE" and df.at[28, "fdr"] == "yes"
    assert df.at[29, "verdict"] == "NOISE" and df.at[29, "fdr"] == ""
    assert set(df["verdict"][:28]) <= {"no edge", "LUCK?"}
    assert (df["dsr"][:28] <= df["psr"][:28] + 1e-9).all()  # deflating never helps


def test_edge_needs_to_beat_random():
    rng = np.random.default_rng(1)
    s = [rng.normal(0, 1, 60) for _ in range(10)] + [rng.normal(0.9, 1, 200)]
    df = sb.add_multiple_testing(frame(s, vs=[0.0] * 10 + [-0.2]))
    assert df.at[10, "verdict"] == "PROMISING"
