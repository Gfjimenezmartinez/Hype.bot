"""2026-11-27: non-converged GARCH fits are not trusted; the trade log's text
columns accept strings even when read_csv typed them float (pandas 3 safety)."""
import importlib
import types
import warnings

import numpy as np
import pandas as pd
import pytest

vbo = importlib.import_module("65_vol_breakout")
planner = importlib.import_module("17_trade_planner")
live_executor = importlib.import_module("30_live_executor")


class _FakeModel:
    def __init__(self, flag):
        self.flag = flag

    def fit(self, **k):
        var = pd.DataFrame([[4.0]])
        return types.SimpleNamespace(
            convergence_flag=self.flag, conditional_volatility=np.full(800, 2.0),
            forecast=lambda **kk: types.SimpleNamespace(variance=var))


def _patch_arch(monkeypatch, flag):
    import arch
    monkeypatch.setattr(arch, "arch_model", lambda *a, **k: _FakeModel(flag))


def test_vol_breakout_rejects_non_converged_fit(monkeypatch):
    r = np.random.default_rng(0).normal(0, 0.01, 1000)
    _patch_arch(monkeypatch, 0)
    fc, pct = vbo.garch_squeeze(r)
    assert fc == pytest.approx(0.02)
    _patch_arch(monkeypatch, 8)
    with pytest.raises(ValueError):
        vbo.garch_squeeze(r)


def test_planner_vol_falls_back_on_non_converged_fit(monkeypatch):
    r = pd.Series(np.random.default_rng(1).normal(0, 0.03, 200))
    monkeypatch.setattr(planner, "arch_model", lambda *a, **k: _FakeModel(8), raising=False)
    monkeypatch.setattr(planner, "ARCH_AVAILABLE", True)
    v = planner.estimate_volatility(r)
    assert v["garch_vol"] is None and v["current_vol"] == pytest.approx(r.std())
    monkeypatch.setattr(planner, "arch_model", lambda *a, **k: _FakeModel(0), raising=False)
    assert planner.estimate_volatility(r)["garch_vol"] == pytest.approx(0.02)


def test_load_log_text_columns_take_strings(monkeypatch, tmp_path):
    path = tmp_path / "orders.csv"
    row = {c: np.nan for c in live_executor.LOG_COLS}
    row.update(timestamp="2026-11-27T00:00:00", coin="ETH", direction="LONG", entry_price=1.0)
    pd.DataFrame([row]).to_csv(path, index=False)          # status/detail/exit_time all empty
    monkeypatch.setattr(live_executor, "LOG_PATH", str(path))
    df = live_executor._load_log()
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        for col in ("status", "detail", "exit_time", "tranche2_status"):
            df.loc[0, col] = "text"
    assert df.loc[0, "exit_time"] == "text"
