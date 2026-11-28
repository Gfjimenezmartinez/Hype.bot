"""Replay engine (research/replay): no look-ahead, as-of funding/volume, and an end-to-end bot run."""
import json
import os
import sys

import numpy as np
import pandas as pd
import pytest

LAB = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(LAB, "research", "replay"))
import engine  # noqa: E402

H = 3_600_000


def _bars(start, n, freq, seed):
    rng = np.random.default_rng(seed)
    c = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    o = np.r_[100, c[:-1]]
    hi, lo = np.maximum(o, c) * 1.003, np.minimum(o, c) * 0.997
    idx = pd.date_range(start, periods=n, freq=freq)
    return pd.DataFrame({"o": o, "h": hi, "l": lo, "c": c, "v": np.full(n, 10.0)}, index=idx)


@pytest.fixture
def hist_dir(tmp_path):
    d = tmp_path / "hist"
    d.mkdir()
    for i, coin in enumerate(("BTC", "ETH")):
        _bars("2026-08-01", 80 * 24, "1h", i).to_pickle(d / f"{coin}_1h.pkl")
        _bars("2026-10-01", 20 * 96, "15min", i + 10).to_pickle(d / f"{coin}_15m.pkl")
        _bars("2025-08-01", 445, "1D", i + 20).to_pickle(d / f"{coin}_1d.pkl")
        t0 = int(pd.Timestamp("2026-08-01").value // 1_000_000)
        pd.DataFrame({"t_ms": [t0 + k * H for k in range(80 * 24)], "rate": [1e-5 * (k % 7) for k in range(80 * 24)],
                      "premium": 0.0}).to_pickle(d / f"{coin}_funding.pkl")
    (d / "universe.json").write_text(json.dumps({"coins": ["BTC", "ETH"], "max_lev": {"BTC": 40, "ETH": 25}}))
    yield str(d)
    engine.uninstall()


def _rp(hist_dir, when):
    rp = engine.Replay(engine.History(hist_dir))
    rp.set(int(pd.Timestamp(when).value // 1_000_000))
    return rp


def test_candles_are_closed_only(hist_dir):
    rp = _rp(hist_dir, "2026-09-10 05:02")
    df = rp.candles("BTC", "1h", 10)
    assert df.index[-1] == pd.Timestamp("2026-09-10 04:00")      # the 05:00 bar is still forming
    four = rp.candles("BTC", "4h", 3)
    assert four.index[-1] == pd.Timestamp("2026-09-10 00:00")    # 04:00-08:00 not closed


def test_forming_bar_uses_only_finished_finer_bars(hist_dir):
    rp = _rp(hist_dir, "2026-09-10 05:02")
    h = rp.h.bars[("BTC", "1h")]
    d = rp.candles("BTC", "1d", 2, include_forming=True)
    assert d.index[-1] == pd.Timestamp("2026-09-10")
    today = h.loc["2026-09-10 00:00":"2026-09-10 04:00"]
    assert d["h"].iloc[-1] == pytest.approx(today["h"].max())
    assert d["c"].iloc[-1] == pytest.approx(today["c"].iloc[-1])


def test_funding_and_volume_as_of(hist_dir):
    rp = _rp(hist_dir, "2026-09-10 05:02")
    T = rp.T
    rows = rp.funding_history("BTC", T - 5 * H)
    assert rows and all(t <= T for t, _ in rows) and rows[-1][0] == T - 2 * 60_000
    ctx = rp.perp_ctx()["BTC"]
    h = rp.h.bars[("BTC", "1h")].loc[:"2026-09-10 04:00"].iloc[-24:]
    assert ctx["day_vlm"] == pytest.approx((h["v"] * h["c"]).sum())
    assert ctx["funding"] == rows[-1][1] and ctx["mid"] == rp.price("BTC")


def test_candles_since_for_exit_checks(hist_dir):
    rp = _rp(hist_dir, "2026-10-05 03:02")                        # inside the 15m window
    since = int(pd.Timestamp("2026-10-05 01:02").value // 1_000_000)
    b = rp.candles_since("BTC", "5m", since)
    assert b.index[0] == pd.Timestamp("2026-10-05 01:00") and b.index[-1] == pd.Timestamp("2026-10-05 02:45")


def test_run_bot_end_to_end(hist_dir, tmp_path, monkeypatch):
    monkeypatch.setattr(engine, "HIST", hist_dir)
    out = str(tmp_path / "run")
    monkeypatch.setenv("LAB_DATA_ROOT", out)
    hist = engine.History(hist_dir)
    r = engine.run_bot("b0_random_baseline", out, hist=hist, warmup_d=20)
    assert r["cycles"] > 300 and not r["errors"], r["errors"][:3]
    tr = pd.read_csv(os.path.join(out, "b0_random_baseline", "shadow", "trades.csv"))
    assert len(tr) > 20 and tr["exit_time"].notna().all()
    assert (pd.to_datetime(tr["entry_time"]) >= pd.Timestamp("2026-08-21")).all()
    assert tr["funding"].abs().sum() > 0                          # funding booked from history
