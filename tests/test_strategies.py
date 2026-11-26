import importlib.util
import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, "bots", name, "bot.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def ohlc(close, vol=None):
    c = pd.Series(close, dtype=float)
    df = pd.DataFrame({"o": c.shift(1).fillna(c.iloc[0]), "h": c * 1.002, "l": c * 0.998, "c": c,
                       "v": vol if vol is not None else 1000.0})
    df.index = pd.date_range("2026-01-01", periods=len(df), freq="1h")
    return df


def test_donchian_breakout_and_channel():
    m = load("b1_trend_donchian")
    flat = [100 + (i % 3) for i in range(30)]
    assert m.signal(ohlc(flat)) == 0
    assert m.signal(ohlc(flat + [110])) == 1
    assert m.signal(ohlc(flat + [90])) == -1
    df = ohlc(flat + [110])
    assert m.exit_level(df, 1, 10) == df["l"].iloc[-11:-1].min()


def test_pullback_only_with_trend():
    m = load("b2_pullback_in_trend")
    rng = np.random.default_rng(3)
    up = list(np.linspace(100, 150, 80)) + list(150 + rng.normal(0, 0.3, 20))   # trend, then a tight range
    df = ohlc(up + [150 * 0.97])                  # sharp dip while still above a rising EMA50
    sig = m.signal(df, m.CONFIG)
    assert sig is not None and sig[0] == 1 and sig[1] > df["c"].iloc[-1]
    down = [300 - x for x in up]
    assert m.signal(ohlc(down + [down[-1] * 0.97]), m.CONFIG) is None   # dip in a downtrend: no long
    sig = m.signal(ohlc(down + [down[-1] * 1.03]), m.CONFIG)            # bounce in a downtrend: short
    assert sig is not None and sig[0] == -1


def test_majors_breakout_needs_persistence_and_volume():
    m = load("b3_majors_breakout")
    rng = np.random.default_rng(0)
    base = list(100 * np.exp(np.cumsum(rng.normal(0, 0.001, 230))))
    jump = base + [base[-1] * 1.02, base[-1] * 1.04]
    quiet = list(1000 + rng.normal(0, 100, 230))
    vol = quiet + [5000.0, 5000.0]
    sig = m.signal(ohlc(jump, vol), m.CONFIG)
    assert sig is not None and sig[0] == 1
    assert m.signal(ohlc(jump, quiet + [1000.0, 1000.0]), m.CONFIG) is None   # no volume confirmation
    one = base + [base[-1], base[-1] * 1.04]                                   # only the last bar qualifies
    assert m.signal(ohlc(one, quiet + [1000.0, 5000.0]), m.CONFIG) is None


def test_xsec_rank_buffer():
    m = load("b4_xsec_momentum")
    scores = {f"C{i}": -i for i in range(30)}          # C0 best ... C29 worst
    ol, os_, cl, cs = m.rank(scores, 5, 10, held_long=["C7", "C20"], held_short=["C25"])
    assert "C7" not in ol and "C7" not in cl            # rank 8 is inside the top-10 buffer: kept
    assert cl == ["C20"] and cs == []
    assert len(ol) == 4 and ol[0] == "C0"
    assert len(os_) == 4 and os_[0] == "C29" and "C25" not in os_


def test_zfade_fresh_cross_only():
    m = load("b5_xsec_zfade")
    idx = pd.date_range("2026-01-01", periods=800, freq="1h")
    rng = np.random.default_rng(1)
    closes = pd.DataFrame({f"C{i}": 100 * np.exp(np.cumsum(rng.normal(0, 0.005, 800))) for i in range(20)},
                          index=idx)
    closes.iloc[-1, 0] *= 1.25                          # C0 rips vs the market on the last bar
    z = m.zscores(closes)
    hits = m.fresh_crosses(z, 2.5)
    assert "C0" in hits and hits["C0"] > 0
    z2 = z.copy()
    z2.iloc[-2, 0] = 3.0                                # already beyond the line last bar: not fresh
    assert "C0" not in m.fresh_crosses(z2, 2.5)


def test_carry_rule_and_twins():
    m = load("b6_funding_carry")
    cfg = m.CONFIG
    hi = 0.20 / m.H_PER_YEAR
    assert m.qualifies(hi, [hi] * 24, cfg)
    assert not m.qualifies(hi, [0.10 / m.H_PER_YEAR] * 24, cfg)
    assert not m.qualifies(0.10 / m.H_PER_YEAR, [hi] * 24, cfg)
    perps = {"BTC": {}, "HYPE": {}}
    spots = [{"base": "UBTC", "quote": "USDC", "pair_id": "@142", "mid": 1.0, "day_vlm": 5e6},
             {"base": "HYPE", "quote": "USDC", "pair_id": "@107", "mid": 1.0, "day_vlm": 9e6},
             {"base": "HYPE", "quote": "USDT", "pair_id": "@9", "mid": 1.0, "day_vlm": 9e7}]
    tw = m.spot_twins(perps, spots, 1e6)
    assert tw["BTC"]["pair_id"] == "@142" and tw["HYPE"]["pair_id"] == "@107"
