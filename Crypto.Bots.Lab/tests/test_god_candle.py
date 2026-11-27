import logging
from datetime import datetime
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from core import paper
from core.paper import Book
from test_strategies import load

m = load("b15_god_candle")
CFG = m.CONFIG


def daily(n=20, rng_pct=0.02, today_open=100.0):
    """n closed days with a constant 2% range around 100, then today's forming bar."""
    c = np.full(n, 100.0)
    df = pd.DataFrame({"o": c, "h": c * (1 + rng_pct / 2), "l": c * (1 - rng_pct / 2), "c": c, "v": 1.0})
    df.loc[len(df)] = [today_open, today_open, today_open, today_open, 1.0]
    df.index = pd.date_range("2026-11-07", periods=len(df), freq="1D")
    return df


def test_levels_use_closed_bars_only_and_need_today():
    df = daily()
    today = df.index[-1]
    lv = m.levels(df, today, CFG)
    assert lv["open"] == 100.0 and lv["atr"] == pytest.approx(2.0)
    big = df.copy(); big.iloc[-1, big.columns.get_loc("h")] = 200.0       # the forming bar must not move ATR
    assert m.levels(big, today, CFG)["atr"] == pytest.approx(2.0)
    assert m.levels(df.iloc[:-1], today, CFG) is None                     # today's bar missing -> no levels
    assert m.levels(df.iloc[-5:], today, CFG) is None                     # not enough history


def test_trigger_and_chase_limit():
    lv = {"open": 100.0, "atr": 2.0}                                      # trigger at 104
    assert m.trigger(103.9, lv, CFG) == (None, None)
    assert m.trigger(104.0, lv, CFG)[0] == "enter"
    assert m.trigger(106.0, lv, CFG) == ("enter", pytest.approx(1.0))     # exactly 1 ATR past: still ok
    assert m.trigger(106.1, lv, CFG)[0] == "chase"


class FakeCtx:
    def __init__(self, tmp_path, df, px, now):
        self.cfg = dict(CFG, coins=["BTC"])
        self.now = now
        self.book = Book("b15", str(tmp_path / "main"), 10_000)
        self.shadow = Book("b15:shadow", str(tmp_path / "shadow"), 10_000)
        self.state = self.book.strategy_state
        self.bot = SimpleNamespace(data_dir=str(tmp_path))
        self.log = logging.getLogger("test.b15")
        self.hl = SimpleNamespace(mids=lambda: {"BTC": self.px})
        self.px, self.df, self.emits = px, df, []

    def candles(self, coin, interval, bars, include_forming=False):
        assert interval == "1d" and include_forming
        return self.df

    def books(self):
        return [self.book, self.shadow]

    def emit(self, coin, side, px, stop, risk_pct, time_stop_h=None, tag="", meta=None, main=True, shadow=None):
        self.emits.append(dict(coin=coin, side=side, px=px, stop=stop, hold=time_stop_h, meta=meta, main=main))
        p = self.book.open(coin, side, 1.0, px, self.now, stop=stop, time_stop_h=time_stop_h, tag=tag, meta=meta)
        return p, None


@pytest.fixture(autouse=True)
def _mids(monkeypatch):
    monkeypatch.setattr(paper.hl, "mids", lambda: {"BTC": 105.0})


def test_on_cycle_enters_once_per_day_with_atr_stop_and_4_day_exit(tmp_path):
    df = daily()
    now = datetime(2026, 11, 27, 6, 0)                                    # 6h into the day
    ctx = FakeCtx(tmp_path, df, 105.0, now)
    m.on_cycle(ctx)
    assert len(ctx.emits) == 1
    e = ctx.emits[0]
    assert e["side"] == 1 and e["stop"] == pytest.approx(103.0)           # px - 1 ATR
    assert e["hold"] == pytest.approx(4 * 24 - 6)                         # exits 4 days after the day's open
    assert e["meta"]["atr"] == pytest.approx(2.0)
    m.on_cycle(ctx)                                                       # same day: no second trigger
    assert len(ctx.emits) == 1


def test_on_cycle_skips_a_chase_and_logs_it(tmp_path):
    ctx = FakeCtx(tmp_path, daily(), 107.0, datetime(2026, 11, 27, 6, 0))   # 1.5 ATR past the trigger
    m.on_cycle(ctx)
    assert ctx.emits == []
    skips = pd.read_csv(tmp_path / "skips.csv")
    assert len(skips) == 1 and "past the trigger" in skips.reason.iloc[0]


def test_trailing_stop_only_tightens(tmp_path):
    ctx = FakeCtx(tmp_path, daily(), 105.0, datetime(2026, 11, 27, 6, 0))
    m.on_cycle(ctx)
    p = ctx.book.open_positions()[0]
    p.best_px = 110.0
    m.manage(ctx)
    assert p.stop == pytest.approx(110.0 - 1.5 * 2.0)
    p.best_px = 108.0                                                    # cannot loosen
    m.manage(ctx)
    assert p.stop == pytest.approx(107.0)
