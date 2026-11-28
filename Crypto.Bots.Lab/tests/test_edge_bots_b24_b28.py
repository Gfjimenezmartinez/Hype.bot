"""b24-b28 (edge bots, 2026-11-27) and the broker's maker-fill options."""
from datetime import datetime

import numpy as np
import pandas as pd
import pytest

from test_strategies import load
from core import paper


# ---------------- broker: maker fills ----------------
def test_open_with_maker_fill_and_default_unchanged(tmp_path):
    b = paper.Book("t", str(tmp_path), 10_000)
    now = datetime(2026, 11, 27, 12)
    p = b.open("BTC", 1, 1.0, 100.0, now, stop=95.0)
    assert p.entry_px == pytest.approx(100.0 * (1 + paper.SLIPPAGE))
    assert p.fees == pytest.approx(p.entry_px * paper.PERP_TAKER)
    q = b.open("ETH", -1, 2.0, 50.0, now, stop=52.0, fill_px=50.025, fee_rate=paper.PERP_MAKER)
    assert q.entry_px == 50.025 and q.fees == pytest.approx(2 * 50.025 * paper.PERP_MAKER)


def _bars(rows):
    idx = pd.date_range("2026-11-27 12:05", periods=len(rows), freq="5min")
    return pd.DataFrame(rows, columns=["o", "h", "l", "c"], index=idx)


def test_maker_target_needs_trade_through(tmp_path):
    b = paper.Book("t", str(tmp_path), 10_000)
    now = datetime(2026, 11, 27, 13)
    p = b.open("BTC", 1, 1.0, 100.0, now, stop=95.0, target=105.0, meta={"maker_target": True})
    b._walk_bars(p, _bars([[100, 105.0, 99, 104]]), now)          # touch only: still open
    assert p.id in b.positions
    b._walk_bars(p, _bars([[104, 105.5, 103, 105]]), now)          # through: filled at the limit
    assert p.id not in b.positions
    tr = pd.read_csv(b.trades_path).iloc[-1]
    assert tr.exit_px == pytest.approx(105.0) and tr.exit_reason == "target"
    exit_fee = 105.0 * paper.PERP_MAKER
    assert tr.fees == pytest.approx(p.entry_px * paper.PERP_TAKER + exit_fee, abs=1e-4)   # trades.csv rounds to 4dp


def test_plain_target_unchanged(tmp_path):
    b = paper.Book("t", str(tmp_path), 10_000)
    now = datetime(2026, 11, 27, 13)
    p = b.open("BTC", 1, 1.0, 100.0, now, stop=95.0, target=105.0)
    b._walk_bars(p, _bars([[100, 105.0, 99, 104]]), now)          # taker target: a touch fills
    tr = pd.read_csv(b.trades_path).iloc[-1]
    assert tr.exit_px == pytest.approx(105.0 * (1 - paper.SLIPPAGE))


# ---------------- b24: maker-first twin of b7 ----------------
class _Hl:
    def __init__(self, bars, mid):
        self.bars, self.mid = bars, mid

    def candles_since(self, coin, interval, since_ms):
        return self.bars

    def mids(self, ttl_s=15):
        return {"SOL": self.mid}


class _Ctx:
    def __init__(self, m, now, bars, mid=100.0):
        self.cfg, self.now, self.state = m.CONFIG, now, {}
        self.hl = _Hl(bars, mid)
        self.calls = []
        self.book = type("B", (), {"positions": {}, "holds": lambda s, c: False})()
        self.log = type("L", (), {"info": lambda *a, **k: None, "warning": lambda *a, **k: None})()

    def books(self):
        return []

    def emit(self, coin, side, px, stop, risk_pct, **kw):
        self.calls.append((coin, side, px, stop, kw))
        return None, None


def _pending(m, ctx, side=1):
    from types import SimpleNamespace
    d = m._DeferCtx(ctx)
    d.emit("SOL", side, 100.0, 98.0 if side > 0 else 102.0, 0.01, target=104.0 if side > 0 else 96.0,
           time_stop_h=12, tag="momentum")
    return ctx.state["pending"][0]


def test_b24_reuses_b7_rules_exactly():
    m, b7 = load("b24_momentum_maker"), load("b7_momentum")
    assert {k: v for k, v in m.CONFIG.items() if k not in ("offset_bp", "wait_min")} == b7.CONFIG
    assert m.limit_price(100.0, 1, 5) == pytest.approx(99.95) and m.limit_price(100.0, -1, 5) == pytest.approx(100.05)


def test_b24_maker_fill_on_trade_through():
    m = load("b24_momentum_maker")
    idx = pd.date_range("2026-11-27 12:01", periods=6, freq="1min")
    bars = pd.DataFrame({"o": 100.0, "h": 100.1, "l": [99.97, 99.96, 99.94, 99.99, 99.99, 99.99], "c": 100.0}, index=idx)
    ctx = _Ctx(m, datetime(2026, 11, 27, 12, 7), bars)
    ctx.state["pending"] = []
    o = _pending(m, ctx)
    o["placed"] = "2026-11-27T12:00:30"
    ctx.state["pending"] = [o]
    m.manage(ctx)
    coin, side, px, stop, kw = ctx.calls[0]
    assert px == pytest.approx(99.95) and kw["fee_rate"] == pytest.approx(0.00015)
    assert stop == pytest.approx(98.0 - 0.05)                        # same stop DISTANCE as b7
    assert kw["meta"]["exec"] == "maker" and kw["meta"]["maker_target"] is True
    assert ctx.state["pending"] == []


def test_b24_waits_then_chases():
    m = load("b24_momentum_maker")
    idx = pd.date_range("2026-11-27 12:01", periods=20, freq="1min")
    bars = pd.DataFrame({"o": 100.0, "h": 100.3, "l": 99.95, "c": 100.2}, index=idx)   # touches, never through
    ctx = _Ctx(m, datetime(2026, 11, 27, 12, 10), bars, mid=100.4)
    o = _pending(m, ctx)
    o["placed"] = "2026-11-27T12:00:30"
    ctx.state["pending"] = [o]
    m.manage(ctx)
    assert ctx.calls == [] and len(ctx.state["pending"]) == 1         # still waiting at 9.5 min
    ctx.now = datetime(2026, 11, 27, 12, 16)
    m.manage(ctx)
    coin, side, px, stop, kw = ctx.calls[0]
    assert px == pytest.approx(100.4) and kw["fee_rate"] is None and kw["meta"]["exec"] == "chase"


# ---------------- b25-b28: pure signal functions ----------------
def test_b25_magnet_side_and_target():
    m = load("b25_liq_magnet")
    cfg = m.CONFIG
    row = {"tracked_long": 5e6, "tracked_short": 5e6, "coverage": 0.2, "liqS_2": 600_000, "liqL_2": 100_000,
           "liq_bins": {"S2": 100_000, "S5": 500_000, "L-3": 100_000}}
    side, d = m.magnet(row, cfg, 0.0025)
    assert side == 1 and d == pytest.approx(6 * 0.0025)               # far edge of bin 5 (1.25%-1.5%)
    row2 = dict(row, liqS_2=100_000, liqL_2=600_000, liq_bins={"L-4": 600_000, "S1": 100_000})
    side2, d2 = m.magnet(row2, cfg, 0.0025)
    assert side2 == -1 and d2 == pytest.approx(4 * 0.0025)            # bin -4 covers -1.0%..-0.75%
    assert m.magnet(dict(row, coverage=0.05), cfg, 0.0025) == (0, None)
    assert m.magnet(dict(row, liqS_2=250_000), cfg, 0.0025) == (0, None)   # ratio < 3


def test_b26_fade_needs_history_and_leverage():
    m = load("b26_crowding_fade")
    cfg = m.CONFIG
    rng = np.random.default_rng(0)
    h = list(rng.normal(0, 0.05, 100))
    assert m.fade_side(h[:10], 0.5, 10, 5, cfg)[0] == 0                # too little history
    assert m.fade_side(h, 0.5, 10, 5, cfg)[0] == -1                    # longs crowded and more levered: fade
    assert m.fade_side(h, 0.5, 3, 5, cfg)[0] == 0                      # crowded side is the LESS levered one
    assert m.fade_side(h, -0.5, 3, 5, cfg)[0] == 1
    assert m.imbalance({"tracked_long": 3, "tracked_short": 1}) == pytest.approx(0.5)


def test_b27_follow_flow():
    m = load("b27_smart_money_follow")
    cfg = m.CONFIG
    flows = list(np.random.default_rng(1).normal(0, 0.001, 60))
    assert m.flow_side(flows, 0.01, cfg)[0] == 1 and m.flow_side(flows, -0.01, cfg)[0] == -1
    assert m.flow_side(flows, 0.0, cfg)[0] == 0 and m.flow_side(flows[:20], 0.01, cfg)[0] == 0


def test_b28_spreads_normalise_intervals_and_select():
    m = load("b28_xvenue_funding")
    raw = [["AAA", [["HlPerp", {"fundingRate": "0.0001", "fundingIntervalHours": 1}],
                    ["BinPerp", {"fundingRate": "0.0004", "fundingIntervalHours": 8}]]],
           ["BBB", [["HlPerp", {"fundingRate": "0.00001", "fundingIntervalHours": 1}],
                    ["BinPerp", {"fundingRate": "0.0008", "fundingIntervalHours": 4}],
                    ["BybitPerp", {"fundingRate": "0.0004", "fundingIntervalHours": 4}]]],
           ["CCC", [["HlPerp", {"fundingRate": "0.0001", "fundingIntervalHours": 1}]]],      # no CEX
           ["ZZZ", [["HlPerp", {"fundingRate": "0.0001", "fundingIntervalHours": 1}],
                    ["BinPerp", {"fundingRate": "0.0001", "fundingIntervalHours": 1}]]]]
    sp = m.spreads(raw, {"AAA", "BBB", "CCC"})
    assert set(sp) == {"AAA", "BBB"}
    assert sp["AAA"] == pytest.approx(0.0001 - 0.00005)
    assert sp["BBB"] == pytest.approx(0.00001 - (0.0002 + 0.0001) / 2)
    cfg = dict(m.CONFIG, k=1, buffer_k=1)
    longs, shorts = m.select(sp, [], [], cfg)
    assert longs == ["BBB"] and shorts == ["AAA"]
