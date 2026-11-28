import pytest

from core.risk import FIRM
from firm import allocator, executor, riskman
from firm.bus import Bus
from firm.run_firm import run_pass


def t(usd, px=100.0):
    return {"notional": usd, "ref_px": px, "stop": None}


def test_bus_latest_batch_replaces_and_expires(tmp_path):
    bus = Bus(str(tmp_path / "b.sqlite"))
    bus.publish_targets("a", {"BTC": t(1000), "ETH": t(500)}, 10_000, ts=100.0, ttl_s=50)
    bus.publish_targets("a", {"BTC": t(2000)}, 10_000, ts=110.0, ttl_s=50)
    got = bus.latest_targets(now=120.0)
    assert got["a"]["targets"] == {"BTC": t(2000)}         # newest batch wins; ETH dropped = target 0
    assert bus.latest_targets(now=200.0) == {}             # expired -> the bot goes flat at the firm


def test_allocator_scales_and_nets():
    books = {"x": {"equity": 10_000, "targets": {"ETH": t(4000)}},
             "y": {"equity": 10_000, "targets": {"ETH": t(-3000), "SOL": t(2000)}}}
    net, contrib, _ = allocator.allocate(books, allocator.equal_weights(["x", "y"]), 20_000)
    assert net["ETH"] == pytest.approx(0.5 * 20_000 * 0.4 - 0.5 * 20_000 * 0.3)   # 4000 - 3000 = 1000
    assert contrib["ETH"] == {"x": pytest.approx(4000), "y": pytest.approx(-3000)}
    assert "z" not in net and allocator.allocate(books, {}, 20_000)[0] == {}       # unpromoted bots get nothing


def test_risk_caps_daily_loss_and_kill_switch():
    st = riskman.RiskState(10_000)
    out, v = riskman.apply({"BTC": 9000, "ETH": -9000, "SOL": 9000, "XRP": 9000}, {}, 10_000, st, "d1")
    assert all(abs(x) <= FIRM["max_coin_pct"] * 10_000 + 1e-9 for x in out.values())
    assert sum(abs(x) for x in out.values()) <= FIRM["max_gross"] * 10_000 + 1e-9
    assert any(r == "coin_cap" for _, r, _ in v)
    # down 5% on the day: may shrink, never grow or open
    out, v = riskman.apply({"BTC": 3000, "ETH": 1000, "SOL": 500}, {"BTC": 2000, "ETH": 2000}, 9_500, st, "d1")
    assert out == {"BTC": 2000, "ETH": 1000, "SOL": 0.0}
    # 25% below peak: everything to zero, latched
    out, v = riskman.apply({"BTC": 1000}, {"ETH": 500}, 7_400, st, "d2")
    assert out == {"BTC": 0.0, "ETH": 0.0} and st.killed
    assert riskman.apply({"BTC": 1000}, {}, 10_000, st, "d3")[0] == {"BTC": 0.0}


def test_net_ledger_accounting():
    led = executor.NetLedger(10_000)
    led.trade("BTC", 1.0, 100.0)
    led.trade("BTC", 1.0, 110.0)                 # add: avg 105
    assert led.pos["BTC"] == [2.0, pytest.approx(105.0)]
    led.trade("BTC", -3.0, 120.0)                # close 2 (+30) and flip to -1 @ 120
    assert led.realized == pytest.approx(30.0) and led.pos["BTC"] == [-1.0, 120.0]
    assert led.equity({"BTC": 110.0}) == pytest.approx(10_000 + 30 + 10 - led.fees)


def test_rebalance_band_and_min_order():
    led = executor.NetLedger(10_000)
    f = executor.rebalance(led, {"BTC": 1000.0}, {"BTC": 100.0})
    assert len(f) == 1 and led.notional({"BTC": 100.0})["BTC"] == pytest.approx(1000 / (1 + 0.0002) * 1.0, rel=1e-3)
    assert executor.rebalance(led, {"BTC": 1020.0}, {"BTC": 100.0}) == []          # inside the 5% band
    executor.rebalance(led, {}, {"BTC": 100.0})                                     # target gone -> close exactly
    assert "BTC" not in led.pos


def test_full_pass_attribution(tmp_path):
    bus = Bus(str(tmp_path / "b.sqlite"))
    state = str(tmp_path / "s.json")
    bus.publish_targets("x", {"BTC": t(3000, 100.0)}, 10_000)
    bus.publish_targets("y", {"BTC": t(-1000, 100.0), "ETH": t(2000, 50.0)}, 10_000)
    w = allocator.equal_weights(["x", "y"])
    r = run_pass(bus, state, w, {"BTC": 100.0, "ETH": 50.0})
    assert r["net"]["BTC"] == pytest.approx(1000, rel=0.01) and r["net"]["ETH"] == pytest.approx(1000, rel=0.01)
    r2 = run_pass(bus, state, w, {"BTC": 110.0, "ETH": 50.0})                     # BTC +10%
    assert r2["virtual_pnl"]["x"] == pytest.approx(150, rel=0.01)                  # x: +1500 at the firm x 10%
    assert r2["virtual_pnl"]["y"] == pytest.approx(-50, rel=0.01)
    assert r2["shortfall"] < 0                                                      # costs make the firm a bit worse


def test_promotion_rules():
    import numpy as np
    import pandas as pd
    from firm import promotion as pr
    rng = np.random.default_rng(0)
    base = pd.Series(rng.normal(-0.05, 1.0, 200))
    assert pr.grade_trades(pd.Series(rng.normal(0.5, 1.0, 20)), base)[0] == "PROMISING"   # too few trades
    assert pr.grade_trades(pd.Series(rng.normal(0.5, 1.0, 300)), base, (0.5, 4.0))[0] == "PROVEN"
    assert pr.grade_trades(pd.Series(rng.normal(0.5, 1.0, 300)), base)[0] == "BETA"        # no BTC-hedged evidence
    assert pr.grade_trades(pd.Series(rng.normal(-0.2, 1.0, 300)), base)[0] == "NOT YET"
    t = pd.date_range("2026-01-01", periods=90, freq="D")
    good = pd.DataFrame({"time": t, "equity": 10_000 * np.cumprod(1 + rng.normal(0.004, 0.01, 90))})
    btc = pd.Series(30_000 * np.cumprod(1 + rng.normal(0, 0.004, 90 * 24)),
                    index=pd.date_range("2025-12-31", periods=90 * 24, freq="h"))
    assert pr.grade_equity(good, btc)[0] == "PROVEN"
    assert pr.grade_equity(good)[0] == "BETA"                                               # BTC unavailable
    assert pr.grade_equity(good.iloc[:20])[0] in ("PROMISING", "NOT YET")                 # too few days


def test_publish_off_and_targets(tmp_path, monkeypatch):
    from datetime import datetime
    from core import paper, publish
    monkeypatch.setattr(paper.hl, "mids", lambda: {"BTC": 110.0, "@1": 1.0})
    b = paper.Book("x", str(tmp_path), 10_000)
    b.open("BTC", 1, 10, 100.0, datetime(2026, 1, 1), stop=95.0)
    b.open("BTC", -1, 4, 100.0, datetime(2026, 1, 1), stop=120.0)
    b.open("@1", 1, 5, 1.0, datetime(2026, 1, 1), kind="spot")
    tg = publish.book_targets(b, {"BTC": 110.0})
    assert set(tg) == {"BTC"} and tg["BTC"]["notional"] == pytest.approx((10 - 4) * 110.0)
    assert publish.publish(None, "x", b, {"BTC": 110.0}) is None        # switched off: never touches the bus
