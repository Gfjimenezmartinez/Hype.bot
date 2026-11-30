"""Prediction-market bots: pricing, paper fill model, settlement, venue parsing."""
import json
import os

import pytest

from core.predmkt import hlout, mathbots, mathbots2, mathbots3, mathbots4, polymarket, pricing, strategies
from core.predmkt.book import BinaryBook

LAB = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# ------------------------------------------------------------------ pricing
def test_prob_above_basics():
    s2 = (0.5 / 100) ** 2 / 3600          # 0.5% per hour
    assert pricing.prob_above(100, 100, s2, 3600) == pytest.approx(0.5, abs=0.01)
    assert pricing.prob_above(101, 100, s2, 3600) > 0.95       # 2 sigma above
    assert pricing.prob_above(99, 100, s2, 3600) < 0.05
    assert pricing.prob_above(100.01, 100, s2, 0) == 1.0         # expired: decided
    assert pricing.prob_above(100, 100, s2, 0) == 1.0            # tie resolves Yes/Up
    assert pricing.prob_above(None, 100, s2, 60) is None


def test_twap_settlement_is_less_uncertain():
    s2 = 1e-8
    full = pricing.eff_var(s2, 600, 0)
    twap = pricing.eff_var(s2, 600, 60)
    assert twap == pytest.approx(s2 * (600 - 40)) and twap < full
    assert 0 < pricing.eff_var(s2, 30, 60) < s2 * 30            # inside the averaging window


def test_touch_is_twice_terminal_tail():
    s2 = 1e-8
    p_end_below = 1 - pricing.prob_above(100, 98, s2, 86400)
    assert pricing.prob_touch(100, 98, s2, 86400) == pytest.approx(2 * p_end_below, rel=0.05)


# ------------------------------------------------------------------ book
def _m(**kw):
    m = {"venue": "polymarket", "id": "mkt1", "coin": "BTC", "kind": "updown", "K": 100.0, "start": 0, "end": 2e9,
         "dur": 900, "twap_s": 60, "fee_rate": 0.05, "settle_fee": 0.0, "tick": 0.01, "min_size": 5, "label": "test"}
    m.update(kw)
    return m


def _snap(yb, ya, nb, na, sz=1000):
    return {"yes": {"bid": yb, "bid_sz": sz, "ask": ya, "ask_sz": sz}, "no": {"bid": nb, "bid_sz": sz, "ask": na, "ask_sz": sz}}


def test_take_fills_on_next_snapshot_only_if_still_cheap(tmp_path):
    bk, m = BinaryBook("t", data_dir=str(tmp_path)), _m()
    bk.take(m, "yes", 0.40, 100, {"fair": 0.5})
    assert not bk.positions                                     # not on the deciding snapshot
    bk.on_snapshot(m, _snap(0.40, 0.42, 0.57, 0.59))           # ask moved above the limit
    assert not bk.positions and not bk.pending                 # cancelled
    bk.take(m, "yes", 0.40, 100, {"fair": 0.5})
    bk.on_snapshot(m, _snap(0.38, 0.40, 0.59, 0.61))
    p = bk.positions["mkt1|yes"]
    assert p["shares"] == pytest.approx(250) and p["cost"] == pytest.approx(100)
    assert p["fee"] == pytest.approx(250 * 0.05 * 0.4 * 0.6)    # Polymarket taker fee


def test_maker_fills_only_when_a_seller_reaches_the_bid(tmp_path):
    bk, m = BinaryBook("t", data_dir=str(tmp_path)), _m()
    bk.quote(m, "yes", 0.45, 90, {"fair": 0.48}, alone_at_top=True)
    bk.on_snapshot(m, _snap(0.44, 0.46, 0.54, 0.56))
    assert not bk.positions
    bk.on_snapshot(m, _snap(0.43, 0.45, 0.55, 0.57))           # ask came down to 0.45
    p = bk.positions["mkt1|yes"]
    assert p["shares"] == pytest.approx(200) and p["fee"] == 0 and p["how"] == "make"


def test_maker_behind_queue_needs_trade_through(tmp_path):
    bk, m = BinaryBook("t", data_dir=str(tmp_path)), _m()
    bk.quote(m, "yes", 0.45, 90, {}, alone_at_top=False)
    bk.on_snapshot(m, _snap(0.44, 0.45, 0.55, 0.56))
    assert not bk.positions
    bk.on_snapshot(m, _snap(0.40, 0.44, 0.56, 0.60))
    assert bk.positions["mkt1|yes"]["cost"] == pytest.approx(90)


def test_settlement_pays_side_and_charges_hl_fee(tmp_path):
    bk = BinaryBook("t", data_dir=str(tmp_path))
    m = _m(venue="hyperliquid", id="77", fee_rate=0.0, settle_fee=0.0014, min_size=1)
    bk.take(m, "no", 0.30, 30, {"fair": 0.4})
    bk.on_snapshot(m, _snap(0.69, 0.71, 0.29, 0.30))
    row = bk.settle("77", 0.0)                                  # YES lost -> NO pays 1
    assert row["payout"] == pytest.approx(100 * (1 - 0.0014))
    assert row["net"] == pytest.approx(100 * (1 - 0.0014) - 30)
    assert bk.cash == pytest.approx(10_000 - 30 + 100 * (1 - 0.0014))
    assert os.path.exists(tmp_path / "trades.csv")
    assert bk.settle("77", 0.0) is None


def test_never_both_sides(tmp_path):
    bk, m = BinaryBook("t", data_dir=str(tmp_path)), _m()
    bk.take(m, "yes", 0.5, 50, {})
    bk.on_snapshot(m, _snap(0.48, 0.50, 0.50, 0.52))
    bk.quote(m, "no", 0.49, 50, {}, True)
    bk.on_snapshot(m, _snap(0.48, 0.50, 0.47, 0.48))
    assert bk.positions["mkt1|yes"]["side"] == "yes" and not bk.resting


def test_state_survives_restart(tmp_path):
    bk, m = BinaryBook("t", data_dir=str(tmp_path)), _m()
    bk.take(m, "yes", 0.5, 50, {})
    bk.on_snapshot(m, _snap(0.48, 0.50, 0.50, 0.52))
    bk.save()
    bk2 = BinaryBook("t", data_dir=str(tmp_path))
    assert bk2.positions.keys() == bk.positions.keys() and bk2.cash == pytest.approx(bk.cash)


# ------------------------------------------------------------------ strategies
def test_fair_value_caps_model_confidence(tmp_path):
    bk, m = BinaryBook("t", data_dir=str(tmp_path)), _m(fee_rate=0.0)
    cfg = {"min_edge": 0.04, "usd": 100, "px_lo": 0.03, "px_hi": 0.97}
    fv = {"fair": 0.003, "tau": 1e5, "S": 1, "K": 1, "s2": 1e-8, "elapsed": 0.1}   # model: NO is 99.7%
    strategies.fair_value(m, _snap(0.04, 0.06, 0.94, 0.95), fv, bk, cfg)
    assert not bk.pending                  # capped at 0.97: edge 2c < 4c
    strategies.fair_value(m, _snap(0.04, 0.06, 0.90, 0.92), fv, bk, cfg)
    assert bk.pending and bk.pending[0]["side"] == "no"


# ------------------------------------------------------------------ venue parsing
def test_hl_parse_recurring_and_template():
    perps = {"BTC", "ETH"}
    rec = {"outcome": 51651, "name": "Recurring",
           "description": "class:priceBinary|underlying:BTC|expiry:20261130-0600|targetPrice:59549|period:1d"}
    m = hlout.parse_outcome(rec, perps)
    assert m["K"] == 59549 and m["kind"] == "above" and m["hl_coin"] == "#516510" and m["dur"] == 86400
    tpl = {"outcome": 52214, "name": "template:binaryPrice", "venue": "fox",
           "description": "perp:BTC|priceDescription:the Hyperliquid BTC perp 5-minute candle close reference|seconds:1|threshold:60020|time:20261129-1655"}
    m = hlout.parse_outcome(tpl, perps)
    assert m["dur"] == 300 and m["twap_s"] == 1 and m["settle_fee"] == hlout.SETTLE_FEE["deployer"]
    touch = {"outcome": 46302, "name": "template:priceTouch",
             "description": "perp:BTC|priceDescription:mark|seconds:1|target:68000|time:20261201-0000"}
    assert hlout.parse_outcome(touch, perps)["kind"] == "touch"
    assert hlout.parse_outcome({"outcome": 1, "name": "template:binaryPrice",
                                "description": "perp:xyz:GOLD|threshold:4400|time:20261130-2100"}, perps) is None


def test_pm_parse_market():
    e = {"endDate": "2026-11-29T17:00:00Z", "startTime": "2026-11-29T16:45:00Z"}
    mk = {"slug": "btc-updown-15m-1795970700", "clobTokenIds": json.dumps(["111", "222"]),
          "eventStartTime": "2026-11-29T16:45:00Z", "endDate": "2026-11-29T17:00:00Z", "feesEnabled": True,
          "feeSchedule": {"rate": 0.05, "takerOnly": True}, "orderPriceMinTickSize": 0.01, "orderMinSize": 5,
          "cryptoMarketConfig": {"twapLookbackSeconds": 60}, "question": "Bitcoin Up or Down"}
    m = polymarket.parse_market(e, mk, "BTC", 900)
    assert m["tokens"] == ["111", "222"] and m["end"] - m["start"] == 900 and m["fee_rate"] == 0.05


def test_every_predbot_config_is_valid():
    d = os.path.join(LAB, "predbots")
    import importlib.util
    pairs = {}
    for name in sorted(os.listdir(d)):
        spec = importlib.util.spec_from_file_location(name, os.path.join(d, name, "bot.py"))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        cfg = mod.CONFIG
        if cfg["venue"] == "both":                         # cross-venue bots have no per-venue twin
            assert cfg["strategy"] in mathbots3.CROSS_STRATEGIES
            continue
        if cfg["strategy"] == "anti":                      # anti-bots mirror one parent, one venue
            assert os.path.exists(os.path.join(d, cfg["anti_of"], "bot.py")), name
            continue
        assert cfg["strategy"] in {**strategies.STRATEGIES, **mathbots.MATH_STRATEGIES, **mathbots2.MATH2_STRATEGIES, **mathbots3.MATH3_STRATEGIES, **mathbots4.MATH4_STRATEGIES, "thompson": None} and cfg["venue"] in ("polymarket", "hyperliquid")
        pairs.setdefault((cfg["strategy"], cfg.get("model"), cfg.get("vol_model"), cfg.get("dist_model")), {})[cfg["venue"]] = {k: v for k, v in cfg.items() if k != "venue"}
    for strat, v in pairs.items():         # same strategy, same parameters on both venues
        assert v["polymarket"] == v["hyperliquid"], strat


def test_restart_after_unsaved_settlement_does_not_settle_twice(tmp_path):
    bk, m = BinaryBook("t", data_dir=str(tmp_path)), _m(min_size=1)
    bk.take(m, "yes", 0.5, 50, {})
    bk.on_snapshot(m, _snap(0.48, 0.50, 0.50, 0.52))
    bk.save()                                         # last periodic save: position open
    stale = open(tmp_path / "state.json").read()
    bk.settle("mkt1", 1.0)                            # settled + logged ...
    open(tmp_path / "state.json", "w").write(stale)   # ... but killed before the save landed
    bk2 = BinaryBook("t", data_dir=str(tmp_path))
    assert not bk2.positions and bk2.n_trades == 1
    assert bk2.cash == pytest.approx(bk.cash)
    assert bk2.settle("mkt1", 1.0) is None
    assert len(open(tmp_path / "trades.csv").read().strip().splitlines()) == 2   # header + 1
