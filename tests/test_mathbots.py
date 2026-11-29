"""b75-b84: fat-tail / jump pricing, Avellaneda-Stoikov maker, joint Kelly, no-arbitrage, and the
two-sided ledger they need."""
import json
import math

import numpy as np
import pytest

from core.predmkt import feeds, mathbots, pricing
from core.predmkt.book import BinaryBook

S2 = (0.004) ** 2 / 3600          # 0.4% per hour


def _m(mid="m1", **kw):
    m = {"venue": "polymarket", "id": mid, "coin": "BTC", "kind": "updown", "K": 100.0, "start": 0, "end": 2e9,
         "dur": 900, "twap_s": 0, "fee_rate": 0.0, "settle_fee": 0.0, "tick": 0.01, "min_size": 1, "label": mid,
         "ref": "chainlink-twap60"}
    m.update(kw)
    return m


def _snap(yb, ya, nb, na, sz=1000):
    return {"yes": {"bid": yb, "bid_sz": sz, "ask": ya, "ask_sz": sz}, "no": {"bid": nb, "bid_sz": sz, "ask": na, "ask_sz": sz}}


def _fv(fair, S=100.0, K=100.0, tau=600.0):
    return {"fair": fair, "tau": tau, "S": S, "K": K, "s2": S2, "elapsed": 0.3}


# ------------------------------------------------------------------ pricing
def test_student_t_has_fatter_tails_same_center():
    assert pricing.prob_above_t(100, 100, S2, 3600) == pytest.approx(pricing.prob_above(100, 100, S2, 3600), abs=0.005)
    far = 101.5                                           # ~3.7 sigma
    assert pricing.prob_above_t(100, far, S2, 3600) > 5 * pricing.prob_above(100, far, S2, 3600)
    assert pricing.prob_touch_t(100, 95, S2, 86400) > pricing.prob_touch(100, 95, S2, 86400)


def test_merton_without_jumps_is_lognormal():
    for K in (99, 100, 101):
        assert pricing.prob_above_merton(100, K, S2, 0.0, 0.0, 0.01, 3600) == pytest.approx(pricing.prob_above(100, K, S2, 3600))


def test_merton_jumps_fatten_tails_and_mc_touch_is_sane():
    jumpy = pricing.prob_above_merton(100, 102, S2 * 0.5, 2 / 3600, 0.0, 0.006, 3600)
    assert jumpy > pricing.prob_above(100, 102, S2, 3600)
    p = pricing.prob_touch_merton(100, 99, S2, 0.0, 0.0, 0.0, 3600)      # no jumps: ~ reflection value
    assert p == pytest.approx(pricing.prob_touch(100, 99, S2, 3600), abs=0.03)


# ------------------------------------------------------------------ ledger
def test_old_state_keys_are_migrated(tmp_path):
    (tmp_path / "state.json").write_text(json.dumps({"cash": 9900, "start_equity": 10000, "resting": {}, "n_trades": 0,
                                                     "positions": {"m1": {"side": "no", "shares": 200, "cost": 100, "fee": 0,
                                                                          "t": 1.0, "venue": "polymarket", "coin": "BTC",
                                                                          "kind": "updown", "label": "x", "end": 2e9}}}))
    bk = BinaryBook("t", data_dir=str(tmp_path))
    assert list(bk.positions) == ["m1|no"] and bk.held("m1") and bk.held("m1", "no") and not bk.held("m1", "yes")


def test_two_sided_book_settles_both_legs(tmp_path):
    bk, m = BinaryBook("t", data_dir=str(tmp_path), allow_both=True), _m()
    bk.take(m, "yes", 0.45, shares=100)
    bk.take(m, "no", 0.50, shares=100)
    bk.on_snapshot(m, _snap(0.44, 0.45, 0.49, 0.50))
    assert bk.held("m1", "yes") and bk.held("m1", "no")
    bk.settle("m1", 0.0)
    assert bk.cash == pytest.approx(10_000 - 95 + 100) and not bk.positions and bk.n_trades == 2


def test_normal_book_still_refuses_second_side(tmp_path):
    bk, m = BinaryBook("t", data_dir=str(tmp_path)), _m()
    bk.take(m, "yes", 0.45, shares=100)
    bk.take(m, "no", 0.50, shares=100)
    bk.on_snapshot(m, _snap(0.44, 0.45, 0.49, 0.50))
    assert bk.held("m1", "yes") != bk.held("m1", "no")


# ------------------------------------------------------------------ arbitrage
ARB = {"usd": 100, "min_edge": 0.01, "max_age_s": 8, "min_tau": 30, "min_gap_bp": {"polymarket": 3.0, "hyperliquid": 0.0}}


def test_complement_arb_takes_both_legs_only_when_cheap(tmp_path):
    bk, m = BinaryBook("t", data_dir=str(tmp_path), allow_both=True), _m(end=1000.0)
    mathbots.arb({"k": (m, _snap(0.47, 0.48, 0.51, 0.52), 0.0, None)}, bk, ARB, now=1.0)
    assert not bk.pending                                  # YES + NO cost $1.00: no edge
    mathbots.arb({"k": (m, _snap(0.45, 0.46, 0.50, 0.51), 0.0, None)}, bk, ARB, now=1.0)
    legs = {(o["side"], o["shares"]) for o in bk.pending}
    assert {s for s, _ in legs} == {"yes", "no"} and len({sh for _, sh in legs}) == 1


def test_ladder_arb_needs_same_expiry_reference_and_gap(tmp_path):
    bk = BinaryBook("t", data_dir=str(tmp_path), allow_both=True)
    lo, hi = _m("lo", K=100.0, end=1000.0), _m("hi", K=100.2, end=1000.0)
    view = {"a": (lo, _snap(0.40, 0.42, 0.57, 0.59), 0.0, None),       # YES(100) at 42c
            "b": (hi, _snap(0.60, 0.62, 0.38, 0.40), 0.0, None)}       # NO(100.2) at 40c -> 82c, pays >= $1
    mathbots.arb(view, bk, ARB, now=1.0)
    assert {(o["mid"], o["side"]) for o in bk.pending} == {("lo", "yes"), ("hi", "no")}
    bk2 = BinaryBook("t2", data_dir=str(tmp_path / "x"), allow_both=True)
    hi_other_ref = dict(hi, ref="other-price")
    mathbots.arb({"a": view["a"], "b": (hi_other_ref, view["b"][1], 0.0, None)}, bk2, ARB, now=1.0)
    assert not bk2.pending                                 # different settlement price: not riskless
    close = dict(hi, K=100.01)                              # 1bp gap < 3bp min for estimated PM strikes
    mathbots.arb({"a": view["a"], "b": (close, view["b"][1], 0.0, None)}, bk2, ARB, now=1.0)
    assert not bk2.pending


# ------------------------------------------------------------------ Avellaneda-Stoikov
AS = {"usd": 100, "px_lo": 0.03, "px_hi": 0.97, "gamma": 0.1, "k_inv": 0.1, "d0": 0.01, "max_stakes": 3, "min_tau": 60}


def test_as_maker_skews_quotes_against_inventory(tmp_path):
    bk, m = BinaryBook("t", data_dir=str(tmp_path), allow_both=True), _m()
    snap = _snap(0.30, 0.70, 0.30, 0.70)                    # wide book: our quotes rest inside
    mathbots.as_maker(m, snap, _fv(0.5), bk, AS)
    flat = {k: o["px"] for k, o in bk.resting.items()}
    assert flat["m1|yes"] == pytest.approx(flat["m1|no"])   # symmetric when flat
    bk.positions["m1|yes"] = {"side": "yes", "shares": 400.0, "cost": 200, "fee": 0, "t": 1, "venue": "polymarket",
                              "coin": "BTC", "kind": "updown", "label": "x", "end": 2e9}
    mathbots.as_maker(m, snap, _fv(0.5), bk, AS)
    long = {k: o["px"] for k, o in bk.resting.items()}
    assert long["m1|yes"] < flat["m1|yes"] and long["m1|no"] > flat["m1|no"]


# ------------------------------------------------------------------ Kelly
KELLY = {"usd": 100, "px_lo": 0.03, "px_hi": 0.97, "min_edge": 0.04, "min_tau": 20, "kelly_frac": 0.25,
         "max_bet": 500, "min_bet": 10, "n_scen": 4000}


def test_kelly_bets_less_when_already_long_the_same_risk(tmp_path, monkeypatch):
    monkeypatch.setattr(feeds, "corr", lambda coins: np.full((len(coins), len(coins)), 0.9) + 0.1 * np.eye(len(coins)))
    monkeypatch.setattr(feeds, "spot_pm", lambda c, max_age=15: 100.0)
    monkeypatch.setattr(feeds, "refresh_spot_pm", lambda coins: None)
    monkeypatch.setattr(feeds, "var_per_s", lambda c: S2)
    m = _m("new", end=600.0)
    fair = pricing.prob_above(100.05, 100.0, S2, 600)      # ~0.62
    snap = _snap(0.55, 0.57, 0.41, 0.43)         # edge ~4c: Kelly, not the cap, decides
    fv = _fv(fair, S=100.05, tau=600.0)
    empty = BinaryBook("a", data_dir=str(tmp_path / "a"))
    mathbots.kelly(m, snap, fv, empty, KELLY)
    stake_flat = empty.pending[0]["usd"]
    loaded = BinaryBook("b", data_dir=str(tmp_path / "b"))
    for i, c in enumerate(("ETH", "SOL", "XRP")):          # correlated longs already held, same expiry
        loaded.positions[f"o{i}|yes"] = {"side": "yes", "shares": 3000.0, "cost": 1500, "fee": 0, "t": 1,
                                         "venue": "polymarket", "coin": c, "kind": "updown", "label": c,
                                         "end": 600.0, "K": 100.0}
    loaded.cash -= 9000
    mathbots.kelly(m, snap, fv, loaded, KELLY)
    stake_loaded = loaded.pending[0]["usd"] if loaded.pending else 0.0
    assert 10 <= stake_flat < 500 and stake_loaded < 0.5 * stake_flat


def test_touch_already_crossed_is_worth_one():
    fv = {"fair": 1.0, "tau": 3600.0, "S": 101.0, "K": 100.0, "s2": S2, "elapsed": 0.5, "touched": True}
    m = _m(kind="touch")
    for model in ("student_t", "merton"):
        assert mathbots.reprice(fv, m, model)["fair"] == 1.0


def test_merton_keeps_the_live_total_variance(monkeypatch):
    monkeypatch.setattr(feeds, "jump_params", lambda c: {"lam": 3e-4, "diff_share": 0.5, "rms_j": 0.05, "sig_j": 0.05})
    seen = {}
    def spy(S, K, sd2, lam, mu_j, sig_j, tau, tw=0.0):
        seen.update(sd2=sd2, jump_var=lam * sig_j ** 2)
        return 0.5
    monkeypatch.setattr(pricing, "prob_above_merton", spy)
    mathbots.reprice(_fv(0.5), _m(kind="above"), "merton")
    assert seen["sd2"] + seen["jump_var"] == pytest.approx(S2)     # not the 25h sample's rms_j


def test_added_fills_average_fair_and_edge(tmp_path):
    bk, m = BinaryBook("t", data_dir=str(tmp_path), allow_both=True), _m()
    bk.quote(m, "yes", 0.40, 40, {"fair": 0.45, "edge": 0.05}, True)
    bk.on_snapshot(m, _snap(0.38, 0.40, 0.58, 0.60))
    bk.quote(m, "yes", 0.60, 60, {"fair": 0.64, "edge": 0.04}, True)
    bk.on_snapshot(m, _snap(0.58, 0.60, 0.38, 0.40))
    p = bk.positions["m1|yes"]
    assert p["cost"] / p["shares"] == pytest.approx(0.5)            # 100 + 100 shares
    assert p["info"]["fair"] == pytest.approx(0.545) and p["info"]["fair"] > p["cost"] / p["shares"]


def test_touch_direction_is_remembered():
    import run_predmkt
    r = run_predmkt.Runner.__new__(run_predmkt.Runner)
    r.venue, r.strikes = "hyperliquid", {}
    m = {"K": 105.0, "kind": "touch", "start": 0, "end": 1e12, "dur": 86400, "twap_s": 0, "coin": "BTC"}
    prices = iter([100.0, 106.0])
    feeds_spot = feeds.spot_hl
    try:
        feeds.spot_hl = lambda c: next(prices)
        feeds_var = feeds.var_per_s
        feeds.var_per_s = lambda c: S2
        first = r.fair("k", m, 1.0)
        second = r.fair("k", m, 2.0)
    finally:
        feeds.spot_hl, feeds.var_per_s = feeds_spot, feeds_var
    assert not first["touched"] and first["fair"] < 1 and second["touched"] and second["fair"] == 1.0
