"""
alt_executor.py (2026-10-20): live execution of the alt-strategy packages,
against a fake broker that records every call (no network, no orders).
"""
import time
import types

import pytest

import alt_executor as ax


def _ok(oid=1):
    return {"status": "ok", "response": {"data": {"statuses": [{"resting": {"oid": oid}}]}}}


class FakeBroker:
    def __init__(self, mids, equity=1000.0, spot=None, positions=None, fail_ioc=()):
        self.mids, self.equity = dict(mids), equity
        self.spot = dict(spot or {})
        self.positions = dict(positions or {})
        self.fail_ioc = set(fail_ioc)
        self.calls = []
        self.orders = []
        self.info = types.SimpleNamespace(coin_to_asset={"@142": 10142}, asset_to_sz_decimals={10142: 5})

    def get_equity(self): return self.equity
    def get_live_mids(self): return self.mids
    def get_spot_balances(self): return self.spot
    def get_open_positions(self): return self.positions
    def get_frontend_open_orders(self): return self.orders
    def set_leverage(self, coin, lev): self.calls.append(("lev", coin, lev))
    def get_max_leverage(self, coin): return 20
    def round_size(self, coin, sz): return round(sz, 4)
    def register_spot_market(self, pair): return {"base": "UBTC", "base_sz_decimals": 5}

    def ioc_order(self, coin, is_buy, sz, ref_px, slippage=0.005, reduce_only=False):
        self.calls.append(("ioc", coin, is_buy, sz))
        if coin in self.fail_ioc:
            raise RuntimeError("rejected")
        if not coin.startswith("@"):
            self.positions[coin] = {"szi": sz if is_buy else -sz}
        return sz, ref_px

    def stop_loss(self, coin, closing_is_buy, sz, trig):
        self.calls.append(("stop", coin, closing_is_buy, sz, round(trig, 6)))
        return _ok(77)

    def market_close(self, coin, sz=None):
        self.calls.append(("close", coin))
        if coin not in self.positions:
            raise RuntimeError(f"market_close({coin}): no open position found to close")
        del self.positions[coin]

    def cancel_order(self, coin, oid): self.calls.append(("cancel", coin, oid))

    def stop_entry(self, coin, is_buy, sz, trig):
        self.calls.append(("stop_entry", coin, is_buy, sz, trig))
        return _ok(len(self.calls))

    fail_tp = False

    def take_profit(self, coin, closing_is_buy, sz, trig):
        self.calls.append(("tp", coin, closing_is_buy, sz, round(trig, 6)))
        if self.fail_tp:
            raise RuntimeError("tp rejected")
        return _ok(88)


@pytest.fixture(autouse=True)
def _disabled_strategies_still_tested(monkeypatch):
    # pairs (64, replaced by peer_pairs) and vol_breakout are off live since
    # 10/29, but their execution paths are kept for re-enabling -- so keep
    # exercising them here.
    monkeypatch.setitem(ax.LIVE_ENABLED, "pairs", True)
    monkeypatch.setitem(ax.LIVE_ENABLED, "vol_breakout", True)


PAIR_SIG = {"strategy": "pairs", "signal_type": "kalman_spread", "key": "ETH/BTC", "direction": "LONG_SPREAD",
            "legs": [{"market": "ETH", "side": "BUY", "weight": 1.0}, {"market": "BTC", "side": "SELL", "weight": 0.7}],
            "entry": -0.42, "sl": -0.45, "tp": -0.40, "beta": 0.7}
MIDS = {"ETH": 2500.0, "BTC": 83000.0, "SOL": 106.0, "@142": 83000.0}


def _vbo(key="SOL"):
    return {"strategy": "vol_breakout", "key": key, "direction": "OCO",
            "legs": [{"market": key, "side": "BUY_STOP"}, {"market": key, "side": "SELL_STOP"}],
            "box_hi": 108.0, "box_lo": 104.0, "sl": 106.0, "tp_long": 112.0, "tp_short": 100.0,
            "entry_valid_h": 24, "hold_h": 48}


# ── sizing ──────────────────────────────────────────────────────────────

def test_pairs_sized_from_risk_and_hedge_ratio():
    legs, why = ax.plan_package(PAIR_SIG, equity=1000, spot_usdc=0, mids=MIDS)
    a, b = legs
    assert a["is_buy"] and not b["is_buy"]
    # $5 risk over a 0.03 spread stop -> $166.67 of ETH, capped so A+B <= 50% equity
    assert a["notional"] == pytest.approx(min(5 / 0.03, 500 / 1.7))
    assert b["notional"] == pytest.approx(a["notional"] * 0.7)


def test_vbo_sized_from_box_and_refuses_when_already_broken_out():
    legs, _ = ax.plan_package(_vbo(), 1000, 0, MIDS)
    assert legs[0]["notional"] == pytest.approx(5 / (2 / 108))
    legs, why = ax.plan_package(_vbo(), 1000, 0, {**MIDS, "SOL": 109.0})
    assert legs is None and "outside" in why


def test_carry_never_opens_without_spot_usdc():
    sig = {"strategy": "funding_carry", "key": "BTC", "direction": "LONG_SPOT_SHORT_PERP",
           "legs": [{"market": "@142", "side": "BUY"}, {"market": "BTC", "side": "SELL"}]}
    legs, why = ax.plan_package(sig, 1000, spot_usdc=3.0, mids=MIDS)
    assert legs is None and "spot USDC" in why
    legs, _ = ax.plan_package(sig, 1000, spot_usdc=100.0, mids=MIDS)
    assert legs[0]["kind"] == "spot" and legs[0]["notional"] == pytest.approx(95.0)


def test_lst_skipped_on_a_thin_book():
    sig = {"strategy": "lst_arb", "key": "KHYPE", "direction": "LONG_LST_SHORT_HYPE", "tradeable": False,
           "spot_day_vlm": 12000, "legs": [{"market": "@336", "side": "BUY"}, {"market": "HYPE", "side": "SELL"}]}
    legs, why = ax.plan_package(sig, 1000, 500, MIDS)
    assert legs is None and "thin" in why


def test_tiny_account_refuses_sub_minimum_legs():
    legs, why = ax.plan_package(PAIR_SIG, equity=20, spot_usdc=0, mids=MIDS)
    assert legs is None and "$10" in why


# ── entry ───────────────────────────────────────────────────────────────

def test_second_leg_failure_unwinds_the_first():
    b = FakeBroker(MIDS, fail_ioc={"BTC"})
    legs, _ = ax.plan_package(PAIR_SIG, 1000, 0, MIDS)
    assert ax.open_legs(b, "pairs", legs, MIDS) is None
    assert ("close", "ETH") in b.calls and "ETH" not in b.positions
    assert not any(c[0] == "stop" for c in b.calls)


def test_successful_pair_gets_backstop_stops_on_both_legs():
    b = FakeBroker(MIDS)
    legs, _ = ax.plan_package(PAIR_SIG, 1000, 0, MIDS)
    done = ax.open_legs(b, "pairs", legs, MIDS)
    stops = [c for c in b.calls if c[0] == "stop"]
    assert len(done) == 2 and len(stops) == 2
    eth_stop = next(s for s in stops if s[1] == "ETH")
    assert eth_stop[2] is False and eth_stop[4] == pytest.approx(2500 * 0.92)   # long leg: sell stop 8% below
    btc_stop = next(s for s in stops if s[1] == "BTC")
    assert btc_stop[2] is True and btc_stop[4] == pytest.approx(83000 * 1.08)
    assert ("lev", "ETH", 3) in b.calls


def test_open_from_signals_respects_busy_coins_and_dry_run():
    b = FakeBroker(MIDS)
    assert ax.open_from_signals(b, [PAIR_SIG], live=True, busy_coins={"BTC"}) == []
    assert ax.open_from_signals(b, [PAIR_SIG], live=False, busy_coins=set()) == []
    assert not any(c[0] in ("ioc", "stop") for c in b.calls)


def test_open_from_signals_live_records_package_and_owns_coins():
    b = FakeBroker(MIDS)
    opened = ax.open_from_signals(b, [PAIR_SIG], live=True, busy_coins=set())
    assert len(opened) == 1 and ax.owned_coins() == {"ETH", "BTC"}
    # the same coins can't be used twice
    assert ax.open_from_signals(b, [PAIR_SIG], live=True, busy_coins=set()) == []


def test_total_gross_cap():
    b = FakeBroker(MIDS)
    sig2 = {**PAIR_SIG, "key": "SOL/ETH",
            "legs": [{"market": "SOL", "side": "BUY"}, {"market": "LINK", "side": "SELL"}]}
    b.mids["LINK"] = 12.0
    ax.TOTAL_MAX_GROSS_PCT, old = 0.3, ax.TOTAL_MAX_GROSS_PCT
    try:
        assert len(ax.open_from_signals(b, [PAIR_SIG, sig2], live=True, busy_coins=set())) == 1
    finally:
        ax.TOTAL_MAX_GROSS_PCT = old


def test_vbo_arms_two_plain_stop_entries():
    """No SL/TP children at arm time -- Hyperliquid rejects them on a
    trigger parent ("Main order cannot be trigger order", 10/20-10/22)."""
    b = FakeBroker(MIDS)
    opened = ax.open_from_signals(b, [_vbo()], live=True, busy_coins=set())
    entries = [c for c in b.calls if c[0] == "stop_entry"]
    assert opened[0]["status"] == "ARMED" and len(entries) == 2
    assert {e[4] for e in entries} == {108.0, 104.0}
    assert not any(c[0] in ("stop", "tp") for c in b.calls)
    buy_leg = next(l for l in opened[0]["legs"] if l["is_buy"])
    assert (buy_leg["sl"], buy_leg["tp"]) == (106.0, 112.0)


# ── management ──────────────────────────────────────────────────────────

def _open_pair(b):
    return ax.open_from_signals(b, [PAIR_SIG], live=True, busy_coins=set())[0]


def test_leg_lost_closes_the_other_leg():
    b = FakeBroker(MIDS)
    _open_pair(b)
    del b.positions["BTC"]                    # BTC leg stopped out
    ax.manage(b, live=True)
    p = ax.load_state()["packages"][0]
    assert p["status"] == "CLOSED" and "BTC" in p["close_reason"]
    assert "ETH" not in b.positions


def test_pair_target_closes_package():
    b = FakeBroker(MIDS)
    _open_pair(b)
    import math
    # move ETH up until log(ETH) - 0.7*log(BTC) >= tp (-0.40)
    b.mids["ETH"] = math.exp(-0.39 + 0.7 * math.log(83000))
    ax.manage(b, live=True)
    p = ax.load_state()["packages"][0]
    assert p["status"] == "CLOSED" and "target" in p["close_reason"]


def test_relative_move_stop_and_hold():
    b = FakeBroker(MIDS)
    sig = {**PAIR_SIG, "signal_type": "relative_move", "direction": "SHORT_SPREAD", "entry": 0.03, "sl": 0.055,
           "hold_h": 120, "legs": [{"market": "ETH", "side": "SELL"}, {"market": "BTC", "side": "BUY"}]}
    ax.open_from_signals(b, [sig], live=True, busy_coins=set())
    ax.manage(b, live=True)
    assert ax.load_state()["packages"][0]["status"] == "OPEN"     # nothing moved
    b.mids["ETH"] *= 1.03                                          # gap widens another 3% > 2.5%
    ax.manage(b, live=True)
    assert "widened" in ax.load_state()["packages"][0]["close_reason"]


def test_failed_close_marks_broken_and_retries():
    b = FakeBroker(MIDS)
    _open_pair(b)
    del b.positions["BTC"]
    real = b.market_close
    b.market_close = lambda coin, sz=None: (_ for _ in ()).throw(RuntimeError("api down"))
    ax.manage(b, live=True)
    assert ax.load_state()["packages"][0]["status"] == "BROKEN"
    b.market_close = real
    ax.manage(b, live=True)
    assert ax.load_state()["packages"][0]["status"] == "CLOSED"


def test_vbo_fill_cancels_the_opposite_entry_then_closes_on_sl():
    b = FakeBroker(MIDS)
    ax.open_from_signals(b, [_vbo()], live=True, busy_coins=set())
    b.positions["SOL"] = {"szi": 1.5}
    b.orders = [{"coin": "SOL", "oid": 900, "side": "A", "reduceOnly": False},     # untriggered sell entry
                {"coin": "SOL", "oid": 901, "side": "A", "reduceOnly": True}]      # the long's own SL child
    ax.manage(b, live=True)
    p = ax.load_state()["packages"][0]
    assert p["status"] == "FILLED" and p["fill_side"] == "LONG"
    assert ("cancel", "SOL", 900) in b.calls and ("cancel", "SOL", 901) not in b.calls
    # protection placed right after the fill, sized to the real position
    assert ("stop", "SOL", False, 1.5, 106.0) in b.calls and ("tp", "SOL", False, 1.5, 112.0) in b.calls
    assert p["protected"] is True
    del b.positions["SOL"]
    ax.manage(b, live=True)
    assert ax.load_state()["packages"][0]["close_reason"] == "SL/TP hit"


def test_vbo_expires_untriggered():
    b = FakeBroker(MIDS)
    ax.open_from_signals(b, [_vbo()], live=True, busy_coins=set())
    st = ax.load_state()
    st["packages"][0]["opened_at"] = time.time() - 25 * 3600
    ax.save_state(st)
    b.orders = [{"coin": "SOL", "oid": 5, "side": "B", "reduceOnly": False}]
    ax.manage(b, live=True)
    p = ax.load_state()["packages"][0]
    assert p["status"] == "CLOSED" and p["close_reason"] == "never triggered" and ("cancel", "SOL", 5) in b.calls


def test_dry_run_manage_never_closes():
    b = FakeBroker(MIDS)
    _open_pair(b)
    del b.positions["BTC"]
    ax.manage(b, live=False)
    assert ax.load_state()["packages"][0]["status"] == "OPEN"
    assert ("close", "ETH") not in b.calls


def test_suite_uses_isolated_state_file():
    assert "pytest" in ax._state_path("main").lower() or "tmp" in ax._state_path("main").lower()


def test_package_pnl_attributes_only_its_own_window_and_coins():
    import alt_pnl_report as rep
    pkg = {"strategy": "funding_carry", "opened_at": 1000.0, "closed_at": 2000.0,
           "legs": [{"market": "@142", "kind": "spot"}, {"market": "BTC", "kind": "perp"}]}
    fills = [
        {"coin": "@142", "time": 1_000_500, "side": "B", "sz": "0.001", "px": "80000", "fee": "0.05"},   # buy $80
        {"coin": "@142", "time": 1_999_000, "side": "A", "sz": "0.001", "px": "81000", "fee": "0.05"},   # sell $81
        {"coin": "BTC", "time": 1_999_000, "closedPnl": "-0.90", "fee": "0.04"},
        {"coin": "BTC", "time": 5_000_000, "closedPnl": "50", "fee": "0"},       # later trade, not this package
        {"coin": "ETH", "time": 1_500_000, "closedPnl": "9", "fee": "0"},        # other coin
    ]
    funding = [{"time": 1_500_000, "delta": {"coin": "BTC", "usdc": "0.30"}},
               {"time": 1_500_000, "delta": {"coin": "ETH", "usdc": "5"}}]
    r = rep.package_pnl(pkg, fills, funding)
    assert r["funding"] == pytest.approx(0.30)
    assert r["pnl"] == pytest.approx((81 - 80) - 0.10 + (-0.90 - 0.04) + 0.30)


def test_closed_package_summary_reports_only_executed_alt_trades(monkeypatch):
    import alt_pnl_report as rep
    executed = {"strategy": "short_squeeze", "opened_at": 1000.0, "closed_at": 2000.0,
                "status": "CLOSED", "close_reason": "SL/TP hit",
                "legs": [{"market": "JUP", "kind": "perp"}]}
    untriggered = {"strategy": "short_squeeze", "opened_at": 1100.0, "closed_at": 2100.0,
                   "status": "CLOSED", "close_reason": "never triggered",
                   "legs": [{"market": "DOGE", "kind": "perp"}]}
    monkeypatch.setattr(rep.alt_executor, "load_state",
                        lambda profile: {"packages": [executed, untriggered]})
    monkeypatch.setattr(rep, "_address", lambda profile: "account")
    monkeypatch.setattr(rep, "_fills", lambda address, start: [
        {"coin": "JUP", "time": 1_000_500, "closedPnl": "-1.59", "fee": "0.02"},
        {"coin": "JUP", "time": 1_999_000, "closedPnl": "0", "fee": "0.016"},
    ])
    monkeypatch.setattr(rep.data, "info", lambda request: [])

    summary = rep.closed_package_summary("main")

    assert summary == {
        "n_trades": 1,
        "n_wins": 0,
        "total_pnl": pytest.approx(-1.626),
        "fees": pytest.approx(0.036),
        "funding": 0.0,
    }


def test_vbo_short_fill_protection_and_retry_until_both_on():
    b = FakeBroker(MIDS)
    ax.open_from_signals(b, [_vbo()], live=True, busy_coins=set())
    b.positions["SOL"] = {"szi": -2.0}
    b.fail_tp = True
    alerts = []
    ax.manage(b, live=True, alert=alerts.append)
    p = ax.load_state()["packages"][0]
    assert p["fill_side"] == "SHORT" and p["protected"] is False
    assert ("stop", "SOL", True, 2.0, 106.0) in b.calls             # short: buy-side SL at box mid
    assert any("NO TP" in a for a in alerts)
    b.fail_tp = False
    b.calls.clear()
    ax.manage(b, live=True, alert=alerts.append)
    p = ax.load_state()["packages"][0]
    assert p["protected"] is True
    assert ("tp", "SOL", True, 2.0, 100.0) in b.calls
    assert not any(c[0] == "stop" for c in b.calls)                 # SL already on -- not duplicated
    b.calls.clear()
    ax.manage(b, live=True)
    assert not any(c[0] in ("stop", "tp") for c in b.calls)         # fully protected -- nothing more


def test_vbo_dry_run_fill_places_nothing():
    b = FakeBroker(MIDS)
    ax.open_from_signals(b, [_vbo()], live=True, busy_coins=set())
    b.positions["SOL"] = {"szi": 1.5}
    ax.manage(b, live=False)
    assert not any(c[0] in ("stop", "tp", "cancel") for c in b.calls)


def test_rejected_backstop_stop_raises_so_caller_alerts():
    # 2026-11-06 audit: a rejected backstop used to return None silently.
    class B:
        def stop_loss(self, *a):
            return {"status": "ok", "response": {"data": {"statuses": [{"error": "too far"}]}}}
    strat = next(iter(ax.CATASTROPHIC_STOP_PCT))
    leg = {"kind": "perp", "market": "BTC", "is_buy": True, "size": 1.0, "entry_px": 100.0}
    with pytest.raises(RuntimeError):
        ax._protect(B(), strat, leg)


# ── trade ledger (alt_pnl_report.update_ledger, called by manage()) ──────

def _closed_squeeze(pid="p1", closed_at=2000.0):
    return {"id": pid, "strategy": "short_squeeze", "signal_type": None, "key": "JUP", "direction": "LONG",
            "opened_at": 1000.0, "filled_at": 1500.0, "fill_side": "LONG", "closed_at": closed_at,
            "status": "CLOSED", "close_reason": "SL/TP hit",
            "params": {"box_lo": 0.24, "box_hi": 0.26, "box_width_pct": 8.3, "crowd_pctile": 0.91,
                       "crowding_source": "funding", "hold_h": 48},
            "legs": [{"market": "JUP", "kind": "perp", "is_buy": True, "size": 100.0, "entry_px": 0.26,
                      "sl": 0.25, "tp": 0.28}]}


def _read_ledger(rep):
    import csv
    with open(rep._ledger_path("main"), newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def test_ledger_logs_an_alt_package_once_with_exit_and_method(monkeypatch):
    import alt_pnl_report as rep
    untriggered = dict(_closed_squeeze("p2"), close_reason="never triggered")
    monkeypatch.setattr(rep.alt_executor, "load_state",
                        lambda profile: {"packages": [_closed_squeeze(), untriggered]})
    fills = [{"coin": "JUP", "time": 1_500_500, "side": "B", "dir": "Open Long", "sz": "100", "px": "0.26",
              "closedPnl": "0", "fee": "0.01"},
             {"coin": "JUP", "time": 1_999_000, "side": "A", "dir": "Close Long", "sz": "100", "px": "0.2501",
              "closedPnl": "-0.99", "fee": "0.01"}]

    rows = rep.update_ledger("main", fills=fills, funding=[], now=5000.0)
    assert [r["trade_id"] for r in rows] == ["alt:p1"]
    r = rows[0]
    assert r["book"] == "alt" and r["result"] == "LOSS" and r["pnl"] == pytest.approx(-1.01)
    assert r["exit_px"] == pytest.approx(0.2501) and r["exit_type"] == "stop loss"
    assert r["risk_usd"] == pytest.approx(1.0) and r["r_multiple"] == pytest.approx(-1.01)
    assert "Crowded-short breakout" in r["method"] and "box 0.24-0.26" in r["setup"]
    assert rep.update_ledger("main", fills=fills, funding=[], now=5000.0) == []   # already logged
    assert [x["trade_id"] for x in _read_ledger(rep)] == ["alt:p1"]


def test_ledger_waits_for_alt_fills_then_logs_with_a_note(monkeypatch):
    import alt_pnl_report as rep
    monkeypatch.setattr(rep.alt_executor, "load_state", lambda profile: {"packages": [_closed_squeeze()]})
    assert rep.update_ledger("main", fills=[], funding=[], now=2000.0 + 60) == []
    rows = rep.update_ledger("main", fills=[], funding=[], now=2000.0 + rep.LEDGER_FILL_WAIT_S + 1)
    assert len(rows) == 1 and rows[0]["note"]


_ORDER_COLS = ["timestamp", "ticker", "direction", "entry_price", "size", "sl1", "tp1", "tp2", "status",
               "detail", "closed", "exit_price", "realized_pnl", "exit_time", "regime", "strategy",
               "signal_type", "fees_paid"]


def _orders_log(rep, rows):
    import pandas as pd
    pd.DataFrame(rows, columns=_ORDER_COLS).to_csv(rep._orders_log_path("main"), index=False)


def test_ledger_logs_main_book_trades_since_the_clean_epoch(monkeypatch):
    import alt_pnl_report as rep
    from data_epochs import CLEAN_DATA_START
    monkeypatch.setattr(rep.alt_executor, "load_state", lambda profile: {"packages": []})
    before = "2026-01-01T00:00:00"
    assert before < CLEAN_DATA_START
    _orders_log(rep, [
        # TP2 hit on a meanrevert long
        ["2099-01-01T00:00:00", "ARB", "LONG", 1.00, 10, 0.95, 1.05, 1.10, "PLACED", "bracket filled",
         True, 1.10, 1.00, "2099-01-01T05:00:00", "Mean-Revert", "meanrevert", "", 0.02],
        # momentum short force-closed on news
        ["2099-01-02T00:00:00", "BTC", "SHORT", 100.0, 1, 103.0, 97.0, 95.0, "PLACED",
         "force-closed: adverse news: bullish headline", True, 99.0, 1.0, "2099-01-02T02:00:00", "",
         "momentum", "daily_breakout", 0.05],
        # still open -> not a trade yet
        ["2099-01-03T00:00:00", "SOL", "LONG", 10.0, 1, 9.5, 10.5, 11.0, "PLACED", "", False, "", "", "",
         "", "meanrevert", "", ""],
        # before the clean epoch -> excluded
        [before, "ETH", "LONG", 10.0, 1, 9.5, 10.5, 11.0, "PLACED", "", True, 11.0, 1.0, before,
         "", "meanrevert", "", 0.0],
    ])
    now = 4102444800.0 + 10 ** 6
    rows = rep.update_ledger("main", now=now)
    assert [r["key"] for r in rows] == ["ARB", "BTC"]
    arb, btc = rows
    assert arb["exit_type"] == "take profit 2" and arb["pnl"] == pytest.approx(0.98)
    assert arb["r_multiple"] == pytest.approx(0.98 / 0.5, abs=0.01) and "Regime planner" in arb["method"]
    assert btc["exit_type"] == "force-close: adverse news" and btc["result"] == "WIN"
    assert "Daily breakout" in btc["method"]
    assert rep.update_ledger("main", now=now) == []


def test_ledger_waits_for_main_book_fees(monkeypatch):
    import pandas as pd
    import alt_pnl_report as rep
    monkeypatch.setattr(rep.alt_executor, "load_state", lambda profile: {"packages": []})
    _orders_log(rep, [["2099-01-01T00:00:00", "ARB", "LONG", 1.0, 10, 0.95, 1.05, 1.10, "PLACED", "",
                       True, 1.05, 0.5, "2099-01-01T05:00:00", "", "meanrevert", "", ""]])
    closed = pd.Timestamp("2099-01-01T05:00:00").timestamp()
    assert rep.update_ledger("main", now=closed + 60) == []
    rows = rep.update_ledger("main", now=closed + rep.LEDGER_FILL_WAIT_S + 1)
    assert len(rows) == 1 and "gross" in rows[0]["note"]


def test_manage_logs_a_breakout_closed_by_its_sl(monkeypatch):
    import os
    import alt_pnl_report as rep
    monkeypatch.setattr(rep, "_address", lambda profile: "account")
    monkeypatch.setattr(rep, "_fills", lambda address, start: [
        {"coin": "SOL", "time": int(time.time() * 1000), "side": "A", "dir": "Close Long", "sz": "1.5",
         "px": "106.0", "closedPnl": "-0.60", "fee": "0.02"}])
    monkeypatch.setattr(rep.data, "info", lambda request: [])
    b = FakeBroker(MIDS)
    ax.open_from_signals(b, [_vbo()], live=True, busy_coins=set())
    b.positions["SOL"] = {"szi": 1.5}
    ax.manage(b, live=True)
    assert not os.path.exists(rep._ledger_path("main"))   # filled, not closed: nothing yet
    del b.positions["SOL"]
    ax.manage(b, live=True)
    rows = _read_ledger(rep)
    assert len(rows) == 1 and rows[0]["key"] == "SOL" and rows[0]["result"] == "LOSS"
    assert rows[0]["exit_type"] == "stop loss" and "Volatility-squeeze breakout" in rows[0]["method"]


def test_manage_survives_a_ledger_failure(capsys):
    b = FakeBroker(MIDS)
    ax.save_state({"packages": [_closed_squeeze()]})
    ax.manage(b, live=True)          # pending package -> conftest's _address raises -> caught
    assert "trade ledger update failed" in capsys.readouterr().out


def test_ledger_uses_the_entry_stop_when_the_bot_moved_it(monkeypatch):
    """Ratchet/breakeven overwrite sl1 in the order log; R must come from the
    entry-time stop, and the exit must read as a locked-in profit, not a loss."""
    import pandas as pd
    import alt_pnl_report as rep
    monkeypatch.setattr(rep.alt_executor, "load_state", lambda profile: {"packages": []})
    _orders_log(rep, [["2099-01-01T00:00:00", "JUP", "LONG", 0.254, 100, 0.2602, 0.2716, 0.28, "PLACED",
                       "profit ratchet: SL moved to 0.2602", True, 0.2601, 0.61, "2099-01-01T05:00:00",
                       "Mean-Revert", "meanrevert", "", 0.01]])
    pd.DataFrame([{"timestamp": "2099-01-01T00:00:01", "ticker": "JUP", "direction": "LONG",
                   "entry": 0.254, "sl1": 0.244}]).to_csv(rep._entry_stops_path("main"), index=False)
    (r,) = rep.update_ledger("main", now=4102444800.0 + 10 ** 6)
    assert r["exit_type"] == "ratcheted stop (profit locked)" and r["result"] == "WIN"
    assert r["stop_px"] == pytest.approx(0.244) and r["final_stop_px"] == pytest.approx(0.2602)
    assert r["r_multiple"] == pytest.approx(0.60 / 1.0, abs=0.01)


def test_ledger_stays_grouped_by_asset_most_traded_first(monkeypatch):
    import alt_pnl_report as rep
    monkeypatch.setattr(rep.alt_executor, "load_state", lambda profile: {"packages": []})
    row = ["PLACED", "", True]
    _orders_log(rep, [
        ["2099-01-01T00:00:00", "ARB", "LONG", 1.0, 10, 0.95, 1.05, 1.10, *row, 1.05, 0.5, "2099-01-01T01:00:00", "", "meanrevert", "", 0.0],
        ["2099-01-02T00:00:00", "JUP", "LONG", 1.0, 10, 0.95, 1.05, 1.10, *row, 1.05, 0.5, "2099-01-02T01:00:00", "", "meanrevert", "", 0.0],
        ["2099-01-03T00:00:00", "ARB", "LONG", 1.0, 10, 0.95, 1.05, 1.10, *row, 0.95, -0.5, "2099-01-03T01:00:00", "", "meanrevert", "", 0.0],
    ])
    now = 4102444800.0 + 10 ** 6
    rep.update_ledger("main", now=now)
    assert [r["key"] for r in _read_ledger(rep)] == ["ARB", "ARB", "JUP"]
    _orders_log(rep, [
        ["2099-01-01T00:00:00", "ARB", "LONG", 1.0, 10, 0.95, 1.05, 1.10, *row, 1.05, 0.5, "2099-01-01T01:00:00", "", "meanrevert", "", 0.0],
        ["2099-01-02T00:00:00", "JUP", "LONG", 1.0, 10, 0.95, 1.05, 1.10, *row, 1.05, 0.5, "2099-01-02T01:00:00", "", "meanrevert", "", 0.0],
        ["2099-01-03T00:00:00", "ARB", "LONG", 1.0, 10, 0.95, 1.05, 1.10, *row, 0.95, -0.5, "2099-01-03T01:00:00", "", "meanrevert", "", 0.0],
        ["2099-01-04T00:00:00", "JUP", "LONG", 1.0, 10, 0.95, 1.05, 1.10, *row, 1.05, 0.5, "2099-01-04T01:00:00", "", "meanrevert", "", 0.0],
        ["2099-01-05T00:00:00", "JUP", "LONG", 1.0, 10, 0.95, 1.05, 1.10, *row, 1.05, 0.5, "2099-01-05T01:00:00", "", "meanrevert", "", 0.0],
    ])
    rep.update_ledger("main", now=now)     # new JUP trades: JUP now leads, its rows together
    got = _read_ledger(rep)
    assert [r["key"] for r in got] == ["JUP", "JUP", "JUP", "ARB", "ARB"]
    assert [r["closed_utc"][:10] for r in got[:3]] == ["2099-01-02", "2099-01-04", "2099-01-05"]
