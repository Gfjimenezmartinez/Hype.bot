"""
Regression test for the 2026-07-30 cross-script interference bug: running
30_live_executor.py and 54_scalp_trader.py against the SAME wallet
(confirmed real setup -- user runs both in separate terminals on --profile
main) meant adopt_unprotected_positions() had zero concept of "scalp" --
any coin scalp opened had a live SL the instant it filled (bracket_entry is
atomic), so it always looked like "untracked position, already protected"
from 30_live_executor.py's point of view, and got swept into ITS OWN log
(origin="adopted", strategy=None -> read back as "meanrevert"). From there,
manage_open_positions()'s profit ratchet (NOT exempted for adopted
positions, unlike signal-invalidation) could replace scalp's own SL with
one on meanrevert's ratchet parameters, entirely invisible to scalp's own
log/reconcile(). Confirmed actively happening against the real account
before this fix: SUI and PUMP (real open scalp positions) had been adopted
11 times across ~2 hours, and their small scalp P&Ls were being counted in
30_live_executor.py's own win-rate stats as "meanrevert" trades.

Fix: adopt_unprotected_positions() now skips any coin _load_scalp_owned_
coins() reports as still open in scalp's own log entirely -- not adopted,
not logged, not touched.
"""
import importlib

import pandas as pd
import pytest

live_executor = importlib.import_module("30_live_executor")


def test_load_scalp_owned_coins_reads_open_not_closed_rows(tmp_path, monkeypatch):
    monkeypatch.setattr(live_executor, "SUITE_DIR", str(tmp_path))
    scalp_log = tmp_path / "main_scalp_orders_log.csv"
    pd.DataFrame([
        {"ticker": "SUI", "coin": "SUI", "status": "OPEN", "closed": False},
        {"ticker": "PUMP", "coin": "PUMP", "status": "PENDING", "closed": False},
        {"ticker": "XMR", "coin": "XMR", "status": "CLOSED", "closed": True},
        {"ticker": "BTC", "coin": "BTC", "status": "EXPIRED", "closed": False},
    ]).to_csv(scalp_log, index=False)

    coins = live_executor._load_scalp_owned_coins("main")
    assert coins == {"SUI", "PUMP"}


def test_load_scalp_owned_coins_missing_file_returns_empty_set(tmp_path, monkeypatch):
    monkeypatch.setattr(live_executor, "SUITE_DIR", str(tmp_path))
    assert live_executor._load_scalp_owned_coins("main") == set()


def test_adopt_unprotected_positions_never_touches_a_scalp_owned_coin(tmp_path, monkeypatch):
    monkeypatch.setattr(live_executor, "SUITE_DIR", str(tmp_path))
    monkeypatch.setattr(live_executor, "LOG_PATH", str(tmp_path / "live_orders_log.csv"))

    scalp_log = tmp_path / "main_scalp_orders_log.csv"
    pd.DataFrame([
        {"ticker": "SUI", "coin": "SUI", "status": "OPEN", "closed": False},
    ]).to_csv(scalp_log, index=False)

    # Exactly the state that used to trigger a false adoption: an open
    # position on Hyperliquid, a live reduce-only order already resting for
    # it (scalp's own SL), and no row for it in 30_live_executor's own log.
    open_positions = {"SUI": {"side": "LONG", "entry_px": 0.70, "szi": 28.6,
                               "position_value": 20.0, "margin_used": 2.0}}
    open_orders = [{"coin": "SUI", "sz": "28.6", "oid": 12345}]

    def _boom(*a, **kw):
        raise AssertionError("adopt_unprotected_positions must never call the broker for a scalp-owned coin")

    class NoCallBroker:
        stop_loss = _boom
        take_profit = _boom
        cancel_order = _boom
        market_close = _boom
        bracket_entry = _boom

    adopted = live_executor.adopt_unprotected_positions(
        NoCallBroker(), plan_by_coin_meanrevert={}, plan_by_coin_momentum={},
        open_positions=open_positions, open_orders=open_orders, live=False, profile="main")

    assert adopted == [], "SUI must not be adopted -- it belongs to scalp"
    log_df = live_executor._load_log()
    assert log_df.empty or "SUI" not in log_df["coin"].values
