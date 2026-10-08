"""
Regression test for SIGNAL_INVALIDATION_EXEMPT_TICKERS (30_live_executor.py)
-- 2026-10-02, explicit user request after KBONK's meanrevert SHORT got
force-closed by signal invalidation "multiple times", each near breakeven
(so the existing "don't force-close a winner" guard never applied) right
before the real move continued favorably. Real instance: reopened 16:53,
tranche 2 filled 17:43, closed 17:44:39 for +$0.75, then KBONK fell another
~5-6% over the next 45 minutes. KBONK is now permanently exempt from the
signal-invalidation close specifically -- its own SL/TP and the profit
ratchet still fully manage it, same as the adopted/momentum/news
exemptions already in this same block.

DASH joined the same allowlist the same day for the identical reason: its
own log shows two near-identical closes (2026-09-29 14:34->15:59, -$0.48;
17:05->17:08, -$0.04), neither at its sl1/tp1 levels, both the same
proactive signal-invalidation close as KBONK's.

No live network -- broker is a fake stub; sl_oid is left unset on both
rows so execution falls through to `continue` right after the
invalidation check, keeping the test isolated to that one block (not the
profit-ratchet machinery further down, which has its own dedicated tests).
"""
import importlib

import numpy as np
import pandas as pd
import pytest

live_executor = importlib.import_module("30_live_executor")


class _FakeBroker:
    def __init__(self):
        self.market_close_calls = []

    def market_close(self, coin):
        self.market_close_calls.append(coin)

    def cancel_order(self, coin, oid):
        pass

    def get_fills_since(self, coin, since_ms):
        return []   # _finalize_forced_close best-effort no-ops on empty fills


def _row(ticker, coin, direction="SHORT"):
    # Recent timestamp, not a fixed date (2026-10-07): a fixed 10/02 date started
    # tripping the stale-thesis time-stop once wall-clock time moved past its
    # threshold, so these tests silently stopped exercising signal invalidation.
    ts = (live_executor._utc_now_naive() - pd.Timedelta(hours=1)).isoformat()
    return {"timestamp": ts, "mode": "LIVE", "ticker": ticker,
            "coin": coin, "direction": direction, "leverage": 2.9, "entry_price": 0.0039,
            "size": 100000.0, "sl1": np.nan, "tp1": np.nan, "tp2": np.nan,
            "status": "SL_ONLY", "detail": "", "closed": False, "strategy": "meanrevert",
            "origin": "bot_entry", "conviction": 0.6, "sl_oid": np.nan}


def _isolate_log(tmp_path, monkeypatch, rows):
    log_path = str(tmp_path / "orders_log.csv")
    monkeypatch.setattr(live_executor, "LOG_PATH", log_path)
    pd.DataFrame(rows).to_csv(log_path, index=False)
    monkeypatch.setattr(live_executor.news_feed, "get_position_news_signal",
                        lambda ticker, direction: {"adverse": False, "favorable": False,
                                                   "severity": None, "reason": ""})


@pytest.mark.parametrize("ticker,coin", [("KBONK", "kBONK"), ("DASH", "DASH"), ("USELESS", "USELESS")])
def test_exempt_ticker_is_not_force_closed_on_signal_flip(tmp_path, monkeypatch, ticker, coin):
    rows = [_row(ticker, coin, direction="SHORT")]
    _isolate_log(tmp_path, monkeypatch, rows)
    broker = _FakeBroker()
    open_positions = {coin: {"side": "SHORT", "unrealized_pnl": 0.0,
                              "margin_used": 50.0, "szi": -100000.0}}
    # Fresh signal disagrees with the held SHORT -- would trigger invalidation
    # for any non-exempt ticker at breakeven.
    plan_direction_by_coin_by_strategy = {"meanrevert": {coin: "LONG"}}
    live_executor.manage_open_positions(
        broker, plan_direction_by_coin_by_strategy, ratchet_params_by_strategy={},
        open_positions=open_positions, open_orders=[], live=True)
    assert broker.market_close_calls == []


def test_non_exempt_ticker_with_same_shape_still_gets_closed(tmp_path, monkeypatch):
    # Control: identical setup, different ticker/coin -- confirms the
    # signal-invalidation mechanism itself is still live and this isn't a
    # fixture that just never triggers it.
    rows = [_row("SOMECOIN", "SOMECOIN", direction="SHORT")]
    _isolate_log(tmp_path, monkeypatch, rows)
    broker = _FakeBroker()
    open_positions = {"SOMECOIN": {"side": "SHORT", "unrealized_pnl": 0.0,
                                    "margin_used": 50.0, "szi": -100000.0}}
    plan_direction_by_coin_by_strategy = {"meanrevert": {"SOMECOIN": "LONG"}}
    live_executor.manage_open_positions(
        broker, plan_direction_by_coin_by_strategy, ratchet_params_by_strategy={},
        open_positions=open_positions, open_orders=[], live=True)
    assert broker.market_close_calls == ["SOMECOIN"]


def test_exempt_ticker_still_left_alone_even_at_a_loss(tmp_path, monkeypatch):
    # The exemption is unconditional (unlike the "don't close a winner"
    # guard) -- KBONK stays open on a signal flip even while losing, since
    # its own SL is what's meant to cut a real loser, not this check.
    rows = [_row("KBONK", "kBONK", direction="SHORT")]
    _isolate_log(tmp_path, monkeypatch, rows)
    broker = _FakeBroker()
    open_positions = {"kBONK": {"side": "SHORT", "unrealized_pnl": -5.0,
                                 "margin_used": 50.0, "szi": -100000.0}}
    plan_direction_by_coin_by_strategy = {"meanrevert": {"kBONK": "LONG"}}
    live_executor.manage_open_positions(
        broker, plan_direction_by_coin_by_strategy, ratchet_params_by_strategy={},
        open_positions=open_positions, open_orders=[], live=True)
    assert broker.market_close_calls == []


def test_faded_signal_no_trade_does_not_force_close(tmp_path, monkeypatch):
    # 2026-10-08: only a reversal invalidates; "NO TRADE" (faded) rides to SL/TP.
    rows = [_row("SOMECOIN", "SOMECOIN", direction="SHORT")]
    _isolate_log(tmp_path, monkeypatch, rows)
    broker = _FakeBroker()
    open_positions = {"SOMECOIN": {"side": "SHORT", "unrealized_pnl": -1.0,
                                    "margin_used": 50.0, "szi": -100000.0}}
    live_executor.manage_open_positions(
        broker, {"meanrevert": {"SOMECOIN": "NO TRADE"}}, ratchet_params_by_strategy={},
        open_positions=open_positions, open_orders=[], live=True)
    assert broker.market_close_calls == []
