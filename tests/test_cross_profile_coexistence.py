"""
Regression test for the 2026-07-31 cross-profile collision bug: discovered
config.aggressive.json and config.json point at the SAME real Hyperliquid
account (explicit user choice -- tracking two separate wallets was too much
overhead). 30_live_executor.py's --profile runs had zero awareness of each
other, so adopt_unprotected_positions() treated a sibling profile's own
open position (e.g. aggressive's AAVE, opened via tranche-averaging) as
"untracked, has some resting orders, assume protected" -- grabbed a
non-protective order (aggressive's own tranche-2 entry limit) as its
tracked sl_oid, marked it SL_ONLY with no TP, and would have fought over
ratchet/invalidation-close with aggressive's own management on a later
cycle. Confirmed bidirectionally on real data: main wrongly adopted
aggressive's AAVE and ADA; aggressive wrongly adopted main's already-
protected NEAR and BNB. Same collision class _load_scout_owned_coins()/
_load_news_owned_coins() already guard against for their own standalone
bots -- this is the same fix between two of THIS file's own --profile
runs.
"""
import importlib
import json
from datetime import datetime, timedelta

import pandas as pd
import pytest

live_executor = importlib.import_module("30_live_executor")


class _FakeBroker:
    """account_address keyed by profile name -- 'main' and 'aggressive'
    share one address (mirrors the real discovered setup), 'conservative'
    is genuinely separate, 'broken' always raises on construction (mirrors
    a missing/bad config file)."""
    _ADDRESSES = {"main": "0xSHARED", "aggressive": "0xSHARED", "conservative": "0xSEPARATE"}

    def __init__(self, profile):
        if profile == "broken":
            raise RuntimeError("no config file")
        self.profile = profile
        self.account_address = self._ADDRESSES.get(profile, "0xUNKNOWN")


def test_load_other_profile_owned_coins_only_reads_same_account_profiles(tmp_path, monkeypatch):
    monkeypatch.setattr(live_executor, "SUITE_DIR", str(tmp_path))
    monkeypatch.setattr("hyperliquid_broker.HyperliquidBroker", _FakeBroker)

    # aggressive shares main's account -- its open row must be picked up.
    pd.DataFrame([
        {"coin": "AAVE", "status": "SL_ONLY", "closed": False},
        {"coin": "OLDCOIN", "status": "PLACED", "closed": True},   # closed -- must NOT count
    ]).to_csv(tmp_path / "aggressive_orders_log.csv", index=False)

    # conservative does NOT share the account -- must be ignored even
    # though it lists an open coin.
    pd.DataFrame([
        {"coin": "BTC", "status": "PLACED", "closed": False},
    ]).to_csv(tmp_path / "conservative_orders_log.csv", index=False)

    broker = _FakeBroker("main")
    coins = live_executor._load_other_profile_owned_coins(broker, "main")
    assert coins == {"AAVE"}


def test_load_other_profile_owned_coins_skips_a_profile_that_fails_to_construct(tmp_path, monkeypatch):
    monkeypatch.setattr(live_executor, "SUITE_DIR", str(tmp_path))

    class _BrokerWithOneBroken(_FakeBroker):
        def __init__(self, profile):
            if profile == "aggressive":
                raise RuntimeError("bad key")
            super().__init__(profile)

    monkeypatch.setattr("hyperliquid_broker.HyperliquidBroker", _BrokerWithOneBroken)
    pd.DataFrame([{"coin": "AAVE", "status": "SL_ONLY", "closed": False}]).to_csv(
        tmp_path / "aggressive_orders_log.csv", index=False)

    broker = _FakeBroker("main")
    # aggressive's broker construction raises -- must not blow up, just skip it.
    coins = live_executor._load_other_profile_owned_coins(broker, "main")
    assert coins == set()


def test_load_other_profile_owned_coins_missing_log_returns_empty_set(tmp_path, monkeypatch):
    monkeypatch.setattr(live_executor, "SUITE_DIR", str(tmp_path))
    monkeypatch.setattr("hyperliquid_broker.HyperliquidBroker", _FakeBroker)
    broker = _FakeBroker("main")
    assert live_executor._load_other_profile_owned_coins(broker, "main") == set()


def test_adopt_unprotected_positions_never_touches_a_sibling_profile_owned_coin(tmp_path, monkeypatch):
    monkeypatch.setattr(live_executor, "SUITE_DIR", str(tmp_path))
    monkeypatch.setattr(live_executor, "LOG_PATH", str(tmp_path / "live_orders_log.csv"))
    monkeypatch.setattr("hyperliquid_broker.HyperliquidBroker", _FakeBroker)

    # Exactly the real AAVE scenario: aggressive has AAVE open and tracked;
    # main sees it on the shared account with resting orders (aggressive's
    # real SL + its own tranche-2 entry order) and no row of its own.
    pd.DataFrame([
        {"coin": "AAVE", "status": "SL_ONLY", "closed": False},
    ]).to_csv(tmp_path / "aggressive_orders_log.csv", index=False)

    open_positions = {"AAVE": {"side": "LONG", "entry_px": 92.254, "szi": 1.65,
                                "position_value": 153.08, "margin_used": 51.03}}
    open_orders = [{"coin": "AAVE", "sz": "1.65", "oid": 507603682792},
                   {"coin": "AAVE", "sz": "1.65", "oid": 507603701544}]

    def _boom(*a, **kw):
        raise AssertionError("adopt_unprotected_positions must never call the broker for "
                              "a coin a sibling profile on the same account already owns")

    class NoCallBroker(_FakeBroker):
        stop_loss = _boom
        take_profit = _boom
        cancel_order = _boom
        market_close = _boom
        bracket_entry = _boom

    adopted = live_executor.adopt_unprotected_positions(
        NoCallBroker("main"), plan_by_coin_meanrevert={}, plan_by_coin_momentum={},
        open_positions=open_positions, open_orders=open_orders, live=False, profile="main")

    assert adopted == [], "AAVE must not be adopted -- it belongs to aggressive"
    log_df = live_executor._load_log()
    assert log_df.empty or "AAVE" not in log_df["coin"].values


def test_adopt_unprotected_positions_still_adopts_a_genuinely_orphaned_coin(tmp_path, monkeypatch):
    # Regression guard the other direction: the new check must not swallow
    # every adoption -- a coin no sibling profile owns should adopt exactly
    # as before this fix.
    #
    # Real bug found 2026-09-11, two parts:
    #  1. This test never accounted for ADOPTION_GRACE_PERIOD_MINUTES (added
    #     2026-08-05, after this test) -- a genuinely orphaned coin's FIRST
    #     sighting only ever registers it as a candidate ("seen for the
    #     first time... waiting 5min") and does NOT adopt yet; adoption only
    #     happens once that candidacy has been on file for the grace period.
    #     A single call can never adopt anything, by design -- the test was
    #     asserting behavior the code was never meant to have anymore.
    #  2. ADOPTION_CANDIDATE_STATE_PATH is a MODULE-LEVEL constant baked in
    #     from the real SUITE_DIR at import time -- patching the live_
    #     executor.SUITE_DIR attribute afterward (as this test already did)
    #     does NOT retroactively change it, so without patching the state
    #     path directly too, this test was silently reading/writing the
    #     REAL repo's main_adoption_candidates_state.json instead of tmp_path.
    monkeypatch.setattr(live_executor, "SUITE_DIR", str(tmp_path))
    monkeypatch.setattr(live_executor, "LOG_PATH", str(tmp_path / "live_orders_log.csv"))
    state_path = tmp_path / "main_adoption_candidates_state.json"
    monkeypatch.setattr(live_executor, "ADOPTION_CANDIDATE_STATE_PATH", str(state_path))
    monkeypatch.setattr("hyperliquid_broker.HyperliquidBroker", _FakeBroker)

    # Pre-seed ETH as already having cleared the grace period (first seen
    # well over ADOPTION_GRACE_PERIOD_MINUTES ago) -- this is what "a
    # genuinely orphaned coin, checked on a later cycle" actually looks
    # like in production, not a single first-ever sighting.
    first_seen = datetime.now() - timedelta(minutes=live_executor.ADOPTION_GRACE_PERIOD_MINUTES + 5)
    state_path.write_text(json.dumps({"ETH": first_seen.isoformat()}))

    open_positions = {"ETH": {"side": "LONG", "entry_px": 1900.0, "szi": 0.1,
                               "position_value": 190.0, "margin_used": 63.3}}
    open_orders = [{"coin": "ETH", "sz": "0.1", "oid": 999, "reduceOnly": True}]   # a real SL is reduce-only

    class NoCallBroker(_FakeBroker):
        pass

    adopted = live_executor.adopt_unprotected_positions(
        NoCallBroker("main"), plan_by_coin_meanrevert={}, plan_by_coin_momentum={},
        open_positions=open_positions, open_orders=open_orders, live=False, profile="main")

    assert len(adopted) == 1 and adopted[0]["coin"] == "ETH"
