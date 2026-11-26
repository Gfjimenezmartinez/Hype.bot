import importlib

import pytest

live_executor = importlib.import_module("30_live_executor")


def test_wallet_state_key_is_stable_and_does_not_store_address():
    address = "0x0000000000000000000000000000000000000001"

    key = live_executor._wallet_state_key(address)

    assert key == live_executor._wallet_state_key(address.upper())
    assert address not in key
    assert key != live_executor._wallet_state_key(
        "0x0000000000000000000000000000000000000002"
    )


def test_wallet_watermarks_are_independent():
    old_wallet = "old-wallet-key"
    new_wallet = "new-wallet-key"
    state = {"wallets": {old_wallet: {"peak_equity": 899.14}}}

    new_state = live_executor._wallet_drawdown_state(state, new_wallet)

    assert new_state == {"peak_equity": None}
    assert state["wallets"][old_wallet] == {"peak_equity": 899.14}
    assert live_executor._wallet_drawdown_state(state, old_wallet)["peak_equity"] == 899.14


def test_legacy_unscoped_peak_is_archived_not_assigned_to_new_wallet():
    state = {"peak_equity": 899.14, "last_ledger_check_ms": 123}

    wallet_state = live_executor._wallet_drawdown_state(state, "new-wallet-key")

    assert wallet_state == {"peak_equity": None}
    assert state["legacy_unscoped"] == {
        "peak_equity": 899.14,
        "last_ledger_check_ms": 123,
    }


def test_legacy_wallet_key_is_migrated_to_its_own_bucket():
    old_wallet = "old-wallet-key"
    state = {"peak_equity": 899.14, "wallet_key": old_wallet}

    new_state = live_executor._wallet_drawdown_state(state, "new-wallet-key")

    assert new_state == {"peak_equity": None}
    assert state["wallets"][old_wallet] == {"peak_equity": 899.14}


def test_wallet_drawdown_state_rejects_malformed_wallet_map():
    with pytest.raises(ValueError, match="wallets object"):
        live_executor._wallet_drawdown_state({"wallets": []}, "wallet-key")


def test_wallet_drawdown_state_rejects_non_object_state():
    with pytest.raises(ValueError, match="JSON object"):
        live_executor._wallet_drawdown_state([], "wallet-key")


def test_wallet_state_key_rejects_missing_account_address():
    with pytest.raises(ValueError, match="account_address"):
        live_executor._wallet_state_key("")
