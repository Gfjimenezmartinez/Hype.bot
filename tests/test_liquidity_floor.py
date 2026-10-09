"""No new entries on coins below MIN_ENTRY_24H_VOLUME_USD (2026-10-09)."""
import importlib

import pytest

live_executor = importlib.import_module("30_live_executor")


class _Info:
    def __init__(self, vols=None, boom=False):
        self.vols, self.boom = vols or {}, boom

    def meta_and_asset_ctxs(self):
        if self.boom:
            raise RuntimeError("429")
        return ({"universe": [{"name": n} for n in self.vols]},
                [{"dayNtlVlm": str(v)} for v in self.vols.values()])


class _Broker:
    def __init__(self, info):
        self.info = info


@pytest.fixture(autouse=True)
def _fresh_cache(monkeypatch):
    monkeypatch.setattr(live_executor, "_VOLUME_CACHE", {"ts": 0.0, "vol": {}})


def test_thin_coin_is_skipped():
    reason = live_executor._liquidity_skip_reason(_Broker(_Info({"GRIFFAIN": 1.3e6})), "GRIFFAIN")
    assert reason and "1.3M" in reason


def test_liquid_coin_passes():
    assert live_executor._liquidity_skip_reason(_Broker(_Info({"ETH": 5e8})), "ETH") is None


def test_fails_open_on_api_error_or_unknown_coin():
    assert live_executor._liquidity_skip_reason(_Broker(_Info(boom=True)), "GRIFFAIN") is None
    assert live_executor._liquidity_skip_reason(_Broker(_Info({"ETH": 5e8})), "NEWCOIN") is None


def test_risk_per_trade_halved():
    assert live_executor.RISK_PROFILES["main"]["max_risk_pct"] == 0.01
    assert live_executor.MOMENTUM_MAX_RISK_PCT == 0.0225
    assert live_executor.NEWS_MAX_RISK_PCT == 0.015
