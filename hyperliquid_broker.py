"""
================================================================
hyperliquid_broker.py — Live Order Execution Wrapper
================================================================
Thin wrapper around hyperliquid-python-sdk for placing real orders.
Everything else in this suite (including Script 29's paper-trade log)
never touches this file — this is the only module that can send a
signed order to Hyperliquid.

Auth: reads HL_ACCOUNT_ADDRESS (the funded account) and
HL_AGENT_PRIVATE_KEY (an API/agent wallet's key, see .env.example)
from the environment via python-dotenv. Never hardcode credentials.
================================================================
"""

import os
import math
from dotenv import load_dotenv
import eth_account
from hyperliquid.exchange import Exchange
from hyperliquid.info import Info
from hyperliquid.utils.constants import MAINNET_API_URL

load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"))


class HyperliquidBroker:
    # Same 5% the SDK's own market_open/market_close use for their IOC
    # limit price. A trigger order still carries a separate limit price
    # ("p") that isMarket execution is bounded by -- setting it exactly
    # equal to the trigger price means a fast gap through the trigger
    # (the exact scenario a stop-loss exists for) can leave the IOC order
    # unable to fill, i.e. an unprotected position during a crash.
    TRIGGER_SLIPPAGE = 0.05

    def __init__(self):
        account_address = os.environ.get("HL_ACCOUNT_ADDRESS")
        private_key = os.environ.get("HL_AGENT_PRIVATE_KEY")
        if not account_address or not private_key:
            raise RuntimeError(
                "HL_ACCOUNT_ADDRESS / HL_AGENT_PRIVATE_KEY not set. "
                "Copy .env.example to .env and fill in your Hyperliquid "
                "agent wallet credentials."
            )
        self.account_address = account_address
        wallet = eth_account.Account.from_key(private_key)
        self.info = Info(MAINNET_API_URL, skip_ws=True)
        self.exchange = Exchange(wallet, MAINNET_API_URL, account_address=account_address)

    # ── Account state ───────────────────────────────────────
    def get_equity(self) -> float:
        state = self.info.user_state(self.account_address)
        return float(state["marginSummary"]["accountValue"])

    def get_open_positions(self) -> dict:
        """coin -> {szi, entry_px, side} for every non-zero position."""
        state = self.info.user_state(self.account_address)
        positions = {}
        for ap in state.get("assetPositions", []):
            pos = ap["position"]
            szi = float(pos["szi"])
            if szi == 0:
                continue
            positions[pos["coin"]] = {
                "szi": szi,
                "entry_px": float(pos["entryPx"]) if pos.get("entryPx") else None,
                "side": "LONG" if szi > 0 else "SHORT",
            }
        return positions

    def get_fills_since(self, coin: str, start_time_ms: int) -> list:
        """Fills for `coin` at or after start_time_ms, each with closedPnl,
        px, sz, dir (e.g. 'Close Long'), time -- used to reconcile a closed
        position back to a realized entry/exit/P&L."""
        fills = self.info.user_fills_by_time(self.account_address, start_time_ms)
        return [f for f in fills if f.get("coin") == coin]

    # ── Rounding (Hyperliquid requires exact tick/lot sizes) ──
    def _sz_decimals(self, coin: str) -> int:
        asset = self.info.coin_to_asset[coin]
        return self.info.asset_to_sz_decimals[asset]

    def round_size(self, coin: str, sz: float) -> float:
        """Floor to the coin's lot size — never round up past the risk
        budget a caller computed."""
        decimals = self._sz_decimals(coin)
        factor = 10 ** decimals
        return math.floor(sz * factor) / factor

    def round_price(self, coin: str, px: float) -> float:
        """5 significant figures, capped at (6 - szDecimals) decimals —
        Hyperliquid's own tick-size rule for perps."""
        decimals = self._sz_decimals(coin)
        return round(float(f"{px:.5g}"), 6 - decimals)

    # ── Orders ──────────────────────────────────────────────
    def set_leverage(self, coin: str, leverage: int):
        self.exchange.update_leverage(int(round(leverage)), coin, is_cross=True)

    def market_entry(self, coin: str, is_buy: bool, sz: float):
        return self.exchange.market_open(coin, is_buy, sz)

    def _trigger_limit_px(self, coin: str, closing_is_buy: bool, trigger_px: float) -> float:
        """The 'p' field for a market trigger order — bounded by
        TRIGGER_SLIPPAGE beyond the trigger in the adverse direction so
        the IOC fill still has room to execute if price gaps past the
        trigger before it fires."""
        adj = trigger_px * (1 + self.TRIGGER_SLIPPAGE if closing_is_buy
                             else 1 - self.TRIGGER_SLIPPAGE)
        return self.round_price(coin, adj)

    def stop_loss(self, coin: str, closing_is_buy: bool, sz: float, trigger_px: float):
        """Reduce-only stop-market — exits the whole position if price
        trades through trigger_px."""
        trigger = self.round_price(coin, trigger_px)
        limit = self._trigger_limit_px(coin, closing_is_buy, trigger_px)
        return self.exchange.order(
            coin, closing_is_buy, sz, limit,
            order_type={"trigger": {"triggerPx": trigger, "isMarket": True, "tpsl": "sl"}},
            reduce_only=True,
        )

    def take_profit(self, coin: str, closing_is_buy: bool, sz: float, trigger_px: float):
        """Reduce-only take-profit-market for a portion of the position."""
        trigger = self.round_price(coin, trigger_px)
        limit = self._trigger_limit_px(coin, closing_is_buy, trigger_px)
        return self.exchange.order(
            coin, closing_is_buy, sz, limit,
            order_type={"trigger": {"triggerPx": trigger, "isMarket": True, "tpsl": "tp"}},
            reduce_only=True,
        )
