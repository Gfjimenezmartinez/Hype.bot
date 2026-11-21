"""
================================================================
hyperliquid_broker.py — Live Order Execution Wrapper
================================================================
Thin wrapper around hyperliquid-python-sdk for placing real orders.
Everything else in this suite (including Script 29's paper-trade log)
never touches this file — this is the only module that can send a
signed order to Hyperliquid.

Auth: reads config.json (secret_key + account_address) -- the same
config.json.example format as hyperliquid-python-sdk's own official
examples/example_utils.py, so credential loading here matches
Hyperliquid's reference implementation exactly. Never hardcode
credentials in source.
================================================================
"""

import os
import json
import math
import time
import eth_account
import requests
from hyperliquid.exchange import Exchange
from hyperliquid.info import Info
from hyperliquid.utils.constants import MAINNET_API_URL, TESTNET_API_URL
from hyperliquid.utils.error import ClientError
from hyperliquid.utils.signing import order_request_to_order_wire, sign_l1_action, get_timestamp_ms

_RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}
# Raw network failures (Wi-Fi drop, DNS blip, connection reset) -- caught for
# real: a mid-loop DNS resolution failure (getaddrinfo failed) and a hung
# read (ReadTimeout) both propagated all the way up to the --loop's own
# outer try/except in 30_live_executor.py, which is safe (no order sent, no
# bad state) but means a few-second blip costs a full --interval wait
# instead of recovering within the same cycle.
_RETRYABLE_NETWORK_ERRORS = (requests.exceptions.ConnectionError, requests.exceptions.Timeout)


def _with_retry(fn, attempts=4, base_delay=3.0):
    """Retry a raw Hyperliquid SDK call with exponential backoff on a
    transient failure (429 rate-limit, 5xx, or a raw network blip) --
    mirrors data_loader.py's own _fetch_with_retry for ccxt calls, which
    this file never had an equivalent of. Caught for real: Info(...)'s
    construction-time meta fetch hit a bare 429 during a heavy-load session
    (this script's own --loop, the dashboard, and manual testing all hitting
    the same account at once) and crashed the entire process instantly
    instead of retrying -- exactly the gap this closes. Non-retryable
    errors (bad request, auth failure, etc.) still raise immediately,
    unchanged."""
    last_exc = None
    for attempt in range(1, attempts + 1):
        try:
            return fn()
        except ClientError as e:
            last_exc = e
            if e.status_code not in _RETRYABLE_STATUS_CODES or attempt == attempts:
                raise
            time.sleep(base_delay * attempt)
        except _RETRYABLE_NETWORK_ERRORS as e:
            last_exc = e
            if attempt == attempts:
                raise
            time.sleep(base_delay * attempt)
    raise last_exc

_SUITE_DIR = os.path.dirname(os.path.abspath(__file__))

# Every profile is a deliberately separate config file, never one file with a
# profile field -- a signing key for one wallet must never be able to end up
# in the same place as another's by accident. "main", "aggressive", and
# "conservative" are three REAL mainnet wallets (three separate risk-tiered
# bots, see 30_live_executor.py's RISK_PROFILES). "scout" is new_listing_
# sniper.py's own dedicated wallet -- a genuinely independent 4th bot, not
# triggered from inside the other three's cycles (that would mean multiple
# processes racing on one shared bucket/log). "testnet" is Hyperliquid's
# sandbox, unrelated to risk tier, used for testing any of the others' logic
# without real money. "fade" (2026-08-07, explicit user ask) is
# 30_live_executor.py's own opposite-of-every-signal wallet, an independent
# bot for the exact same reason as scout above -- it must never share a
# wallet with the strategy it's inverting. "restart" (2026-08-07, explicit
# user ask) is another independent wallet running the SAME logic/risk-tier
# as "main" -- exists purely so a clean wallet's equity/state/log history
# isn't tangled up with "main"'s accumulated manual trades and this week's
# incidents.
#
# "momentum" and "scalp" REMOVED (2026-09-14) -- 48_momentum_executor.py and
# 54_scalp_trader.py, the only two callers that ever constructed a broker
# with either profile, were both retired the same day (neither had ever
# traded: momentum's wallet checked at $0.0005 equity/no open positions,
# scalp's config never even existed). config.momentum.json itself is left
# on disk deliberately -- deleting real wallet credentials isn't part of a
# dead-code cleanup -- but nothing in this repo constructs
# HyperliquidBroker(profile="momentum"/"scalp") anymore; do so via a
# one-off script (as this dust-balance check itself did) if you ever need
# to look at that wallet again, not through either of these dicts.
_CONFIG_PATHS = {
    "main": os.path.join(_SUITE_DIR, "config.json"),
    "aggressive": os.path.join(_SUITE_DIR, "config.aggressive.json"),
    "conservative": os.path.join(_SUITE_DIR, "config.conservative.json"),
    "scout": os.path.join(_SUITE_DIR, "config.scout.json"),
    "testnet": os.path.join(_SUITE_DIR, "config.testnet.json"),
    "fade": os.path.join(_SUITE_DIR, "config.fade.json"),
    "restart": os.path.join(_SUITE_DIR, "config.restart.json"),
}
_API_URLS = {
    "main": MAINNET_API_URL,
    "aggressive": MAINNET_API_URL,
    "conservative": MAINNET_API_URL,
    "scout": MAINNET_API_URL,
    "testnet": TESTNET_API_URL,
    "fade": MAINNET_API_URL,
    "restart": MAINNET_API_URL,
}
def _load_config(profile: str) -> dict:
    path = _CONFIG_PATHS[profile]
    if not os.path.exists(path):
        example = f"{os.path.basename(path)}.example"
        raise RuntimeError(
            f"{path} not found. Copy {example} to {os.path.basename(path)} "
            "and fill in your secret_key and account_address."
        )
    with open(path) as f:
        return json.load(f)


class HyperliquidBroker:
    # Same 5% the SDK's own market_open/market_close use for their IOC
    # limit price. A trigger order still carries a separate limit price
    # ("p") that isMarket execution is bounded by -- setting it exactly
    # equal to the trigger price means a fast gap through the trigger
    # (the exact scenario a stop-loss exists for) can leave the IOC order
    # unable to fill, i.e. an unprotected position during a crash.
    TRIGGER_SLIPPAGE = 0.05

    # get_order_book_imbalance()'s order-count confidence weight, per price
    # level: n / (n + K). n=1 (one order carrying all of a level's size --
    # the textbook spoofed-wall shape) gets weight 1/(1+K); a level split
    # across many orders approaches full weight as n grows. Mirrors risk_
    # guards.py's KELLY_SHRINKAGE_PSEUDOCOUNT idiom (same "trust it more as
    # the sample backing it grows" shape). K=1 chosen against real observed
    # order counts on this exchange (confirmed live 2026-09-29: n=1-6
    # typical on a mid-cap like AVAX, n up to ~20 on BTC) -- big enough to
    # visibly discount an n=1 level, small enough that ordinary n=3-6
    # levels still keep most of their weight.
    ORDER_COUNT_SHRINKAGE_PSEUDOCOUNT = 1.0

    def __init__(self, profile: str = "main"):
        if profile not in _API_URLS:
            raise ValueError(f"profile must be one of {sorted(_API_URLS)}, got {profile!r}")
        self.network = profile   # kept as `network` internally -- self.network is read elsewhere in this file
        self._api_url = _API_URLS[profile]
        config = _load_config(profile)
        private_key = config.get("secret_key") or None
        account_address = config.get("account_address") or None
        # Matches example_utils.py's own fallback: if account_address is
        # blank, derive it from the secret key (only works once the key
        # itself is valid -- for an agent wallet you MUST set
        # account_address explicitly, since it differs from the key's
        # own derived address).
        if not account_address and private_key:
            account_address = eth_account.Account.from_key(private_key).address
        if not account_address:
            raise RuntimeError(
                f"{os.path.basename(_CONFIG_PATHS[profile])} has no account_address (and no "
                "secret_key to derive one from). Fill in account_address with your main "
                "Hyperliquid account address."
            )
        self.account_address = account_address
        self._private_key = private_key
        self._exchange = None   # lazily built -- see the `exchange` property below
        # Read-only info calls (get_equity, get_open_positions, ...) only need
        # account_address -- same as Hyperliquid's own public "clearinghouseState"
        # endpoint, no signature required. Building this doesn't need a private
        # key at all, so dry-run mode works even before HL_AGENT_PRIVATE_KEY is
        # a valid key.
        #
        # spot_meta={} skips the SDK's spot-market metadata parsing entirely --
        # this suite only trades perpetuals, never spot, and the installed SDK
        # version's spot-parsing loop currently throws IndexError on Hyperliquid's
        # live spot universe (a data/version mismatch unrelated to anything we
        # actually use). Perp metadata (coin_to_asset, szDecimals, etc. for
        # BTC/ETH/...) comes from a separate code path and is unaffected.
        self.info = _with_retry(lambda: Info(self._api_url, skip_ws=True,
                                              spot_meta={"universe": [], "tokens": []}))

    @property
    def exchange(self) -> Exchange:
        """Only signing (order placement) needs a real private key -- built
        lazily on first access instead of at construction, so dry-run mode
        never has to touch secret_key at all. Raises here, not in __init__,
        the first time something actually tries to place an order with a
        missing/invalid key."""
        if self._exchange is None:
            if not self._private_key:
                raise RuntimeError(
                    f"{os.path.basename(_CONFIG_PATHS[self.network])} has no secret_key -- "
                    "required to place orders (not needed for dry-run/read-only calls). "
                    "Fill in secret_key with your Hyperliquid agent wallet's private key."
                )
            wallet = eth_account.Account.from_key(self._private_key)
            # Exchange builds its OWN internal Info object (separate from
            # self.info above) and hits the exact same spot-metadata
            # IndexError bug unless spot_meta is passed here too -- see the
            # comment on self.info's construction for the full explanation.
            self._exchange = _with_retry(lambda: Exchange(
                wallet, self._api_url, account_address=self.account_address,
                spot_meta={"universe": [], "tokens": []}))
        return self._exchange

    # ── Account state ───────────────────────────────────────
    def get_perps_equity(self) -> float:
        """Real Perps margin -- the only balance Hyperliquid's own perp
        engine actually uses to size/collateralize a leveraged position."""
        state = _with_retry(lambda: self.info.user_state(self.account_address))
        return float(state["marginSummary"]["accountValue"])

    def get_spot_usdc_balance(self) -> float:
        state = _with_retry(lambda: self.info.spot_user_state(self.account_address))
        for b in state.get("balances", []):
            if b.get("coin") == "USDC":
                return float(b.get("total", 0))
        return 0.0

    def get_vault_equity(self) -> float:
        try:
            vaults = _with_retry(lambda: self.info.user_vault_equities(self.account_address))
            return sum(float(v.get("equity", 0)) for v in vaults)
        except Exception:
            return 0.0

    _WITHDRAW_SINK_ADDRESS = "0x2000000000000000000000000000000000000000"
    # Confirmed live 2026-08-06 by pulling this account's raw ledger: a real
    # withdrawal off Hyperliquid does NOT show up as delta.type=="withdraw"
    # (that never once appeared) -- it shows up as delta.type=="send" with
    # this reserved address as the destination (Hyperliquid's spot->L1
    # bridge-out sink). An internal "send" to any OTHER address (confirmed:
    # an earlier same-owner wallet consolidation) is a transfer, not money
    # leaving the tracked equity, and must NOT be counted here.

    def get_total_withdrawals(self, since_ms: int) -> float:
        """Total external withdrawals (USDC) since `since_ms` (epoch ms) --
        for the peak-equity drawdown watermarks in 30_live_executor.py /
        48_momentum_executor.py, which otherwise read a withdrawal as if it
        were a trading loss (confirmed live 2026-08-06: momentum kill switch
        fired at a reported 47.5% drawdown right after a withdrawal, real
        trading drawdown was ~6%).

        Deliberately WITHDRAWALS ONLY, never netted against deposits: a
        deposit doesn't need this adjustment at all, since a deposit that
        raises equity above the existing peak already flows straight into
        that peak through the caller's own ordinary `if equity > peak_equity:
        peak_equity = equity` tracking, every cycle. Netting deposits in here
        too double-counts that same deposit on top of the peak already
        having risen to reflect it -- confirmed live 2026-08-06: this
        wrongly inflated the overall-account peak from ~$374 to ~$1020 off a
        single funding deposit sitting inside the 30-day lookback,
        fabricating an ~80% drawdown and halting ALL new entries (not just
        momentum's). Withdrawals get no such free ride from the caller's
        max-tracking (equity only ever drops on a withdrawal, never exceeds
        the old peak because of one), which is exactly why they're the only
        side that needs an explicit adjustment here.

        Counts Hyperliquid's own "withdraw" ledger type (documented, though
        never actually observed on this account) AND "send" entries targeting
        _WITHDRAW_SINK_ADDRESS (what this account's real withdrawals actually
        use -- see that constant's comment). Ignores every other ledger type
        (deposits, vault deposit/withdraw, internal sends to any other
        address, sub-account/accountClass transfers, liquidations, etc.)
        since none of those need this correction. Swallows errors (rate
        limit, transient network) and returns 0.0. The drawdown gate itself
        uses get_withdrawals() instead, which RAISES on a failed fetch: a
        swallowed 0.0 there let the gate advance its ledger bookmark past a
        real $324.74 withdrawal during a 2026-11-13 network outage and trip
        the 30% kill switch on a cash-out."""
        try:
            return sum(w["amount"] for w in self.get_withdrawals(since_ms))
        except Exception:
            return 0.0

    def get_withdrawals(self, since_ms: int) -> list:
        """Each external withdrawal since `since_ms` as {"id", "time", "amount"}
        -- same withdrawal rules as get_total_withdrawals() above. `id` is the
        ledger entry's hash, so a caller can re-scan an overlapping window
        and still count each withdrawal exactly once. Does NOT swallow fetch
        errors: the caller has to know the ledger wasn't read, so it doesn't
        mark that window as checked."""
        updates = _with_retry(lambda: self.info.user_non_funding_ledger_updates(
            self.account_address, since_ms))
        out = []
        for u in updates or []:
            delta = u.get("delta", {}) if isinstance(u, dict) else {}
            kind = delta.get("type")
            is_withdraw = kind == "withdraw"
            is_bridge_send = (kind == "send"
                               and delta.get("destination", "").lower() == self._WITHDRAW_SINK_ADDRESS)
            if not (is_withdraw or is_bridge_send):
                continue
            amount = delta.get("usdc") if is_withdraw else delta.get("usdcValue", delta.get("amount"))
            try:
                amount = float(amount)
            except (TypeError, ValueError):
                continue
            t = u.get("time")
            wid = u.get("hash") or f"{t}:{delta.get('nonce')}:{amount}"
            out.append({"id": wid, "time": t, "amount": amount})
        return out

    def get_equity(self) -> float:
        """Spot USDC + Vault balance -- NOT Spot + Perps + Vault summed.

        Fixed 2026-07-22: this account uses Hyperliquid's unified Core
        margin, where Spot USDC directly collateralizes Perps positions
        rather than living in a separate walled-off pool. Confirmed
        directly against the raw API: Spot USDC's own "hold" field
        (currently-reserved-as-margin amount) matches Perps'
        marginSummary.totalMarginUsed almost exactly -- the same dollars,
        just reported from two different angles, not two disjoint piles.
        The old formula (perps_accountValue + spot_total + vaults) added
        them anyway, double-counting whatever's currently margining a
        position -- confirmed against the account's real Hyperliquid UI
        totals (both the Perps-only and combined tabs), which land within
        ~$2 of spot_total alone, while the old summed formula overshot by
        $250+ and perps_accountValue alone was too noisy to size off
        (swung $20+ in under a minute from live PnL on a single leveraged
        position). Vaults are a genuinely separate pool, so still added.
        get_perps_equity() is kept as its own method (still useful for
        margin-utilization checks against totalMarginUsed), just no
        longer summed into this total."""
        spot = self.get_spot_usdc_balance()
        vaults = self.get_vault_equity()
        return spot + vaults

    def get_open_positions(self) -> dict:
        """coin -> {szi, entry_px, side, margin_used, position_value,
        unrealized_pnl, liquidation_px} for every non-zero position. All but
        `side` come straight from Hyperliquid's own accounting (not
        recomputed here) -- used by close_small_positions.py to find
        positions worth less than a given margin threshold, and by the
        dashboard's Risk Desk for distance-to-liquidation."""
        state = _with_retry(lambda: self.info.user_state(self.account_address))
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
                "margin_used": float(pos.get("marginUsed", 0.0)),
                "position_value": float(pos.get("positionValue", 0.0)),
                "unrealized_pnl": float(pos.get("unrealizedPnl", 0.0)),
                "liquidation_px": float(pos["liquidationPx"]) if pos.get("liquidationPx") else None,
            }
        return positions

    def get_open_orders(self) -> list:
        """Resting (unfilled) orders on Hyperliquid right now -- used to
        tell a still-pending GTC bracket entry apart from one that's been
        cancelled/expired without filling (neither shows in
        get_open_positions(), only this distinguishes the two)."""
        return _with_retry(lambda: self.info.open_orders(self.account_address))

    def get_frontend_open_orders(self) -> list:
        """Same resting orders as get_open_orders(), but via Hyperliquid's
        richer frontendOpenOrders endpoint, which additionally carries
        orderType ("Stop Market"/"Take Profit Market"/"Limit"),
        isTrigger, and triggerPx/triggerCondition -- fields the plain
        openOrders endpoint never includes.

        2026-10-01, real bug found live: check_stop_coverage_gaps() was
        built to tell a genuine stop-loss apart from a take-profit by
        checking `"Stop" in order.get("orderType", "")`, but its caller
        fed it get_open_orders()'s plain list -- which has no orderType
        key at all, ever -- so that check silently evaluated `"Stop" in
        ""` (always False) for every order, every time. The result:
        stop_sz was always computed as 0 regardless of how well-protected
        a position actually was, so the alert reported EVERY open
        position as 100% unprotected on its first check, permanently --
        confirmed live against ETH and STX, both of which had a real,
        full-size "Stop Market" order resting the whole time. Use this
        method, not get_open_orders(), anywhere real stop-vs-TP
        classification matters."""
        return _with_retry(lambda: self.info.frontend_open_orders(self.account_address))

    def get_live_mids(self) -> dict:
        """coin -> current mid price for every actively traded coin, one
        bulk /info call (Hyperliquid's allMids). Meant to be called ONCE per
        --loop cycle (not once per ticker) and reused as a fresher execution
        anchor than the daily-bar close callers would otherwise be stuck
        with -- see 30_live_executor.py's MAX_ANCHOR_DIVERGENCE_PCT."""
        raw = _with_retry(lambda: self.info.all_mids())
        return {coin: float(px) for coin, px in raw.items()}

    def get_best_bid_ask(self, coin: str):
        """(best_bid, best_ask) for `coin` from the live L2 book, or
        (None, None) on any failure/empty book -- never raises, so a caller
        can always fall back to today's flat-percentage price unchanged.
        Confirmed against Hyperliquid's live /info l2Book response shape:
        levels[0] is bids (best first, descending), levels[1] is asks (best
        first, ascending)."""
        try:
            native = self.resolve_native_coin(coin)
            book = _with_retry(lambda: self.info.l2_snapshot(native))
            bids, asks = book["levels"][0], book["levels"][1]
            best_bid = float(bids[0]["px"]) if bids else None
            best_ask = float(asks[0]["px"]) if asks else None
            return best_bid, best_ask
        except Exception:
            return None, None

    def get_order_book_imbalance(self, coin: str, depth_levels: int = 10):
        """Sums resting size across the top `depth_levels` price levels on
        each side of `coin`'s live L2 book (2026-09-14, explicit user
        request: "if we see a big sell in our order book, more sellers
        than buyers, it's obvious we'll see a major downfall, and vice
        versa"). A second, independent l2_snapshot fetch from
        get_best_bid_ask() above, not merged into it -- same "duplicate a
        few lines rather than thread a shared helper through a live,
        working entry path" precedent 30_live_executor.py's own tranche-
        averaging code already follows; keeps this addition from risking
        the already-live spread-check callers of get_best_bid_ask().

        Returns {"imbalance": float in [-1, 1], "bid_volume": float,
        "ask_volume": float, "levels_used": int, "imbalance_weighted": float,
        "bid_volume_weighted": float, "ask_volume_weighted": float} --
        positive imbalance means more resting BUY-side size (bullish tilt), negative means
        more SELL-side (bearish tilt) -- or None on any failure/empty
        book (never raises), same fail-open convention as
        get_best_bid_ask() just above.

        Reads a SNAPSHOT of resting size, not executed trade flow -- easy
        to spoof (post-then-cancel) on a thin book, which is exactly why
        30_live_executor.py's own use of this treats it as a soft veto on
        an already-generated signal, never a standalone reason to trade.

        The *_weighted fields (2026-09-30, explicit user request to think
        like an HFT about the book: "pro rata allocation, etc.") are a
        SEPARATE, order-count-aware version of the same quantity, aimed at
        exactly the spoofing weakness the paragraph above already names:
        a level's raw `sz` is weighted down when it's carried by very few
        resting orders (`n`, already in Hyperliquid's own L2 response but
        unused until now) -- one whale order posting a big wall counts for
        LESS than the same total size spread across many independent
        orders, which is much likelier to be real, sticky interest.
        ORDER_COUNT_SHRINKAGE_PSEUDOCOUNT controls how hard the discount
        bites. The raw "imbalance"/"bid_volume"/"ask_volume" fields are
        still computed EXACTLY as before, unchanged, and still returned --
        but LIVE as of 2026-09-30 (explicit user request, same day this
        was added), 30_live_executor.py's _orderbook_imbalance_size_
        multiplier() reads "imbalance_weighted" (falling back to raw
        "imbalance" only if a caller's broker doesn't provide it), so the
        real live size-scaling decision now IS the order-count-aware
        one."""
        try:
            native = self.resolve_native_coin(coin)
            book = _with_retry(lambda: self.info.l2_snapshot(native))
            bids, asks = book["levels"][0], book["levels"][1]
            bid_levels, ask_levels = bids[:depth_levels], asks[:depth_levels]
            bid_volume = sum(float(lvl["sz"]) for lvl in bid_levels)
            ask_volume = sum(float(lvl["sz"]) for lvl in ask_levels)
            total = bid_volume + ask_volume
            if total <= 0:
                return None

            k = self.ORDER_COUNT_SHRINKAGE_PSEUDOCOUNT

            def _weighted_volume(levels):
                total_w = 0.0
                for lvl in levels:
                    n = float(lvl.get("n", 1) or 1)
                    total_w += float(lvl["sz"]) * (n / (n + k))
                return total_w

            bid_volume_weighted = _weighted_volume(bid_levels)
            ask_volume_weighted = _weighted_volume(ask_levels)
            total_weighted = bid_volume_weighted + ask_volume_weighted
            imbalance_weighted = ((bid_volume_weighted - ask_volume_weighted) / total_weighted
                                   if total_weighted > 0 else 0.0)

            return {"imbalance": (bid_volume - ask_volume) / total,
                    "bid_volume": bid_volume, "ask_volume": ask_volume,
                    "imbalance_weighted": imbalance_weighted,
                    "bid_volume_weighted": bid_volume_weighted,
                    "ask_volume_weighted": ask_volume_weighted,
                    "levels_used": min(len(bids), len(asks), depth_levels)}
        except Exception:
            return None

    def get_book_pressure(self, coin: str):
        """Best bid/ask PLUS the size resting at each, and the two derived
        quantities that size unlocks -- spread_pct and micro_price -- from
        a single live L2 book fetch.

        Extracted as its own method (2026-09-29, explicit user request to
        use more of the order book: L1 top-of-book/spread, L2 market-by-
        price/depth -- see chat) rather than added onto get_best_bid_ask()
        above -- same "duplicate a few lines rather than thread a shared
        helper through a live, working entry path" precedent get_order_
        book_imbalance() already established in this file: get_best_bid_
        ask()'s three existing entry-path callers (meanrevert/momentum/
        news, 30_live_executor.py) are live and tested today off its
        current 2-tuple return shape, and this needs the SIZE at each
        level too, which that method deliberately never exposed.

        NOTE on Hyperliquid's own L2 response: each level also carries an
        `n` field (number of distinct resting orders at that price) --
        real Level 3 (individual order IDs/sizes/timestamps, true FIFO/
        pro-rata reconstruction) is NOT exposed by this or any public
        Hyperliquid endpoint (would leak counterparty identity); `n` is
        the closest thing available and isn't used by this method yet.

        micro_price ("microprice" in the market-microstructure
        literature, e.g. Stoikov 2018) weights EACH side's price by the
        OPPOSITE side's resting size: heavy size resting on the ask
        (sellers) pulls fair value DOWN toward the bid (that supply has
        to be absorbed before price can rise through it), and vice versa.
        A strictly better fair-value estimate than the plain mid whenever
        the book is lopsided; identical to the mid when it's balanced
        (bid_sz == ask_sz). LIVE as of 2026-09-30 (explicit user request,
        same day this method was added, to wire it in immediately rather
        than validate against logged data first): 30_live_executor.py's
        three entry paths use it to tighten tolerant_entry_px further,
        bounded by construction (micro_price always sits between best_bid
        and best_ask, so this can only bring the resting price closer to
        the bound the existing best_bid/best_ask step already set, never
        past it) -- see those call sites' own comments.

        Returns None on any failure/empty book (same fail-open contract
        as get_best_bid_ask/get_order_book_imbalance), else:
            {"best_bid", "best_ask", "bid_sz", "ask_sz",
             "mid", "micro_price", "spread_pct"}
        spread_pct is (ask-bid)/bid, matching the formula already live at
        every entry-path call site today (kept identical on purpose --
        this method is meant to REPLACE that inline calculation, not add
        a second, differently-defined one)."""
        try:
            native = self.resolve_native_coin(coin)
            book = _with_retry(lambda: self.info.l2_snapshot(native))
            bids, asks = book["levels"][0], book["levels"][1]
            if not bids or not asks:
                return None
            best_bid, bid_sz = float(bids[0]["px"]), float(bids[0]["sz"])
            best_ask, ask_sz = float(asks[0]["px"]), float(asks[0]["sz"])
            if best_bid <= 0 or best_ask <= 0:
                return None
            total_sz = bid_sz + ask_sz
            micro_price = ((best_bid * ask_sz + best_ask * bid_sz) / total_sz
                            if total_sz > 0 else (best_bid + best_ask) / 2)
            return {"best_bid": best_bid, "best_ask": best_ask, "bid_sz": bid_sz, "ask_sz": ask_sz,
                    "mid": (best_bid + best_ask) / 2, "micro_price": micro_price,
                    "spread_pct": (best_ask - best_bid) / best_bid}
        except Exception:
            return None

    def transfer_to_perps(self, amount: float):
        """Moves `amount` USDC from Spot into the Perps margin account --
        the actual fix for $0 Perps equity while Spot holds funds. Requires
        signing (uses the `exchange` property), and Hyperliquid may reject
        this if HL_AGENT_PRIVATE_KEY is an agent wallet rather than the main
        wallet -- agent wallets are typically scoped to trading actions only,
        not transfers, as a deliberate security boundary (a leaked agent key
        shouldn't be able to move funds). If it's rejected, use Hyperliquid's
        UI transfer instead."""
        return self.exchange.usd_class_transfer(amount, to_perp=True)

    def transfer_to_spot(self, amount: float):
        """Moves `amount` USDC from Perps back to Spot. Same agent-wallet
        permission caveat as transfer_to_perps."""
        return self.exchange.usd_class_transfer(amount, to_perp=False)

    def schedule_cancel(self, cancel_time_ms):
        """Hyperliquid's own exchange-enforced dead-man's-switch primitive:
        schedules automatic cancellation of ALL open orders at
        cancel_time_ms (int, UTC millis, at least 5s in the future), or
        clears any pending schedule if None. This method itself has no
        position-awareness -- it cancels every resting order indiscriminately,
        including the reduce-only SL/TP protecting an already-open position.
        See dead_mans_switch.py for the safety-aware wrapper that refuses to
        arm this while any position is open."""
        return self.exchange.schedule_cancel(cancel_time_ms)

    def market_close(self, coin: str, sz: float = None):
        """Reduce-only IOC market close of `coin` -- thin passthrough to the
        SDK's own market_close, which looks up the live position itself (no
        stale size passed in when `sz` is None) and submits at an
        aggressive slippage-bounded price. `sz` (2026-09-17, new_listing_
        sniper.py's partial take-profit) closes only that much of the
        position instead of the full thing -- the SDK's own market_close
        already supports this, this wrapper just never exposed it before
        since nothing needed a partial close until now. Used by
        close_small_positions.py (full close) and new_listing_sniper.py
        (partial); not called anywhere in 30_live_executor.py's own
        --loop.

        BUG FIX (2026-10-05, live GRASS short): the SDK's market_close
        fails SILENTLY two ways -- returns None when no position matches
        `coin` (exact-case match, so e.g. 'KBONK' vs native 'kBONK'), and
        returns a top-level status 'ok' carrying a per-order 'error' when
        the IOC is rejected or can't match. Every force-close in
        30_live_executor.py does `market_close(); then cancel every resting
        order on the coin`, relying on an exception to skip the cancels --
        so a silent failure cancelled GRASS's SL + tranche-2 add while the
        position stayed open, naked for ~14.5h until re-protection fired.
        Now raises RuntimeError on: no matching position, any order error,
        or an IOC that filled less than the requested size (the remainder
        is still open and still needs its stop). Every caller already
        catches exceptions from this as "close failed, still open"."""
        native = self.resolve_native_coin(coin)
        if sz is None:
            # Pin the full size up front so a partial IOC fill is detectable below.
            pos = self.get_open_positions().get(native)
            if pos is None:
                raise RuntimeError(f"market_close({native}): no open position found to close")
            sz = abs(float(pos["szi"]))
        resp = self.exchange.market_close(native, sz=sz)
        if resp is None:
            raise RuntimeError(f"market_close({native}): no open position found to close")
        if resp.get("status") != "ok" or not isinstance(resp.get("response"), dict):
            raise RuntimeError(f"market_close({native}) rejected: {resp}")
        statuses = resp["response"].get("data", {}).get("statuses", [])
        errors = [s["error"] for s in statuses if isinstance(s, dict) and "error" in s]
        if errors or not statuses:
            raise RuntimeError(f"market_close({native}) rejected: {'; '.join(errors) or resp}")
        filled = sum(float(s["filled"]["totalSz"]) for s in statuses
                     if isinstance(s, dict) and "filled" in s)
        if filled + 1e-12 < float(sz) * 0.999:
            raise RuntimeError(f"market_close({native}) only partially filled: "
                               f"{filled} of {sz} -- remainder still open")
        return resp

    def get_fills_since(self, coin: str, start_time_ms: int) -> list:
        """Fills for `coin` at or after start_time_ms, each with closedPnl,
        px, sz, dir (e.g. 'Close Long'), time -- used to reconcile a closed
        position back to a realized entry/exit/P&L."""
        fills = _with_retry(lambda: self.info.user_fills_by_time(self.account_address, start_time_ms))
        return [f for f in fills if f.get("coin") == coin]

    def get_all_fills_since(self, start_time_ms: int) -> list:
        """Every fill on the account at or after start_time_ms, across ALL
        coins -- unlike get_fills_since(), not filtered to one coin. This is
        Hyperliquid's own authoritative record: it captures manual trades
        placed outside this bot and every strategy's bot-placed fills
        identically, with no dependency on this suite's own local CSV logs
        (which only ever record what the bot itself believes it did, and
        can be corrupted/overwritten by an unrelated bug -- confirmed
        2026-07-24 -- without affecting this at all). Used by
        53_trade_history_tracker.py as the real ground truth for
        reconstructing full account trading history."""
        return _with_retry(lambda: self.info.user_fills_by_time(self.account_address, start_time_ms))

    def resolve_native_coin(self, coin: str) -> str:
        """Case-correct `coin` against Hyperliquid's actual asset map.
        ccxt's unified symbol uppercases some tickers (e.g. 'KBONK',
        'KPEPE') that Hyperliquid's own native coin names use lowercase
        'k' for ('kBONK', 'kPEPE') -- a straight dict lookup with the
        ccxt-derived name raises KeyError even though the asset exists.
        Exact match first (cheap, the common case), case-insensitive
        fallback second."""
        native = self._lookup_native_coin(coin)
        if native is None and self._refresh_perp_meta():
            native = self._lookup_native_coin(coin)
        if native is None:
            raise KeyError(f"'{coin}' not found in Hyperliquid's asset map (checked case-insensitively too)")
        return native

    def _lookup_native_coin(self, coin: str):
        if coin in self.info.coin_to_asset:
            return coin
        lowered = coin.lower()
        for native in self.info.coin_to_asset:
            if native.lower() == lowered:
                return native
        return None

    PERP_META_REFRESH_MIN_SECONDS = 60
    _last_perp_meta_refresh = 0.0

    def _refresh_perp_meta(self) -> bool:
        """Re-read the perp universe into both Info objects (2026-10-30). The
        SDK loads coin_to_asset/szDecimals once, at construction, so in a
        --loop run every coin listed after startup raised KeyError here --
        Scout could see a new listing (its ccxt market list reloads) but not
        size or place it, and a manual position on one couldn't be protected.
        Throttled so a genuinely unknown name doesn't fetch meta every call.
        Returns True if a refresh ran."""
        now = time.time()
        if now - self._last_perp_meta_refresh < self.PERP_META_REFRESH_MIN_SECONDS:
            return False
        self._last_perp_meta_refresh = now
        try:
            meta = _with_retry(lambda: self.info.meta())
        except Exception:
            return False
        infos = [self.info] + ([self._exchange.info] if self._exchange is not None else [])
        for inf in infos:
            inf.set_perp_meta(meta, 0)
        self._max_leverage_cache = None
        return True

    # ── Rounding (Hyperliquid requires exact tick/lot sizes) ──
    def _sz_decimals(self, coin: str) -> int:
        asset = self.info.coin_to_asset[self.resolve_native_coin(coin)]
        return self.info.asset_to_sz_decimals[asset]

    _max_leverage_cache = None   # per-instance, lazy -- see get_max_leverage()

    def get_max_leverage(self, coin: str) -> float:
        """Hyperliquid's own per-coin leverage ceiling (2026-09-16, explicit
        user request: "i want to use max leverage" -- confirmed live this
        varies a lot per coin: BTC 40x, ETH 25x, DOGE/ZEC 10x, MORPHO/ATOM
        5x. The SDK's Info object caches szDecimals per asset (see
        _sz_decimals above) but NOT maxLeverage, so this fetches+caches
        info.meta()'s universe once per broker instance -- static exchange
        config, never changes mid-session, no reason to re-fetch per call.
        Raises KeyError (via resolve_native_coin) if the coin isn't found,
        same fail-loud contract as _sz_decimals -- a caller sizing a REAL
        leveraged order must never silently fall back to a wrong number
        here."""
        native = self.resolve_native_coin(coin)   # first: a miss here refreshes meta and resets the cache
        if self._max_leverage_cache is None:
            meta = _with_retry(lambda: self.info.meta())
            self._max_leverage_cache = {u["name"]: float(u["maxLeverage"]) for u in meta["universe"]}
        return self._max_leverage_cache[native]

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

    def nudge_stop_away_from_round_number(self, coin: str, stop_px: float, is_buy: bool,
                                           buffer_pct: float = 0.003) -> float:
        """
        2026-09-11, ported from a real trading-community lesson (The
        CryptoCartel Guidebook's "How Not To Be Shaken Out" / stop-hunt
        chapter): a stop-loss resting exactly at an obvious, round,
        "everyone would put it there" price level is a preferred target
        for a brief liquidating wick-through before the real move resumes
        -- confirmed this suite had NO awareness of this anywhere (every
        SL is computed purely from ATR/volatility distance off entry,
        with no check for "does this happen to land on a psychological
        level"). 51_hawkes_cascade_model.py models cascade DYNAMICS
        statistically but is a standalone research script, never wired
        into where a real stop actually gets placed.

        ONLY ever pushes the stop FURTHER from entry (never tighter) --
        this is purely "give it a little more room to not sit exactly on
        the obvious level," never a risk INCREASE beyond a small buffer,
        and never a risk DECREASE. "Round" is scale-aware (checks 1x/0.5x/
        0.25x/0.1x steps of the price's own order of magnitude), not a
        fixed absolute grid -- a $0.0033 altcoin and a $77,000 BTC each
        get checked against round numbers AT THEIR OWN SCALE.
        """
        if stop_px <= 0:
            return stop_px
        magnitude = 10 ** math.floor(math.log10(stop_px))
        candidates = [round(stop_px / (magnitude * f)) * (magnitude * f)
                      for f in (1.0, 0.5, 0.25, 0.1)]
        nearest_round = min(candidates, key=lambda c: abs(c - stop_px))
        if abs(stop_px - nearest_round) / stop_px >= buffer_pct:
            return stop_px   # not suspiciously close to a round level -- leave it alone
        push = stop_px * buffer_pct
        nudged = stop_px - push if is_buy else stop_px + push
        return self.round_price(coin, nudged)

    # ── Orders ──────────────────────────────────────────────
    def set_leverage(self, coin: str, leverage: int):
        self.exchange.update_leverage(int(round(leverage)), coin, is_cross=True)

    def bracket_entry(self, coin: str, is_buy: bool, sz: float, limit_px: float, sl_trigger_px: float):
        """GTC limit entry + reduce-only SL trigger, submitted ATOMICALLY
        in one grouped action (Hyperliquid's "normalTpsl" order grouping)
        so the stop is tied to the position the instant it fills -- no
        window where a filled entry exists without protection, even if
        it fills between --loop cycles while nothing is polling. Rests
        patiently at limit_px until filled or cancelled; never chases.

        The installed hyperliquid-python-sdk (0.20.0) doesn't expose the
        `grouping` parameter through its own bulk_orders() (only newer
        SDK versions do) -- this reconstructs the same signed action by
        hand instead of upgrading the package, reusing the SDK's own
        signing primitives (order_request_to_order_wire, sign_l1_action)
        rather than reimplementing signing itself. Only the grouping
        value differs from what bulk_orders() would send ("normalTpsl"
        vs its hardcoded "na")."""
        entry_px = self.round_price(coin, limit_px)
        sl_limit = self._trigger_limit_px(coin, not is_buy, sl_trigger_px)
        sl_trigger = self.round_price(coin, sl_trigger_px)

        orders = [
            {"coin": coin, "is_buy": is_buy, "sz": sz, "limit_px": entry_px,
             "order_type": {"limit": {"tif": "Gtc"}}, "reduce_only": False},
            {"coin": coin, "is_buy": not is_buy, "sz": sz, "limit_px": sl_limit,
             "order_type": {"trigger": {"isMarket": True, "triggerPx": sl_trigger, "tpsl": "sl"}},
             "reduce_only": True},
        ]
        order_wires = [order_request_to_order_wire(o, self.exchange.info.name_to_asset(o["coin"]))
                       for o in orders]
        timestamp = get_timestamp_ms()
        order_action = {"type": "order", "orders": order_wires, "grouping": "normalTpsl"}
        signature = sign_l1_action(
            self.exchange.wallet, order_action, self.exchange.vault_address,
            timestamp, self.exchange.expires_after, self.exchange.base_url == MAINNET_API_URL,
        )
        return self.exchange._post_action(order_action, signature, timestamp)

    def _trigger_limit_px(self, coin: str, closing_is_buy: bool, trigger_px: float) -> float:
        """The 'p' field for a market trigger order — bounded by
        TRIGGER_SLIPPAGE beyond the trigger in the adverse direction so
        the IOC fill still has room to execute if price gaps past the
        trigger before it fires."""
        adj = trigger_px * (1 + self.TRIGGER_SLIPPAGE if closing_is_buy
                             else 1 - self.TRIGGER_SLIPPAGE)
        return self.round_price(coin, adj)

    def take_profit(self, coin: str, closing_is_buy: bool, sz: float, trigger_px: float):
        """Reduce-only take-profit-market for a portion of the position."""
        trigger = self.round_price(coin, trigger_px)
        limit = self._trigger_limit_px(coin, closing_is_buy, trigger_px)
        return self.exchange.order(
            coin, closing_is_buy, sz, limit,
            order_type={"trigger": {"triggerPx": trigger, "isMarket": True, "tpsl": "tp"}},
            reduce_only=True,
        )

    def stop_loss(self, coin: str, closing_is_buy: bool, sz: float, trigger_px: float):
        """Reduce-only stop-loss-market, standalone -- NOT atomic with an
        entry (unlike bracket_entry's SL leg). Used to replace tranche 1's
        original SL with one recomputed for the combined size once tranche
        2 fills (see 30_live_executor.py's reconcile_tranches())."""
        trigger = self.round_price(coin, trigger_px)
        limit = self._trigger_limit_px(coin, closing_is_buy, trigger_px)
        return self.exchange.order(
            coin, closing_is_buy, sz, limit,
            order_type={"trigger": {"triggerPx": trigger, "isMarket": True, "tpsl": "sl"}},
            reduce_only=True,
        )

    def limit_entry(self, coin: str, is_buy: bool, sz: float, limit_px: float):
        """Plain GTC limit entry, NOT reduce-only, with no attached SL --
        unlike bracket_entry, this adds to (or opens fresh) exposure rather
        than protecting an existing one. Used for a second, contingent
        entry tranche (see 30_live_executor.py's bounded 2-tranche
        averaging) -- never place this without a plan for how the combined
        position's stop gets recomputed once/if it fills."""
        px = self.round_price(coin, limit_px)
        return self.exchange.order(
            coin, is_buy, sz, px,
            order_type={"limit": {"tif": "Gtc"}},
            reduce_only=False,
        )

    def cancel_order(self, coin: str, oid: int):
        """Cancel a specific resting order by id. Used to (a) drop a
        tranche-2 add order that's no longer wanted once the original SL
        has fired, and (b) replace tranche 1's original SL with a
        recomputed one once tranche 2 fills."""
        return self.exchange.cancel(coin, oid)

    # ── Alt strategies (2026-10-20): IOC legs, OCO stop entries, spot ──
    def ioc_order(self, coin: str, is_buy: bool, sz: float, ref_px: float, slippage: float = 0.005,
                  reduce_only: bool = False):
        """Marketable IOC limit at ref_px +/- slippage. Returns (filled_sz,
        avg_px); raises on rejection. Works for perps and for spot pairs
        registered via register_spot_market()."""
        px = ref_px * (1 + slippage if is_buy else 1 - slippage)
        px = self.round_spot_price(coin, px) if coin.startswith("@") else self.round_price(coin, px)
        resp = self.exchange.order(coin, is_buy, sz, px, order_type={"limit": {"tif": "Ioc"}},
                                   reduce_only=reduce_only)
        if not isinstance(resp, dict) or resp.get("status") != "ok":
            raise RuntimeError(f"ioc_order({coin}) rejected: {resp}")
        statuses = resp["response"].get("data", {}).get("statuses", [])
        errors = [s["error"] for s in statuses if isinstance(s, dict) and "error" in s]
        if errors:
            raise RuntimeError(f"ioc_order({coin}) rejected: {'; '.join(errors)}")
        filled = [s["filled"] for s in statuses if isinstance(s, dict) and "filled" in s]
        sz_f = sum(float(f["totalSz"]) for f in filled)
        avg = (sum(float(f["totalSz"]) * float(f["avgPx"]) for f in filled) / sz_f) if sz_f else None
        return sz_f, avg

    def stop_entry(self, coin: str, is_buy: bool, sz: float, trigger_px: float):
        """Standalone stop-market ENTRY (buy above / sell below the market),
        not reduce-only, no children. 2026-10-22: the earlier grouped version
        (trigger parent + SL/TP children, "normalTpsl") was rejected on every
        vol-breakout signal since 10/20 -- Hyperliquid: "Main order cannot be
        trigger order". Protection goes on after the fill instead
        (alt_executor._protect_breakout)."""
        return self.exchange.order(
            coin, is_buy, sz, self._trigger_limit_px(coin, is_buy, trigger_px),
            order_type={"trigger": {"triggerPx": self.round_price(coin, trigger_px),
                                    "isMarket": True, "tpsl": "sl"}},
            reduce_only=False,
        )

    _spot_meta_cache = None

    def register_spot_market(self, pair_id: str) -> dict:
        """Make one spot pair (e.g. '@142') tradeable through the SDK.

        The SDK's own spot parsing indexes `tokens` by LIST POSITION, which
        crashes (IndexError) on Hyperliquid's live token list -- that's why
        this class builds Info/Exchange with spot_meta disabled. This adds
        just the requested pair, looking its tokens up by their real
        `index` field, to both Info objects. Returns {base, base_sz_decimals}."""
        if self._spot_meta_cache is None:
            self._spot_meta_cache = _with_retry(lambda: self.info.spot_meta())
        meta = self._spot_meta_cache
        tokens = {t["index"]: t for t in meta["tokens"]}
        u = next((x for x in meta["universe"] if x["name"] == pair_id), None)
        if u is None:
            raise KeyError(f"spot pair {pair_id} not found")
        base = tokens[u["tokens"][0]]
        asset = 10000 + u["index"]
        infos = [self.info]
        try:
            infos.append(self.exchange.info)
        except RuntimeError:
            pass   # no signing key (dry run) -- read-side registration is enough
        for inf in infos:
            inf.coin_to_asset[pair_id] = asset
            inf.name_to_coin[pair_id] = pair_id
            inf.asset_to_sz_decimals[asset] = base["szDecimals"]
        return {"base": base["name"], "base_sz_decimals": base["szDecimals"]}

    def round_spot_price(self, pair_id: str, px: float) -> float:
        """Spot tick rule: 5 significant figures, at most 8 - szDecimals decimals."""
        decimals = self.info.asset_to_sz_decimals[self.info.coin_to_asset[pair_id]]
        return round(float(f"{px:.5g}"), 8 - decimals)

    def get_spot_balances(self) -> dict:
        """{token name: total balance} on the spot side of the account."""
        state = _with_retry(lambda: self.info.spot_user_state(self.account_address))
        return {b["coin"]: float(b.get("total", 0)) for b in state.get("balances", [])}
