"""
================================================================
Script 30 — Live Order Execution (Hyperliquid)
================================================================
Turns Script 17's trade plans into real orders on Hyperliquid. This is
the only script in the suite that can place a live order — everything
else (including Script 29's paper-trade log) stays simulation-only.

Default mode is DRY RUN: it fetches your real account equity and open
positions, builds today's plans against that real equity, prints
exactly what it would send, and logs it — but sends nothing. Pass
--live to actually place orders.

Per run, for each actionable (LONG/SHORT) plan on a ticker that isn't
already an open position (or already has a resting entry) on Hyperliquid:
  1. Set leverage, then submit a GTC limit entry + reduce-only SL1 stop
     as ONE ATOMIC bracket order (Hyperliquid's "normalTpsl" grouping,
     see hyperliquid_broker.bracket_entry) at Script 17's planned entry
     +/- ENTRY_PRICE_TOLERANCE (0.5%). Rests patiently until filled or
     cancelled -- never chases price -- and because the SL is submitted
     atomically with the entry, it's tied to the position the instant it
     fills, even between --loop cycles while nothing is polling. Logged
     as PENDING while resting.
  2. On a LATER cycle, reconcile_pending_entries() checks every PENDING
     row: filled -> attach two reduce-only take-profits (half size each)
     at TP1/TP2 and mark PLACED (SL is already safe either way); still
     resting -> leave as PENDING; neither -> mark EXPIRED (cancelled/
     expired without filling, stop tracking). SL2 is never placed as a
     live order -- SL1 is the real protective stop; SL2 in the plan is
     an informational Monte-Carlo disaster bound, not a second order.

If a filled bracket's TP1/TP2 fail to attach after retries, the run
logs TP_FAILED — the position IS protected (SL was atomic with entry),
it just has no live profit target yet.

Every cycle, manage_open_positions() actively manages already-open, bot-
tracked positions (independent of whether new entries are allowed this
cycle — see run_once()): (a) if this cycle's fresh plan for a tracked coin
has flipped direction or gone NO TRADE, the position is market-closed and
its resting orders cancelled — the signal that justified holding it is
gone; (b) otherwise, once the RAW favorable price move crosses
PROFIT_RATCHET_TRIGGER_PRICE_PCT, the live SL is pulled to breakeven and
then ratcheted further as price extends favorably, locking in
PROFIT_RATCHET_LOCK_FRACTION of the peak favorable move — so a spike that
never quite reaches static TP1/TP2 still banks some of the gain instead of
round-tripping back to breakeven.

FIXED 2026-09-11 (real bug, found live): the trigger used to be on
unrealized ROE (pnl/margin_used) instead of raw price move. ROE = raw
price move x leverage, so the SAME nominal trigger required a MUCH bigger
real move at low leverage than at high leverage -- and this suite's own
LQR/H-inf position sizing deliberately runs conservative (empirically
~2.5x average, confirmed from the real trade log), nowhere near the
higher leverage the ROE numbers were implicitly calibrated for. Audited
against 111 real closed trades: 97% of LOSING trades never once crossed
the old ROE trigger, even though 79% of them had genuinely moved favorably
(median +1.27% raw) before reversing into a loss -- the ratchet was
almost never firing when it should have. Re-based to a flat raw-price
trigger per profile/strategy instead; replaying the same 111 trades with
it (same lock fractions, unchanged) turns -$159.21 actual into a
+$213.49 counterfactual. Approximation, not an exact tick-by-tick replay
(uses each trade's final MFE as a stand-in for where a real-time
ratchet would have locked in) -- but the direction and rough size of the
improvement is credible on its own terms (independently explains the
R:R gap found the same session: avg winner/avg loser was 1.18 when 1.86
was needed to break even at the actual win rate).

--loop runs this forever instead of once, sleeping --interval minutes
between checks (default 5 -- see --interval's own help for why this is
tighter than the systematic book's own daily-bar cadence would need on
its own). Note the systematic signals are daily-bar-based and data_loader's
parquet cache only refreshes every 12h, so polling much faster than that
just re-checks the same cached plan — the per-ticker "already an open
position" skip makes that safe (no duplicate orders), just not more
responsive than the data actually is. "Scout" (new_listing_sniper.py) is a
fully separate, standalone bot with its own wallet (config.scout.json) --
run it as its own process (python new_listing_sniper.py --live --loop),
it is NOT invoked from inside this script's cycle (that would mean multiple
processes racing on Scout's one wallet if more than one profile were
running).

Usage:
    python 30_live_executor.py                  # dry run, full universe, once
    python 30_live_executor.py --tickers BTC     # dry run, one ticker
    python 30_live_executor.py --live            # PLACES REAL ORDERS, once
    python 30_live_executor.py --live --loop     # PLACES REAL ORDERS, forever (default: every 5 min)
    python 30_live_executor.py --live --loop --interval 15   # every 15 min
================================================================
"""

import argparse
import hashlib
import json
import math
import os
import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager, nullcontext
from datetime import datetime, timezone
from importlib import import_module as _im
import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings("ignore")

from data_loader import load_all_assets, LOOKBACK_DAYS, load_all_funding, fetch_intraday, log_universe_snapshot
import daily_structure
import macro_events
import token_unlocks
import news_feed
import new_listing_sniper
import llm_advisor
import majors_breakout
import factor_library
from data_epochs import CLEAN_DATA_START
import ma_cross_screener
# Risk guards (cooldown, loss-streak, fractional-Kelly sizing) -- extracted
# to risk_guards.py 2026-09-11 as a first, bounded step on separating risk
# management from this file (see that module's own docstring for the full
# rationale). Only the 3 FUNCTIONS are imported here -- this file itself
# never references the underlying constants (COOLDOWN_GUARD_HOURS,
# LOSS_STREAK_GUARD_*, KELLY_*), confirmed via pyflakes; they're only
# ever read inside risk_guards.py's own functions. guard_backtest.py's
# own _r30._check_loss_streak_guard-style access to these three
# functions keeps working unchanged -- they're still real attributes of
# this module, just defined elsewhere now.
from risk_guards import _check_cooldown_guard, _check_loss_streak_guard, _kelly_size_multiplier, net_pnl, KELLY_FRACTION
import entry_guards   # 2026-11-21: one-trade-per-daily-signal, price-squeeze, chop-ER entry guards

# Portfolio allocator (2026-09-13) -- LIVE, sizes every new entry this file
# places. Ran in shadow/observe-only mode first (against real momentum
# candidates and real account numbers) before being wired in for real --
# see _run_portfolio_allocator() below for what that caught (3 real bugs)
# and portfolio_allocator.py's own module docstring for the full math.
# Replaces 17_trade_planner.apply_portfolio_risk_adjustments() (no longer
# called from this file -- still used standalone by dashboard/_shared.py
# and 17_trade_planner.py's own manual-sheet main(), unaffected) and
# MAX_CONCURRENT_NEW_ENTRIES's hard top-N truncation (removed, see
# _run_portfolio_allocator()'s call site for why).
import portfolio_allocator
import alt_executor   # live alt-strategy packages (vol breakout/pairs/carry/LST), 2026-10-20
import manual_trade_guard   # manual trades: hands-off if user set SL/TP, closed at -50% ROE (2026-11-03)
import key_levels   # weekly key S/R watch-list: alerts + shadow entry caution only (2026-11-08)
import trade_context   # entry S/R + quantile placement, shadow log only (2026-11-14)
import shadow_tracker   # --shadow: paper book for would-be NEW entries, candle-simulated exits (2026-11-21)

_r17 = _im("17_trade_planner")
generate_plan = _r17.generate_plan
calc_position_size = _r17.calc_position_size
TRADE_PLANNER_MAX_POSITION_PCT = _r17.MAX_POSITION_PCT   # fallback when a profile's own max_position_pct is None (main/testnet) -- see _check_coin_concentration_cap()
_r27 = _im("27_momentum_screener")   # momentum strategy's dual-timeframe screener (see MOMENTUM_ section)

try:
    _r25 = _im("25_ml_forecast_signal")
    calibrate_drift_flags = _r25.calibrate_drift_flags
    is_ml_timeframe_cached = _r25.is_ml_timeframe_cached
    ML_TIMEFRAME_PEEK_AVAILABLE = True
except Exception:
    calibrate_drift_flags = None
    ML_TIMEFRAME_PEEK_AVAILABLE = False

try:
    _r26 = _im("26_walkforward_validation")
    is_best_model_cached = _r26.is_best_model_cached
    BEST_MODEL_PEEK_AVAILABLE = True
except Exception:
    BEST_MODEL_PEEK_AVAILABLE = False

try:
    _r21 = _im("21_optimal_control")
    is_best_controller_cached = _r21.is_best_controller_cached
    BEST_CONTROLLER_PEEK_AVAILABLE = True
except Exception:
    BEST_CONTROLLER_PEEK_AVAILABLE = False

try:
    _r16 = _im("16_backtesting")
    get_cached_quantile_timeframe = _r16.get_cached_quantile_timeframe
    is_quantile_timeframe_cached = _r16.is_quantile_timeframe_cached
    QUANTILE_TIMEFRAME_AVAILABLE = True
except Exception:
    QUANTILE_TIMEFRAME_AVAILABLE = False


@contextmanager
def _skip_uncached_walkforward_selection():
    """Temporarily disables 17_trade_planner.py's ML_AVAILABLE /
    WALKFORWARD_MODEL_SELECTION / CONTROLLER_WALKFORWARD_SELECTION for one
    generate_plan() call, restoring them in a finally block. NOT a
    lookahead concern (that's what these same three flags already do in
    16_backtesting.py's trade_planner_lookahead_guard(), for the opposite
    direction -- disabled during a backtest so today's live cache can't
    leak into a historical call) -- this is a pure per-cycle-cost budget:
    reuses the SAME "fall back to the plain/heuristic path instead of the
    walk-forward-selected one" toggle already proven safe there, applied
    here when a ticker's ML-timeframe/best-model/best-controller caches
    are all cold AND this cycle's sweep budget is already spent (see
    WALKFORWARD_SWEEP_BUDGET_PER_CYCLE below) -- confirmed 2026-07-28 these
    three uncached sweeps combined are comparable-or-worse cost than the
    quantile-timeframe sweep that originally motivated this pattern."""
    # 2026-10-05: was flipping _r17's MODULE globals -- not thread-safe under
    # the ThreadPoolExecutor this runs in (disabled ML for concurrent tickers,
    # and a save/restore race left the flags stuck False process-wide). Now a
    # per-thread override -- see 17_trade_planner._flag().
    with _r17.skip_walkforward_selection_this_thread():
        yield

ENTRY_PRICE_TOLERANCE = 0.015   # 1.5% (widened from 0.5% -- live_orders_log.csv
                                  # showed 42% of resting GTC entry brackets (8/19
                                  # resolved) expiring unfilled at the tighter
                                  # tolerance) -- Script 17's planned entry is the
                                  # prior bar's close, which is essentially always
                                  # stale by the time this actually executes. An IOC
                                  # limit at the EXACT planned price only fills if
                                  # live price happens to sit at that precise level
                                  # right now, which is rare -- allow up to this much
                                  # worse than planned instead of an exact-or-better
                                  # match, so real signals actually fill, accepting a
                                  # worse average entry price in exchange.

MAX_SPREAD_PCT = 0.005   # 0.5% -- Freqtrade's "SpreadFilter" ported 2026-09-11: confirmed this
                           # suite had NEVER rejected an entry for a wide bid-ask spread, only ever
                           # used the book to TIGHTEN the execution price toward it (see
                           # BOOK_PRICE_BUFFER below). A wide spread on entry is usually a wide
                           # spread on exit too -- it quietly eats the edge on a tight-stop
                           # strategy regardless of how good the signal is, and momentum/meanrevert
                           # both trade established majors/mid-caps where a spread this wide is
                           # itself a red flag (thin book right now, not a normal market condition).

MAX_ANCHOR_DIVERGENCE_PCT = 0.05   # 5% -- deliberately well above
                                  # ENTRY_PRICE_TOLERANCE/MOMENTUM_ENTRY_PRICE_
                                  # TOLERANCE, so this only fires on genuinely
                                  # stale data or a fast-moving market, not
                                  # routine noise. plan["entry"] can be up to
                                  # 12h stale (data_loader.py's daily-bar cache,
                                  # see get_live_mids() below) while the loop
                                  # itself runs every 15min; if the live mid has
                                  # drifted this far from that anchor, Script 17's
                                  # SL/TP model (built off the SAME stale anchor)
                                  # is likely stale too -- skip rather than trade
                                  # a mismatched risk profile.
MIN_LIVE_STOP_FRACTION = 0.5   # 2026-11-04: the divergence cap above allows up to 5%
                               # drift, but a plan's stop can be closer than that.
                               # DOGE meanrevert SHORT 11/4 15:23: plan anchor $0.07425,
                               # sl1 $0.07741 (+4.3%), live $0.0777 (+4.6%, under the cap)
                               # -> the sell filled at $0.07779, ABOVE its own stop, and
                               # the stop-market fired 1.5s later; tranche 2 and the
                               # re-protect repeated it 4s later. Skip when less than this
                               # fraction of the planned stop distance is left at the
                               # price actually sent.


def _stale_stop_reason(is_buy, entry_px, plan_entry, sl):
    """SKIP reason when the live entry price has already used up most of the
    planned stop distance (or crossed the stop), else None. Pure."""
    if not sl or not entry_px or not plan_entry:
        return None
    planned = abs(plan_entry - sl) / plan_entry
    left = (entry_px - sl) / entry_px if is_buy else (sl - entry_px) / entry_px
    if planned > 0 and left < MIN_LIVE_STOP_FRACTION * planned:
        return (f"stop ${sl:,.6g} is {left:+.2%} from the live entry ${entry_px:,.6g} "
                f"(planned {planned:.2%}) -- price already ran toward/through the stale stop")
    return None

BOOK_PRICE_BUFFER = 0.0005   # 5bps -- room for the live best bid/ask to tick
                                  # between the l2 snapshot and order submission.
                                  # Only ever TIGHTENS tolerant_entry_px toward
                                  # the real book (never widens it past the
                                  # ENTRY_PRICE_TOLERANCE/MOMENTUM_ENTRY_PRICE_
                                  # TOLERANCE ceiling above), so fill probability
                                  # never drops versus the flat-percentage price.

ORDERBOOK_IMBALANCE_DEPTH_LEVELS = 10   # top-N resting price levels summed on
                                  # each side -- see broker.get_order_book_imbalance().

ORDERBOOK_IMBALANCE_VETO_THRESHOLD = 0.35   # 2026-09-14, explicit user request:
                                  # "if we see a big sell in our order book, more
                                  # sellers than buyers, it's obvious we'll see a
                                  # major downfall, and vice versa." |imbalance|
                                  # (bid_vol-ask_vol)/(bid_vol+ask_vol) this far
                                  # AGAINST the trade's own direction is where the
                                  # size-taper below starts. Picked conservative
                                  # (needs roughly a 67.5/32.5 resting-size split in
                                  # the top ORDERBOOK_IMBALANCE_DEPTH_LEVELS levels)
                                  # since, unlike this file's other thresholds,
                                  # there's no way to backtest this one -- no stored
                                  # historical order-book snapshots exist anywhere in
                                  # this suite. _log_orderbook_imbalance() below
                                  # records every real check so this can be
                                  # recalibrated from actual live data once enough
                                  # accumulates, same "revisit once real data exists"
                                  # precedent as QUANTILE_TRANCHE_SHADOW_STEPS.

ORDERBOOK_IMBALANCE_MIN_MULT = 0.25   # 2026-09-15, explicit user request ("make our
                                  # gates less strict... whichever one is
                                  # mathematically sound") -- REPLACES the original
                                  # hard veto (a single cliff: |imbalance| at 0.34
                                  # against the trade did nothing, 0.36 killed the
                                  # trade entirely, identical treatment for a book at
                                  # 0.36 and one at 0.99). A discontinuous step
                                  # function is a weaker model of "how much should
                                  # this matter" than a monotonic taper is -- nothing
                                  # about resting-book imbalance implies a sharp
                                  # regime change exactly at 0.35, so a hard cutoff
                                  # there was never more than a convenient
                                  # simplification. _orderbook_imbalance_size_
                                  # multiplier() below now SCALES size continuously
                                  # from 1.0 at the threshold down to this floor as
                                  # |imbalance| approaches its theoretical max (1.0,
                                  # a fully one-sided book) -- still meaningfully
                                  # protective at genuine extremes, but a merely
                                  # moderate imbalance just past the threshold now
                                  # shrinks the position instead of killing it
                                  # outright. Never fully zero -- unlike the
                                  # meanrevert/weekly-fade gate (explicitly kept as
                                  # a HARD gate by direct user choice, see
                                  # _weekly_fade_confirmed's own docstring), this
                                  # signal was flagged from the start as unvalidated
                                  # and easily spoofed (see get_order_book_imbalance's
                                  # own docstring) -- a graduated size cut is the
                                  # mathematically defensible amount of trust to put
                                  # in it, a permanent hard block was not.

HYPERLIQUID_MIN_NOTIONAL = 10.0   # Hyperliquid rejects any order worth less
                                    # than this ("Order must have minimum value
                                    # of $10") -- the exchange's own hard floor,
                                    # not a target. See MIN_TRADE_NOTIONAL_FLOOR
                                    # below for the threshold this file actually
                                    # gates new entries on.

HIGH_CONVICTION_ALERT_THRESHOLD = 0.70   # 2026-07-21 -- alert on any actionable
                                    # LONG/SHORT plan at or above this conviction,
                                    # BEFORE _process_ticker()/_process_momentum_
                                    # ticker() even run, so it fires regardless of
                                    # whether the trade actually opens (already-
                                    # open position, notional/margin floor, size
                                    # rounds to 0, etc. all skip AFTER this point).
                                    # This is "here's a signal worth knowing about,"
                                    # separate from "here's what the bot did about
                                    # it" (the trade-open/failure alerts elsewhere).
                                    # LIVE mode only -- see call sites.

MIN_TRADE_NOTIONAL_FLOOR = 25.0   # self-imposed "is this worth doing" floor, above
                                    # HYPERLIQUID_MIN_NOTIONAL -- a position that
                                    # barely clears the exchange's bare $10 minimum
                                    # is still not worth the slippage/fees on a real
                                    # account, so this is what new entries are
                                    # actually gated on (raise/lower per your own
                                    # risk tolerance).

MIN_TRADE_MARGIN_FLOOR = 15.0   # self-imposed floor on actual MARGIN (notional /
                                    # leverage), separate from MIN_TRADE_NOTIONAL_
                                    # FLOOR -- high leverage can make a notionally-
                                    # fine trade collateralize with almost no real
                                    # money behind it (e.g. $25 notional at 10x is
                                    # only $2.50 of actual capital at risk). Both
                                    # floors must clear for a new entry to proceed.
                                    # Raised from $10 to $15 (2026-07-29) after a
                                    # live BNB trade -- entered fine at the bot's own
                                    # leverage, but ended up at $2.67 margin after a
                                    # MANUAL leverage change post-entry (10x). This
                                    # floor only ever runs once, at entry -- it can't
                                    # catch a later manual change; that's what the
                                    # continuous check in manage_open_positions()
                                    # (search MARGIN_FLOOR_ALERT) is for. The $5
                                    # buffer here just gives new entries more room
                                    # before ordinary price/leverage drift alone
                                    # could push them back under $10.

RESCUE_LEVERAGE_MIN = 1.0   # never rescue a margin-floor miss below fully-unlevered --
                                    # see _rescue_leverage_for_margin_floor()'s own docstring.

MEANREVERT_PRE_ALLOCATOR_MIN_CONVICTION = 0.15   # was 0.35 -- lowered 2026-10-01,
                                    # explicit user request ("fix anything not letting
                                    # trades in... idc about previous losses, just need
                                    # more trades for data"). Confirmed via two back-to-
                                    # back dry runs (same cycle, ~5min apart) that this
                                    # floor is the single biggest volume throttle right
                                    # now, well ahead of the stop-distance vetoes: ~20
                                    # candidates/cycle dropped here vs 4-5 vetoed for
                                    # wide stops. At 0.15, 13 of those 20 real candidates
                                    # (KPEPE/TIA/PENDLE/JTO/ONDO/RENDER/HYPE/VIRTUAL/
                                    # MORPHO/VVV/SPX/AERO/CASHCAT, all 0.15-0.32) now
                                    # reach the allocator; only the bottom 7 (BNB/UNI/
                                    # DOT/FIL/ETHFI/PENGU/TRUMP, all <0.15) still don't.
                                    #
                                    # 0.35's ORIGINAL 2026-09-15 justification (below)
                                    # was capital scarcity on a ~$199 account -- too many
                                    # weak candidates diluting a genuinely small pool,
                                    # most zeroed by the floor-enforcement re-solve
                                    # anyway. That specific constraint is much weaker now:
                                    # the account has grown substantially and margin
                                    # utilization was only 11.5% in both dry runs --
                                    # there's real headroom for more candidates to
                                    # compete for right now. The stop-distance vetoes
                                    # (MOMENTUM_MAX_STOP_PCT/MEANREVERT_MAX_STOP_PCT)
                                    # deliberately were NOT loosened alongside this --
                                    # those are this session's own validated, real-$
                                    # fix (+$199 combined guard-backtested effect) and
                                    # weren't even the main blocker in the dry runs;
                                    # loosening the one thing proven to help, instead of
                                    # the thing actually causing the drought, would be
                                    # the wrong lever for the same stated goal.
                                    #
                                    # Original 2026-09-15 comment, kept for context: after
                                    # a real-data review of a day the bot "barely made any
                                    # entries" (378 of 497 skips that day were "size rounds
                                    # to 0") -- traced to _run_portfolio_allocator()'s own
                                    # concave (sqrt) objective actively spreading that
                                    # smaller account's risk budget across 15-25
                                    # simultaneous meanrevert candidates every cycle (most
                                    # conviction 0.09-0.30), most of which then got zeroed
                                    # by the floor-enforcement re-solve anyway -- diluting
                                    # capital away from genuinely good candidates before
                                    # the solve even ran, not a bug in the solve itself.
                                    # Deliberately NOT a revival of the old MAX_CONCURRENT_
                                    # NEW_ENTRIES hard top-N truncation removed 2026-09-13
                                    # (see that comment) -- this filters by SIGNAL QUALITY
                                    # before the allocator runs, then lets the SAME
                                    # principled joint solve/floor-enforcement machinery
                                    # decide among the remaining pool -- additive to that
                                    # fix, not a reversion of it.

MEANREVERT_PRE_ALLOCATOR_MAX_CANDIDATES = 10   # generous backstop alongside the
                                    # conviction floor above, for an unusually
                                    # broad day where more than 10 candidates all
                                    # clear it -- keeps only the top 10 by
                                    # conviction. Rarely binds; the conviction
                                    # floor is the primary lever, this just caps
                                    # the worst case.

MAX_SAME_DIRECTION_NEW_ENTRIES_PER_CYCLE = 2   # 2026-09-30, added after tracing the single
                                    # biggest loss in the bot's history: 2026-09-24
                                    # 09:47:10-09:47:59, 4 simultaneous meanrevert SHORTs
                                    # (XPL/KAITO/JTO/FARTCOIN) all lost when a broad market
                                    # pump ran over all of them together -- -$40.95 of the
                                    # bot's entire -$61.93 all-time net realized pnl from one
                                    # 50-second window. portfolio_allocator.py's pairwise
                                    # copula tail-dependence guard (PAIR_TAIL_DEP_THRESHOLD,
                                    # fed by 18_copula_risk.py) didn't catch this: it's
                                    # PAIRWISE HISTORICAL correlation between specific
                                    # tickers, and these heterogeneous small-caps don't share
                                    # meaningful historical tail dependence even though they
                                    # moved together on this one live, regime-driven event --
                                    # a real gap, not a bug, in what that guard is designed to
                                    # measure. This is a cheap, correlation-agnostic backstop
                                    # applied to _cap_same_direction_concentration() below: if
                                    # the SAME strategy fires the SAME direction more than N
                                    # times in one cycle, that is one directional bet repeated
                                    # across N tickers, not N independent ones -- keep only
                                    # the top-conviction candidates and drop the rest,
                                    # regardless of what the copula guard's pairwise estimates
                                    # say. Picked by feel (half of the real 4-short cluster),
                                    # not swept -- same honesty as PAIR_BUDGET_FRAC's own
                                    # comment in portfolio_allocator.py.

MEANREVERT_COUNTER_BREAKOUT_SWING_MIN = 80.0   # 2026-10-27, after kPEPE (see
MEANREVERT_COUNTER_BREAKOUT_DAY_MIN = 65.0     # _apply_meanrevert_counter_breakout_veto).
MEANREVERT_COUNTER_BREAKOUT_VOLZ_MIN = 3.0     # Picked from that one incident, NOT swept
                                    # on history -- grade the logged vetoes before tuning.

MEANREVERT_FORECAST_BRANCH = False   # 2026-11-14 (user OK): generate_plan()'s mean-revert-
                                    # regime Kalman+MRAC fallback branch is OFF -- passed as
                                    # fc_total_threshold=inf below. meanrevert_param_study.py,
                                    # 58 coins 2025-02..2026-11, 4h-bar replay of the live rules:
                                    # that branch was 1032 of 1452 trades at -0.035R (-36.6R of
                                    # the -42.5R total); off: -6.2R. traded_assets_forecast.py:
                                    # its 5d sign hit rate is 49.3% over 6476 coin-days. The
                                    # quantile-extreme branch and the trending-regime branch
                                    # are unchanged. True restores the planner's 0.005 default.

MEANREVERT_MAX_STOP_PCT = 0.10   # was 0.05 -- raised 2026-10-01, explicit user request
                                    # ("maybe our bot is too strict", after an hour with only
                                    # XMR able to clear this cap). Checked live: 14 real
                                    # candidates that exact cycle, 13 of 14 over 5% (MEGA
                                    # 13.1%, CASHCAT 13.3%, BERA/WLD 11.9%, PUMP 11.2%, STX
                                    # 10.9%, 0G/VVV 9.9%, JTO 9.6%, ETHFI 7.3%, KBONK 7.0%,
                                    # TRUMP 6.9%, XLM 5.6%) -- the cap was working exactly as
                                    # designed, just unusually aggressively given that cycle's
                                    # real volatility. Re-ran the net-counterfactual check at
                                    # several thresholds before picking one: 5%->$85.82net
                                    # (71 blocked), 7%->$75.43 (45), 10%->$31.59 (22), 13%+->
                                    # NEGATIVE ($-2.09, 5 blocked) -- protection is real but
                                    # not flat, and it inverts past ~13%. 10% keeps genuine,
                                    # positive validated protection (not zero) while clearing 7
                                    # of that cycle's 13 blocked candidates (XLM/TRUMP/KBONK/
                                    # ETHFI/JTO/VVV/0G) -- a real, meaningful volume unlock,
                                    # not just a token gesture. Deliberately NOT pushed to 13%+
                                    # (where the data says this stops helping at all) even
                                    # though the explicit ask was for more volume -- "idc about
                                    # previous losses" was about PRIORITIZING volume over
                                    # avoiding it, not a request to actively negative-EV trade.
                                    #
                                    # Original 2026-10-01 finding (below) is unchanged -- only
                                    # the cap itself moved; wide stops are still real, just
                                    # "wide" is now defined as >10%, not >5%.
                                    #
                                    # Original comment: real finding bucketing all 137 closed
                                    # meanrevert trades in live_orders_log.csv by their own
                                    # stop distance: 0-1.5% -> +$32.04 (26 trades), 1.5-3% ->
                                    # +$10.45 (29), 3-5% -> +$7.36 (15), 5%+ -> -$79.73 (67
                                    # trades) -- everything under 5% combined is profitable
                                    # (+$49.85 across 70 trades), everything over 5% is
                                    # catastrophic. Initially looked like a "regime" problem
                                    # (Low-Vol-Trend-tagged trades lost -$29.82, Mean-Revert-
                                    # tagged were breakeven) -- cross-tabbing regime against
                                    # stop distance killed that theory: wide-stop trades lose
                                    # almost identically in BOTH regimes (-$39.03 Low-Vol-
                                    # Trend, -$40.69 Mean-Revert), stop distance is the real,
                                    # unifying cause, same as MOMENTUM_MAX_STOP_PCT's own
                                    # finding just at a different breakpoint (meanrevert uses
                                    # a completely different SL formula -- 17_trade_planner's
                                    # GARCH/quantile-based sizing, not compute_squeeze_trade_
                                    # levels()'s cv-based one -- so there's no reason to
                                    # expect the same cutoff). Same "veto, don't resize"
                                    # philosophy -- see that constant's own comment for why.

HARD_MAX_SINGLE_POSITION_PCT = 65.0   # 2026-09-16, explicit user request following an
                                    # architecture review's point almost verbatim: "A
                                    # dumb, hard per-position cap that sits outside the
                                    # optimizer is cheap insurance." portfolio_allocator.py's
                                    # joint solve is an OPTIMIZER with a fallback path --
                                    # _run_portfolio_allocator()'s own `except Exception`
                                    # branch leaves every candidate at its RAW pre-
                                    # allocation size if the allocator fails entirely, not
                                    # just a cvxpy solver hiccup. MAX_POSITION_PCT itself is
                                    # 100% for main/restart (deliberately raised 2026-07-30,
                                    # "the joint portfolio_allocator is the real backstop
                                    # now, not this cap alone" -- true only while the
                                    # allocator IS actually running correctly, not a given
                                    # if it silently fails or a conviction input is
                                    # miscalibrated). This is a SEPARATE ceiling applied
                                    # unconditionally by _apply_hard_position_cap() right
                                    # after _run_portfolio_allocator() returns, regardless
                                    # of whether that call succeeded, used its proportional
                                    # fallback, or failed outright -- true defense in depth,
                                    # not nested inside the thing it's meant to backstop.
                                    # 65.0 reuses the already-considered ceiling the (now-
                                    # abandoned) "aggressive" profile used for its own
                                    # max_position_pct, applied universally here rather
                                    # than per-profile since this is a last-resort backstop,
                                    # not a risk-tier dial -- expected to rarely, if ever,
                                    # actually fire in normal operation.

MIN_EQUITY_FLOOR = 50.0   # was 100.0 -- lowered 2026-09-16, recalibrated for
                            # the fresh wallet started that day at $89.69
                            # after the old wallet was drained (revenge-
                            # trading incident + withdrawals -- see that
                            # day's log). The prior $100 was set 2026-07-29
                            # against the OLD wallet's own size ("i cant
                            # lose 150") and was never meant as a universal
                            # constant -- left unchanged, it sat ABOVE the
                            # new wallet's entire balance, permanently
                            # blocking every new entry regardless of
                            # performance. $50 keeps the same spirit (stop
                            # opening new risk once meaningfully underwater)
                            # recalibrated to the new starting equity --
                            # adjust directly if $50 isn't the right number.
                            # Absolute-dollar backstop: if combined equity is
                            # at or below this, no NEW entries are placed
                            # this run (or any run, until equity recovers
                            # above it). Does NOT touch existing positions --
                            # each one already has its own live SL/TP
                            # managing it, and force-closing everything
                            # mid-drawdown could realize losses at exactly
                            # the wrong moment. Works alongside the
                            # percentage-based OVERALL_DRAWDOWN_KILL_SWITCH_PCT
                            # below -- whichever gate trips first blocks new
                            # entries.

KILL_SWITCH_CONFIDENCE = 0.05   # 2026-10-30 (user: replace the flat 60% with "the
                            # equation professional gamblers use"). Kelly drawdown
                            # law: betting a fraction c of full Kelly on a real edge,
                            # P(ever falling D below peak) = (1-D)^(2/c - 1). Solve
                            # for the D that a genuine edge reaches only this often:
                            #   D = 1 - alpha^(c / (2 - c))
                            # c = risk_guards.KELLY_FRACTION (quarter-Kelly) ->
                            # D = 1 - 0.05^(1/7) = 34.8%. A drawdown past that is
                            # 95% evidence the edge is gone or sizing is above
                            # quarter-Kelly, so stop opening new risk.


def kelly_drawdown_limit(kelly_fraction: float, confidence: float) -> float:
    """Drawdown D with P(ever reaching D) = confidence under fractional-Kelly
    betting: (1-D)^(2/c - 1) = confidence."""
    return 1.0 - confidence ** (kelly_fraction / (2.0 - kelly_fraction))


OVERALL_DRAWDOWN_KILL_SWITCH_PCT = 0.30
                            # 2026-11-09: flat 30% (user: "do 30%"), tighter than the
                            # Kelly-derived ~0.348 (kelly_drawdown_limit above, kept
                            # for reference); was flat 0.60 before 10/30
                            # account-wide, peak-equity-relative
                            # kill switch (2026-07-29, explicit user request:
                            # "what percentage of [the account] should we lose
                            # before automatic stop"). Same mechanism as
                            # MOMENTUM_DRAWDOWN_KILL_SWITCH_PCT below (peak-
                            # equity watermark persisted in a small JSON state
                            # file, drawdown = 1 - equity/peak), generalized to
                            # gate NEW entries for BOTH strategies, not just
                            # momentum's own. On top of (not instead of)
                            # MIN_EQUITY_FLOOR/margin-utilization -- whichever
                            # gate trips first blocks new entries; existing
                            # positions keep their own live SL/TP regardless.
                            # 60% is the user's own stated example off a ~$200
                            # starting balance, not a mathematically derived
                            # optimum -- tune here if that changes.

MAX_ADVERSE_HOLD_DAYS = 4.0   # stale-thesis exit (2026-07-24, explicit user
                            # request): a position held this many days while
                            # STILL not profitable gets closed regardless of
                            # what the model's own current signal says --
                            # confirmed real failure mode (XMR): a mean-
                            # revert short kept being held against a genuine
                            # multi-day trend without the signal ever
                            # flipping to force a close via ordinary signal-
                            # invalidation. A thesis that hasn't worked in
                            # this many days isn't earning the benefit of
                            # the doubt anymore. Deliberately NOT exempting
                            # adopted/momentum positions the way signal-
                            # invalidation below does -- this is a blunter,
                            # different protection (time-in-a-loser), not a
                            # disagreement with a live signal.
                            #
                            # Now the FALLBACK default only -- see
                            # MAX_ADVERSE_HOLD_DAYS_BY_STRATEGY below
                            # (2026-08-05) for the strategy-aware version this
                            # flat number was too blunt for.

MAX_ADVERSE_HOLD_DAYS_BY_STRATEGY = {
    # Script 48's momentum/exhaustion positions require BOTH the swing (4h)
    # and day (15m) timeframes to confirm at entry, but entry/SL/TP are
    # sized off the DAY (15m) timeframe -- this is fundamentally a fast
    # thesis, not a multi-day one. Confirmed against real data (2026-08-05):
    # AVAX (opened 2026-08-03 20:15, momentum) had its swing explosion score
    # collapse 67->41 with negative acceleration within ~20h of entry, per
    # Script 27's own screener re-run -- the thesis was visibly dead within a
    # day, yet the OLD flat 4.0d threshold would have given it 2.4 MORE days
    # to bleed before anything automated acted (the user closed it manually
    # at 1.6 days, ahead of what the bot would have done). DOT (opened
    # 2026-08-04 14:57, momentum) showed the same ~20h decay pattern.
    "momentum": 1.5,
    # 21 -> 5 (2026-08-14, data-driven revision). The HORIZON_DAYS=21
    # rationale above was never actually tested against this account's own
    # behavior -- it borrowed Script 17's Monte-Carlo simulation horizon,
    # not an observed hold time. Checked against every real closed trade
    # across both wallets (live_orders_log.csv + aggressive_orders_log.csv,
    # 55 closes, full ~11-day live history to date): 100% resolved via
    # SL/TP within 2.0 days, meanrevert losers specifically averaging 0.67d
    # (16h), max 1.66d -- the 21d timer has never once fired; SL/TP always
    # got there first, by 10x+. A meanrevert position still open and
    # underwater past a few days is already a behavioral outlier versus
    # everything this account has done live, not mid-way through a normal
    # multi-week thesis. 5d keeps ~2.6x headroom over the longest real
    # trade ever observed (1.9d) for the small-sample caveat (only 19
    # meanrevert closes, one market window) while making this an actual
    # backstop instead of a number that structurally can't bind. Revisit
    # as more live history (esp. any trade that runs past a few days)
    # accumulates -- see conversation log 2026-08-14 for the full analysis.
    # 5 -> 3 (2026-11-14, user OK): meanrevert_param_study.py stale-exit sweep, 58 coins
    # 2025-02..2026-11: 3d -0.022R/trade vs 4d -0.029R and 7d -0.033R, better in both the
    # pre- and post-2026-05 halves; 1-2d cut too many trades that later recovered.
    "meanrevert": 3.0,
}

MAX_PORTFOLIO_MARGIN_UTILIZATION_PCT = 90.0   # was 60.0 -> 80.0 (2026-07-29) -> 90.0
                            # (2026-09-30, explicit user request; real utilization was
                            # only 15.8% of equity at the time -- this ceiling wasn't
                            # binding, raising it changes how much room is available
                            # once more positions stack up, not that day's behavior).
                            # OVERALL_DRAWDOWN_KILL_SWITCH_PCT above is the primary
                            # account-level brake -- this is a separate, book-wide cap
                            # on already-committed margin (existing positions), as a %
                            # of equity, before NEW entries are blocked outright.
                            # apply_portfolio_risk_adjustments()'s gross-exposure cap
                            # only ever looked at the trades being considered THIS
                            # cycle -- it had no visibility into margin already
                            # committed by positions opened on prior days, which is
                            # exactly how the book crept up to 98% margin utilization
                            # with nothing ever flagging it. This is a hard binary gate
                            # (blocks ALL new entries once already at/above the
                            # ceiling), not a partial-headroom calculation -- simpler
                            # to verify is worth more than precision here. Existing
                            # positions and their SL/TP are untouched either way.

LIVE_EXECUTE_CRISIS_PILOT = False   # Script 17's Crisis-regime pilot (H-inf-only,
                            # walk-forward-gated, 1x-leverage-capped) is paper-tracked
                            # via Script 29's trade_outcomes_log.csv (regime="Crisis")
                            # first. Flip to True only after reviewing enough resolved
                            # Crisis-tagged paper trades there to trust it with real capital.
                            # Reconciliation (pending-bracket fills, closed-
                            # trade P&L) still runs either way.

MOMENTUM_LIVE_ENABLED = True   # was False -- flipped 2026-07-22 after the soak
                            # period confirmed adoption attribution and signal-
                            # invalidation behave correctly (see 2026-07-20 plan's
                            # Verification section, and the day+ of adopted
                            # positions -- ONDO, LDO -- tracking cleanly with no
                            # cross-strategy collisions). With --enable-momentum on,
                            # the ENTIRE merged pipeline now runs for real (screener
                            # scan, adoption, per-strategy signal-invalidation,
                            # ratchet, logging, AND new entries) -- this flag used to
                            # be the one thing still held back, gating whether
                            # _process_momentum_ticker() actually calls
                            # broker.bracket_entry() under --live.

NEWS_LIVE_ENABLED = True   # was False -- flipped 2026-09-14 on EXPLICIT user instruction
                            # ("live wire it"), same day this strategy was merged in from
                            # the standalone news_entry_bot.py. Stated plainly, not glossed
                            # over: unlike MOMENTUM_LIVE_ENABLED's flip (2026-07-22, after a
                            # real soak period confirmed adoption attribution and signal-
                            # invalidation behaved correctly across actual dry-run cycles),
                            # this one has NOT been separately soaked dry-run first -- the
                            # user's own instruction was to wire it live immediately, not
                            # after a watch period. This signal also has NO backtest at all
                            # (see NEWS_* constants' own comment, and news_entry_bot.py's
                            # original "HONEST LIMITATION" the merge carried forward) -- the
                            # deterministic-vs-AI-autonomous scan logic and the sizing/
                            # allocation/entry-lock/max-hold machinery around it ARE tested
                            # (tests/test_news_strategy.py, 16 tests, plus the shared
                            # _process_ticker-derived entry path momentum already proved
                            # out live), but the SIGNAL ITSELF is genuinely unvalidated.
                            # Flip back to False if real cycles show it behaving badly.

# Tranche averaging is switched PER PROFILE: RISK_PROFILES[...]["enable_tranche_
# averaging"]. (A module-level ENABLE_TRANCHE_AVERAGING = True used to sit here
# that nothing read -- flipping it did nothing; removed 2026-10-28.) What it does:
                            # bounded 2-tranche scale-in: splits a trade's
                            # already-computed risk-budgeted size into two equal
                            # entries -- the original planned entry, and one
                            # contingent "add" at a worse price if it fires before
                            # the original stop. NOT unbounded martingale: total risk
                            # across both tranches is capped at exactly what ONE
                            # normal single-entry trade risks today (see
                            # reconcile_tranches()'s final-stop math) -- averaging in
                            # changes the entry price distribution, never the total
                            # dollar risk. Set a profile's flag False for plain
                            # single-bracket behavior.
TRANCHE_ADD_FRACTION = 0.5   # tranche 2 triggers this fraction of the way from the
                            # original entry to the original SL1 (0.5 = halfway) --
                            # meaningfully adverse but with room left before the
                            # stop that would otherwise close tranche 1 alone.
                            # Still the FALLBACK value for _quantile_tranche2_target()
                            # below (used whenever the quantile computation can't run
                            # for some reason) -- not dead, just no longer the primary
                            # formula as of 2026-09-14.

# Quantile-based tranche-2 pricing (2026-09-14, promoted from shadow-only
# to LIVE after the 20-asset backtest -- explicit user decision: "we saw
# enough data to support this hypothesis"). Real numbers behind the call
# (see chat this was built in): fixed-fraction tranche-2 averaged +0.998%
# across 20 real momentum trades this week (9/20 filled); the q70 step
# specifically averaged +1.084% (16/20 filled) -- the best balance of
# fill rate and return among every step tested (q60-q90). Replaces
# TRANCHE_ADD_FRACTION as the PRIMARY tranche-2 formula; that constant
# stays as the fallback (see its own comment) for when quantile_levels()
# can't be computed (insufficient history, fetch failure) -- this NEVER
# blocks a real entry over a data problem, same fail-open contract as
# every other check in this file. _log_shadow_quantile_tranche() (below)
# keeps running alongside this -- now a MONITORING log (is q70 still the
# best choice as more real data accumulates) rather than a pre-decision
# one.
QUANTILE_TRANCHE_LIVE_STEP = 0.90   # was 0.70 -- moved 2026-10-31 (user OK) after the
                                      # 10/30 quantile-levels study: q90 beat q70 by +0.13R,
                                      # stable across halves. Trigger case: XPL 10/30 short,
                                      # q70 added only +1.0% above tranche 1 (avg 0.0809, mid-
                                      # range); q90 = +5.6% (0.0849), at the 0.0837-0.0866
                                      # resistance. Fewer adds fill; the study counts that.
                                      # SHORT reads this quantile directly; LONG mirrors
                                      # at round(1.0 - this, 2).
TRANCHE2_MIN_STOP_GAP_FRACTION = 0.25   # 2026-11-05, GRAM: q90 landed past the stop, got
                                      # clamped to sl1 + 1% of the stop distance (1.1378 vs SL
                                      # 1.1376, 0.02% of price), filled 1s before the stop fired,
                                      # and the stop only covered tranche 1 -- ~-$10. An add this
                                      # close to the stop can only fill on the way to a stop-out,
                                      # so it's skipped entirely; tranche 1 stays half size.


def _tranche2_too_close_to_stop(entry: float, sl1: float, target: float) -> bool:
    """True when the tranche-2 add sits within TRANCHE2_MIN_STOP_GAP_FRACTION
    of the stop distance from sl1 -- see that constant's own comment."""
    stop_dist = abs(sl1 - entry)
    if stop_dist <= 0:
        return False
    return abs(sl1 - target) < TRANCHE2_MIN_STOP_GAP_FRACTION * stop_dist


def _quantile_tranche2_target(ticker: str, direction: str, entry: float, sl1: float,
                              step: float = QUANTILE_TRANCHE_LIVE_STEP):
    """Computes the tranche-2 trigger price from the ticker's own recent
    return-distribution quantile ladder (17_trade_planner.quantile_levels())
    instead of a fixed fraction of the stop distance -- see this function's
    own 2026-09-14 promotion comment above for why. Falls back to the old
    TRANCHE_ADD_FRACTION formula on ANY failure (missing symbol mapping,
    insufficient history, fetch error, a computed level landing on the
    wrong side of entry) -- a data problem here must never block or
    corrupt a real tranche-2 order, only fall back to the previously-
    live, already-proven formula. Clamps the result to sit strictly
    between entry and sl1 (with a 1% buffer off each) regardless of
    source -- a quantile level is data-driven and could in principle
    land beyond the stop for a young/thin-history ticker; the tranche
    add must never trigger somewhere tranche 1's own stop would already
    have fired first."""
    # 2026-11-09 (user: "2nd limit should be at the 90th quantile if short or
    # 10th if long" -- NXPC's add sat at the halfway point because the quantile
    # lookup failed in that process and this silently used the old 50% formula).
    # No quantile -> no add (None): the caller skips tranche 2 and tranche 1
    # stays half size. Never a midpoint add.
    fallback = None
    try:
        import data_loader as dl   # local import, see _process_ticker's own comment on why
        symbol = dl.SYMBOLS.get(ticker) or dl.COMMON_SYMBOLS.get(ticker)
        if not symbol:
            return fallback
        # closed bars only (2026-11-27): the planner's own quantiles are built from
        # closed daily bars since 2026-11-26; a partial day's return here put the
        # add level on a different distribution than tranche 1's.
        df = dl.drop_forming_bar(dl.fetch_ohlcv(symbol, period_days=90))
        if df is None or len(df) < 30:
            return fallback
        returns = df["log_return"].dropna()
        if len(returns) < 30:
            return fallback
        is_short = direction == "SHORT"
        q = step if is_short else round(1.0 - step, 2)
        levels = _r17.quantile_levels(returns, entry, lookback=min(60, len(returns)), quantiles=[q])
        target = levels.get(q)
        if target is None:
            return fallback
        lo, hi = sorted([entry, sl1])
        buffer = (hi - lo) * 0.01
        if buffer <= 0:
            return fallback
        return float(max(lo + buffer, min(target, hi - buffer)))
    except Exception:
        return fallback

# PROFIT_RATCHET_TRIGGER_PRICE_PCT (raw favorable price move, e.g. 0.01 =
# 1%, at which a tracked position's live SL first gets pulled to breakeven
# -- FIXED 2026-09-11, was ROE-based, see module docstring for the real bug
# this replaced) and PROFIT_RATCHET_LOCK_FRACTION (fraction of the peak
# favorable move locked in once triggered) are tuned PER PROFILE below in
# RISK_PROFILES, not here -- conservative locks in earlier/tighter (protect
# capital fast), aggressive later/looser (give higher-leverage moves room to
# run). Static TP1/TP2 (see module docstring) only protect profit if price
# happens to touch the exact planned target -- a position can spike near TP
# without ever touching it, then reverse all the way back to breakeven or
# worse while the SL never moves from its original entry-time level. manage_open_positions() closes
# that gap; the SL only ever moves in the position's favor once triggered --
# a pullback after a new peak still exits at the better level already locked
# in, never back toward the original entry-time stop.
PROFIT_RATCHET_DISABLED_STRATEGIES = {"momentum"}   # 2026-11-04: meanrevert re-enabled at
                            # 2.5% / 0.80 (main preset below) -- replay of 25 executed + 21
                            # blocked liquid meanrevert brackets 10/9-11/4, 15m bars, 0.15-0.40%
                            # stop slippage: +0.34R/trade vs no trailing [90% CI +0.18,+0.49],
                            # p~0.001, both samples and halves positive; every trigger 1-4% x
                            # lock .5-.9 cell beat none. Trades were running +3-4% then
                            # reversing to the full -1R before the ~7.5% TPs. Momentum: no
                            # trailing setting beat its q60/q85 TP ladder -- stays off.
                            # History: 2026-10-06, explicit user
                            # request ("closing the position too early"). blocked_trade_sim.py
                            # replay of real entries (original SLs recovered from the exchange):
                            # meanrevert no-ratchet +0.071R/trade vs +0.044R at 2%/.65 (+0.027R
                            # at the old 1%/.50); momentum -0.136R vs -0.186R at its 0.8%/.40.
                            # Exits are now the original SL + TP1/TP2 (momentum: TP1) only.
                            # News keeps its ratchet (not evaluated). Win rate will DROP
                            # (sim: ~83% -> ~62% meanrevert) while average win roughly doubles.
                            # Remove a strategy from this set to re-enable its ratchet.
PROFIT_RATCHET_MIN_STEP_PCT = 0.005   # only cancel/replace the live SL when the new level
                            # is at least this much better than the current one -- avoids
                            # cancel/replace churn (and its API/latency cost) every single
                            # cycle for noise-sized moves. Shared across profiles -- an
                            # anti-noise engineering threshold, not a risk preference.

# Three risk-tiered bots, three separate wallets, ONE engine -- everything
# above/below this block (reconciliation, tranche-averaging, retry/backoff)
# was built and debugged against real failure modes and must never be
# duplicated per bot. Only the risk
# parameters differ per profile; the signal/controller stack
# (17_trade_planner.py's generate_plan, which already runs every trade
# through the LQR/RSLQR/H-infinity controllers) is identical across all
# three -- this changes how much leverage/risk headroom that stack is
# ALLOWED to use, not how it decides anything.
#
# max_risk_pct/max_leverage/max_position_pct of None means "use
# 17_trade_planner.py's own module constants unchanged" -- this is what
# keeps "main" and "testnet" byte-for-byte identical to this file's
# pre-multi-profile behavior; only "aggressive"/"conservative" actually
# override anything.
#
# max_risk_pct 0.08 -> 0.02 for main/restart/testnet/fade (2026-09-14,
# explicit user ask for "mathematically best" leverage/risk, answered with
# a Kelly-criterion pass over this suite's own real closed-trade history
# instead of just raising numbers): meanrevert's actual measured edge on
# 41 closed trades was win%=51.2%, avg_win=1.29%, avg_loss=1.28% ->
# expectancy +0.037%/trade, full-Kelly f*=2.9% of capital, half-Kelly
# (the standard practical safety margin against a noisy point estimate
# from a fairly small sample) =1.4%. The PRE-EXISTING 0.08 (8%) was
# 5-6x above even full Kelly -- and the code's own long-standing comment
# on MAX_POSITION_PCT already admitted "every trade so far has hit
# [that cap], not MAX_RISK_PCT," meaning risk-based sizing wasn't even
# the actual binding constraint most of the time. 0.02 lands a bit above
# half-Kelly (hedges the small-sample uncertainty toward slightly more
# size, not less) and well under full Kelly. Leverage/position-pct caps
# themselves (max_leverage, max_position_pct) are left at None/unchanged
# -- this is a risk-per-trade tightening, not a leverage increase; the
# user's own request for higher leverage was answered with this instead,
# since the measured edge doesn't support sizing up. Momentum
# (MOMENTUM_MAX_RISK_PCT, still 0.045) and news (NEWS_MAX_RISK_PCT,
# still 0.03) are untouched here -- momentum's own Kelly on this same
# sample came out NEGATIVE (n=57, expectancy -0.035%/trade), but that
# sample is partly pre-dated by this session's own collision/timezone/
# allocator fixes, so cutting it further on a possibly-stale sample
# wasn't judged as sound as this meanrevert change; revisit once
# momentum has a cleaner post-fix track record. News has zero closed
# trades yet, so no data-driven change is possible there at all.
RISK_PROFILES = {
    "main": dict(
        # max_leverage/quantile_extreme_pct (2026-09-15, explicit user
        # request: "i want to trade with max leverage hence i want to
        # perfect our entry... do both but use higher confidence at a
        # better percentile of your quantile dist") -- this is the EXACT
        # pairing "aggressive" already validated below (raised 2026-07-30,
        # also explicit user request): a higher leverage ceiling paired
        # with a RARER, more extreme quantile-signal requirement before
        # meanrevert's regime_id==1 branch fires at all, not the same
        # everyday 90th-percentile signal just sized up. Reusing
        # aggressive's own already-reasoned-through numbers (25.0 / 0.97)
        # rather than inventing new ones -- NOT switching to the
        # "aggressive" profile itself, which shares main's exact wallet
        # credentials and was abandoned 2026-08-19 after real double-order
        # losses (see project_aggressive_shares_main_wallet_bug memory) --
        # that bug is a wallet-credential problem, unrelated to whether
        # this leverage/quantile pairing itself is sound, so it's applied
        # directly to main here instead.
        #
        # Flagged directly to the user before this change: leverage is a
        # SIZING question, not a signal-quality one -- Kelly criterion
        # says every signal, however good, has an OPTIMAL leverage/size,
        # and going materially past ~2x that optimum makes long-run
        # expected growth rate NEGATIVE even though each individual bet
        # still has positive expected value (this is why max_risk_pct
        # below is Kelly-derived and, on explicit request, deliberately
        # NOT raised alongside this -- only the CEILING calc_leverage()
        # can reach moved, not the risk-per-trade budget that decides how
        # much of that ceiling actually gets used). Raising the ceiling
        # doesn't force every trade to max leverage -- calc_leverage()'s
        # own conviction/vol-scaled formula still decides how much of it
        # any single trade actually uses.
        # max_leverage "exchange_max" (2026-09-16, explicit user request,
        # "i want to use max leverage", asked again after the 25.0 below
        # was already the answer to that same request on 2026-09-15 --
        # confirmed this time that a flat 25.0 wasn't actually reaching
        # "max" for every coin: Hyperliquid's own per-coin ceiling varies
        # (BTC 40x, ETH 25x, DOGE/ZEC 10x, MORPHO/ATOM 5x, confirmed live
        # via info.meta()) and is usually BELOW 25 anyway -- both positions
        # open that night (DOGE, MORPHO) were already capped by the
        # exchange itself, not by this number, so raising main's own
        # ceiling further wouldn't have changed anything for them. The
        # sentinel (handled where plan_kwargs is built + per-ticker in
        # _build_plan_for_ticker, since it needs broker.get_max_leverage())
        # means "use each coin's own real exchange ceiling," not a fixed
        # number -- BTC/ETH can now actually reach their own real max,
        # while small-caps stay exactly as capped as they always were
        # (their exchange ceiling was never 25 in the first place). Same
        # Kelly-criterion caveat as before still applies: this raises the
        # CEILING calc_leverage() can reach, not the risk-per-trade budget
        # that decides how much of it any single trade actually uses.
        max_risk_pct=0.01, max_leverage="exchange_max", max_position_pct=None,   # was 0.02 -- halved 2026-10-09 (see MIN_ENTRY_24H_VOLUME_USD comment; no positive edge shown yet)
        max_portfolio_utilization_pct=MAX_PORTFOLIO_MARGIN_UTILIZATION_PCT,
        enable_tranche_averaging=True, quantile_extreme_pct=0.97,
        # 2026-10-05, user OK'd "loosen a bit": was 0.010 / 0.50. blocked_trade_sim.py
        # replay of 76 real meanrevert entries (original SLs recovered from the exchange):
        # 1%/.50 = +0.027R/trade (83% win, avg win 0.21R -- winners cut short, e.g. kBONK
        # 10/2 stopped at +$13.65 an hour before a further -8% dump); 2%/.65 = +0.044R,
        # better in both halves of the sample; 3%/.65 scored best (+0.123R) but was the
        # grid winner of 21, so the middle step. MEANREVERT ONLY -- momentum's ratchet
        # (MOMENTUM_RATCHET_*) left alone: negative at every setting, an entry problem.
        # Revisit before FOMC 10/27-28 and 12/8-9 (macro_events.EVENT_CALENDAR).
        # 2026-11-04: 2.5% / 0.80, re-enabled -- see PROFIT_RATCHET_DISABLED_STRATEGIES.
        profit_ratchet_trigger_price_pct=0.025, profit_ratchet_lock_fraction=0.80,
    ),
    "restart": dict(
        # 2026-08-07, explicit user ask -- byte-for-byte the SAME preset as
        # "main" (this is a clean wallet running the SAME current logic,
        # not a new risk tier or a new strategy). Exists only so a fresh
        # wallet's own equity/peak-drawdown/adoption/log history starts
        # clean, unpolluted by "main"'s accumulated manual trades, the ENA/
        # ADA incidents, and every state-file patch made investigating them
        # this week. Own config.restart.json wallet, own *_orders_log.csv /
        # *_gate_state.json (standard --profile remap below) -- never
        # shares anything with "main".
        max_risk_pct=0.02, max_leverage=None, max_position_pct=None,
        max_portfolio_utilization_pct=MAX_PORTFOLIO_MARGIN_UTILIZATION_PCT,
        enable_tranche_averaging=True, quantile_extreme_pct=None,
        profit_ratchet_trigger_price_pct=0.010, profit_ratchet_lock_fraction=0.50,
    ),
    "aggressive": dict(
        max_risk_pct=0.15, max_leverage=25.0, max_position_pct=65.0,
        # 75.0 -> 80.0 (2026-08-03, explicit user ask -- momentum entries
        # were frequently "would exceed utilization ceiling" skips).
        # Raised to match MAIN's own ceiling, not above it -- aggressive's
        # per-trade risk is already bigger (25x leverage / 65% position
        # cap vs main's 15x/50%), so keeping this tier's headroom
        # tighter-or-equal to main, never looser, was the original design
        # intent (see this dict's own historical comments) and stays true
        # here even though the number went up.
        max_portfolio_utilization_pct=80.0,
        enable_tranche_averaging=True,
        # Higher-leverage, higher-conviction tier -- let winners run further
        # before capping upside (higher trigger, smaller locked fraction)
        # rather than protecting profit as eagerly as the other tiers.
        profit_ratchet_trigger_price_pct=0.015, profit_ratchet_lock_fraction=0.35,
        # 2026-07-30 (explicit user ask): this tier shouldn't just take
        # main's exact same trades at bigger size/leverage -- its own
        # quantile-extreme entry branches (generate_plan's regime_id==1
        # mean-revert and regime_id==2 crisis-pilot) should require a
        # rarer, more extreme move before firing at all. 0.90 -> 0.97
        # (user suggested 95-99th percentile; 0.97 splits that range) --
        # fewer trades, each one a more genuinely extreme setup, to offset
        # the much larger size each one is taken at.
        quantile_extreme_pct=0.97,
    ),
    "conservative": dict(
        max_risk_pct=0.03, max_leverage=5.0, max_position_pct=30.0,
        max_portfolio_utilization_pct=35.0,
        enable_tranche_averaging=False,   # simplest, most predictable behavior for the cautionary tier
        # Capital-protection tier -- lock in gains earlier and harder than
        # the other tiers, consistent with its lower risk/leverage ceilings.
        profit_ratchet_trigger_price_pct=0.007, profit_ratchet_lock_fraction=0.65,
        quantile_extreme_pct=None,   # safety here already comes from low size/leverage, not signal strictness
    ),
    "testnet": dict(
        max_risk_pct=0.02, max_leverage=None, max_position_pct=None,
        max_portfolio_utilization_pct=MAX_PORTFOLIO_MARGIN_UTILIZATION_PCT,
        enable_tranche_averaging=True, quantile_extreme_pct=None,
        profit_ratchet_trigger_price_pct=0.010, profit_ratchet_lock_fraction=0.50,
    ),
    "fade": dict(
        # 2026-08-07, explicit user ask -- a fully separate wallet
        # (config.fade.json) that takes the OPPOSITE side of every signal
        # this suite would otherwise act on. See _fade_plan() below for the
        # actual transform. Same risk caps as "main" (None -> 17_trade_
        # planner.py's own module defaults) -- this isn't about sizing
        # differently, it's about direction, so there's no reason to run it
        # hotter or cooler than the strategy it's inverting. Evidence for
        # this (2026-08-07): a per-trade replay of 42 real signals this
        # suite actually generated this week, faded and walked forward
        # against real subsequent price data, came out +$211.69 vs the
        # -$88.92 those same signals actually realized -- see this file's
        # git history / conversation log for the full replay, not just this
        # comment's summary. Still genuinely new and unproven live -- kept
        # on its own wallet, own state/log files (standard --profile
        # remapping below), so a bad run here can never touch the other
        # wallets' capital.
        max_risk_pct=0.02, max_leverage=None, max_position_pct=None,
        max_portfolio_utilization_pct=MAX_PORTFOLIO_MARGIN_UTILIZATION_PCT,
        enable_tranche_averaging=True, quantile_extreme_pct=None,
        profit_ratchet_trigger_price_pct=0.010, profit_ratchet_lock_fraction=0.50,
    ),
}


def _fade_plan(plan):
    """Mutates `plan` in place into its own mirror-image trade: opposite
    direction, same entry, SL/TP reflected around that entry -- "think about
    it like opening a long and short" (2026-08-07, user's own framing): the
    faded trade is a fresh, normally-shaped position on the OTHER side, not
    a relabeling of the original's sl1/tp1 fields. Concretely, each of sl1/
    tp1/tp2 keeps its OWN %-distance from entry (same magnitude the original
    plan used for that exact level) but flips to the other side of entry --
    NOT a swap of which field holds which price. A LONG with SL 5% below and
    TP 8% above becomes a SHORT with SL 5% ABOVE and TP 8% BELOW the same
    entry, same risk:reward shape, opposite side.

    Only touches direction/sl1/tp1/tp2 -- conviction, entry, ticker, and
    every other field the rest of this file's sizing/logging/adoption code
    reads stay untouched, so a faded plan flows through every downstream
    mechanism (position sizing off stop distance, leverage calc, adoption,
    ratchet, kill switches) exactly like a normal plan would. "NO TRADE"
    plans and any plan with a non-numeric/placeholder entry (17_trade_
    planner.py's flat-signal "-" strings) are left alone -- there's nothing
    to mirror on a plan that was never going to trade.

    Called ONLY when --profile fade (see RISK_PROFILES["fade"]'s own
    comment for why this mode exists and the evidence behind it), after
    cross-strategy conflict resolution has already picked a winner and
    before adoption/sizing/execution ever sees the plan."""
    direction = plan.get("direction")
    if direction not in ("LONG", "SHORT"):
        return
    entry = plan.get("entry")
    if isinstance(entry, str) or entry is None or entry == 0:
        return
    plan["direction"] = "SHORT" if direction == "LONG" else "LONG"
    for key in ("sl1", "tp1", "tp2"):
        level = plan.get(key)
        if level is None:
            continue
        dist = (level - entry) / entry
        plan[key] = entry * (1 - dist)


# ============================================================
# Momentum strategy constants (ported from 48_momentum_executor.py; see that
# file for the full derivation/rationale of each number, unchanged here).
# Prefixed MOMENTUM_ since several names collide with this file's own
# same-named constants at DIFFERENT values (e.g. ENTRY_PRICE_TOLERANCE is
# 1.5% for meanrevert's stale daily-bar entries, 0.4% for momentum's much
# fresher 15m-bar entries) -- momentum is its own risk tier, not folded into
# RISK_PROFILES, exactly as it was as a standalone script.
# ============================================================
MOMENTUM_EXPLOSION_SCORE_MIN = 65.0
MOMENTUM_EXHAUSTION_SCORE_MIN = 65.0
MOMENTUM_MAX_EXHAUSTION_FOR_LONG_ENTRY = 50.0   # see 48_momentum_executor.py's own
                                # MAX_EXHAUSTION_FOR_LONG_ENTRY for the full derivation
                                # (2026-08-14, ACE/AVAX same-day incidents) -- ported here
                                # unchanged since THIS function, not the standalone script,
                                # is what actually placed both real trades (main/aggressive
                                # --enable-momentum). Don't buy an EXPLOSIVE breakout that's
                                # simultaneously already reading as overextended/ripe-for-
                                # reversal on Script 27's own exhaustion_score.
MOMENTUM_DAILY_LEVEL_PROXIMITY_PCT = daily_structure.DEFAULT_PROXIMITY_PCT   # 2.5% -- see
                                # daily_structure.py module docstring (2026-08-19). generate_
                                # momentum_signals() only ever looked at 4h/15m bars, no concept
                                # of where price sits on the actual daily chart -- happy to fire
                                # a fresh LONG right into overhead daily resistance or a fresh
                                # SHORT right into underlying daily support (backwards, and
                                # exactly the setup a squeeze off that level runs over -- SOL/
                                # XRP/UNI/ETH same day). This threshold is how close price has
                                # to be to an as-yet-uncleared daily level before that's vetoed.
STRUCTURE_BREACH_BUFFER_PCT = 0.015   # 2026-09-11, user observation confirmed real ("often
                                # times we open a short at resistance lvl and vice versa...
                                # eth was at resistance level and the news made it have a
                                # breakout") -- daily_structure.py's levels were already used
                                # at ENTRY (justify/veto a fade) but nothing ever checked
                                # AFTERWARD whether the faded level actually held. This is
                                # how far PAST the faded level price has to close before
                                # manage_open_positions() treats it as a decisive breach
                                # (not just a touch/wick) and closes the position -- see that
                                # function's structure-breach block. 1.5% -- deliberately
                                # smaller than MOMENTUM_DAILY_LEVEL_PROXIMITY_PCT (2.5%, the
                                # ENTRY proximity threshold) since this is a stricter "did it
                                # actually clear" test, not a "how close is close" one.
STRUCTURE_BREACH_SEVERE_MULT = 3.0   # 2026-09-11, fake-breakout/trap filter (see
                                # daily_structure.check_breakout_confirmation()'s docstring for
                                # the real incident: a mere intraday poke past a faded level can
                                # be a bull/bear trap that reverses, not a real break. A breach
                                # within [1x, 3x) of STRUCTURE_BREACH_BUFFER_PCT past the level
                                # now WAITS for the last completed daily candle to confirm it
                                # before closing; a breach beyond 3x acts as its own evidence
                                # and closes immediately regardless -- a genuinely fast disaster
                                # (like a real news-driven breakout) shouldn't have to wait for
                                # a daily candle that might not close for hours.
MOMENTUM_STRUCTURE_FADE_RSI_OVERSOLD = 40.0     # 2026-08-19, explicit user request ("open
MOMENTUM_STRUCTURE_FADE_RSI_OVERBOUGHT = 60.0   # shorts and longs at support and
                                # resistance") -- see 48_momentum_executor.py's identical
                                # constants for the full rationale (ported unchanged, same
                                # convention as everything else in this MOMENTUM_ block).
                                # UNVALIDATED -- brand new, zero graded trade history.
MOMENTUM_STRUCTURE_FADE_CONVICTION_BASE = 0.55   # capped well below EXPLOSION/EXHAUSTION's
                                # usual 0.65-0.85 range until this has a track record --
                                # see 48_momentum_executor.py's identical constant.
MOMENTUM_STRUCTURE_FADE_LEVEL_SL_BUFFER_PCT = 0.005   # see 48_momentum_executor.py's
                                # identical constant -- without this the vol-based SL alone
                                # can sit inside the level the trade is betting will hold.
MOMENTUM_SIGNAL_PERSISTENCE_SCANS = 3   # 2026-08-21 -- THIS FILE, unlike
                                # 48_momentum_executor.py, never actually got this fix when it
                                # was ported ("ported unchanged from 48_momentum_executor.py",
                                # this function's own docstring) -- 48 got the persistence
                                # requirement 2026-08-05, this copy was already merged in by
                                # then and nobody backported it. Confirmed as a real gap
                                # (grep'd: zero persistence-related code in this file before
                                # this fix) and confirmed as the live mechanism behind the
                                # 2026-08-19/21 ETH chase-then-reverse pattern -- THIS file,
                                # not the standalone momentum script, is what actually placed
                                # those trades on main/aggressive, acting on a single-scan
                                # score crossing with zero confirmation. See 48's own comment
                                # on this constant for the LIT/AVAX/DOT/HYPE incident class
                                # this exists to prevent -- same fix, same number, now applied
                                # to the copy that's actually trading real money.
MAJORS_BREAKOUT_PERSISTENCE_SCANS = 2   # 2026-11-12 (user): BTC/ETH majors-breakout only.
                                # Replay of the 18 BTC/ETH majors-breakout episodes in
                                # bot_logs/main_live.log 10/26-11/13 (5m bars, live 1.7x target,
                                # 24h cap): entering on scan 1 +0.41R/trade (n=18), scan 2 +0.38R
                                # (n=9), scan 3 +0.01R (n=5). The 11/13 BTC dump reached 2/3 and
                                # was never entered. Every other momentum signal keeps 3.
MOMENTUM_CHASE_RSI_MAX = 90.0    # 2026-08-21, explicit user incident: ETH swing RSI hit 97.5
                                  # then 98.8 while the account tried to time entries off it.
                                  # exhaustion_score/explosion_score are WEIGHTED composites --
                                  # RSI is only one factor (0.20 weight in exhaustion_score,
                                  # zero weight in explosion_score at all) -- so a single
                                  # extreme RSI reading can get diluted by other factors and
                                  # never actually block anything. This is a hard, standalone
                                  # veto, independent of both composite scores: a fresh
                                  # EXPLOSIVE/LONG entry when swing OR day RSI is already at/
                                  # above this is chasing a move that's already about as
                                  # stretched as RSI can register, regardless of what else
                                  # looks bullish. MOMENTUM_CHASE_RSI_MIN below is the mirror
                                  # for EXHAUSTION/SHORT entries chasing an already-oversold dump.
MOMENTUM_CHASE_RSI_MIN = 10.0
MOMENTUM_MAX_RISK_PCT = 0.0225   # was 0.045 -- halved 2026-10-09 until clean data shows an edge
#
MOMENTUM_MIN_LEVERAGE = 2.0
MOMENTUM_MAX_LEVERAGE = 3.5
MOMENTUM_MAX_POSITION_PCT = 65.0   # was 70.0 -- 2026-10-01, real finding: this is the PER-
                                     # TICKER cap calc_position_size() enforces before a momentum
                                     # candidate ever reaches the allocator, but it was set WIDER
                                     # than HARD_MAX_SINGLE_POSITION_PCT (65.0, the portfolio-level
                                     # backstop, explicit user request -- see that constant's own
                                     # comment). Confirmed live (shadow_allocator_log.csv, 2026-09-30):
                                     # whenever every OTHER candidate gets filtered out that cycle
                                     # (conviction floor, already-positioned, cooldowns -- all
                                     # working as designed) and exactly one momentum candidate
                                     # reaches the allocator alone, its concave objective correctly
                                     # gives it scale=1.0 (nothing to diversify against with a
                                     # single candidate -- not a miscalibration). If that lone
                                     # candidate's own raw size already sat at the old 70% ceiling,
                                     # the result was exactly 70%, which then ALWAYS tripped the 65%
                                     # hard cap -- not rare "insurance against an optimizer failure"
                                     # the way that backstop is meant to be, but a routine, guaranteed
                                     # clamp every time this single-candidate shape occurred (HBAR
                                     # 18:44:07, ICP 16:01:07, both real cycles). Matching this cap to
                                     # the hard backstop exactly means the backstop goes back to being
                                     # what it was built to be: a rare safety net, not an expected
                                     # routine event.
MOMENTUM_SQUEEZE_SL_HOLD_BARS = 32   # ~8h at the day/15m timeframe cv is computed on --
                                   # 2026-07-30, real closed momentum trades this session
                                   # actually held 7.7-14.8h (31-59 bars), not one bar.
                                   # compute_squeeze_trade_levels() now scales cv (single-
                                   # BAR return std) up to a multi-bar magnitude via
                                   # sqrt(this) before applying MOMENTUM_SQUEEZE_SL_MULT --
                                   # ordinary multi-bar drift over an hours-long hold
                                   # otherwise blows through a stop sized for one bar's
                                   # typical range regardless of the multiplier on it.
MOMENTUM_SQUEEZE_SL_MULT = 1.75   # was 4.5 (flat, single-bar-cv-based) -- widened AND
                                   # re-based 2026-07-30 (real losses: 4 of 5 recent closed
                                   # momentum trades -- XMR/XRP/BNB/ETH -- stopped out at
                                   # 1.8%-2.4% ROE, noise-level for a position held hours,
                                   # not the single 15-min bar the old flat multiplier was
                                   # implicitly calibrated for). Was 3.0 -> 4.5 on
                                   # 2026-07-23 (see 48_momentum_executor.py's own
                                   # SQUEEZE_SL_MULT comment) -- that fix widened the
                                   # multiplier but never addressed the single-bar-vol
                                   # mismatch itself, which is what this change targets.
                                   # 1.75x is smaller than 4.5x on paper but multiplies a
                                   # sqrt(32)=5.66x-larger multi-bar cv, netting a WIDER
                                   # stop overall (confirmed on the 5 real trades above:
                                   # 1.8-2.4% ROE at the old stop -> 3.9-20% ROE at the new
                                   # one). Smaller position size follows automatically from
                                   # calc_position_size's existing stop_pct-vs-max_risk_pct
                                   # relationship -- wider stop, same $ risk per trade.
MOMENTUM_SQUEEZE_TP_MULT = 30.0   # unchanged -- already a wide backstop relative to either
                                   # SL formula (never the actual exit in practice; the
                                   # ratchet is), stays sized off raw single-bar cv on
                                   # purpose, see compute_squeeze_trade_levels()'s docstring.
MOMENTUM_MAX_STOP_PCT = 0.03   # 2026-09-30, real finding bucketing all 111 closed momentum
                                 # trades in live_orders_log.csv by their own stop distance:
                                 # 0-1.5% stop -> net +$33.81 (42 trades), 1.5-3% -> +$2.17
                                 # (7 trades), 3%+ -> net -$104.84 (68 trades) -- not a single
                                 # bad day, spans 10 of 15 trading days and barely moves even
                                 # excluding the 2026-09-24 concentration cluster fixed
                                 # separately (see MAX_SAME_DIRECTION_NEW_ENTRIES_PER_CYCLE).
                                 # structure_fade SHORT specifically: wide-stop trades went
                                 # 0-for-12 (100% loss rate, -$49.03); tight-stop went 17-for-19
                                 # (+$4.20). When cv is elevated enough to force a stop this
                                 # wide, the fade/momentum thesis itself is empirically LESS
                                 # reliable right then (a level breaks clean through in choppy
                                 # conditions far more often than it holds) -- not just "more
                                 # room to be wrong".
                                 #
                                 # This is a VETO (skip the trade via _apply_momentum_max_stop_
                                 # veto(), called on momentum_plans in run_once()), deliberately
                                 # NOT a resize of the stop itself -- does not conflict with
                                 # MOMENTUM_SQUEEZE_SL_MULT's own 2026-07-30 widening above
                                 # (that fix solved real trades getting noise-stopped at
                                 # 1.8-2.4% ROE by a stop sized too TIGHT for an hours-long
                                 # hold). Forcing today's wide-stop candidates down to a tighter
                                 # stop would just reintroduce that exact noise-stopout failure
                                 # mode on top of genuinely elevated volatility -- this instead
                                 # declines the trade outright, leaving every candidate that
                                 # DOES clear the cap with its stop completely untouched. Same
                                 # "decline the trade" philosophy as the spread-too-wide
                                 # (MAX_SPREAD_PCT) and chase-RSI vetoes already use.
STOP_CAP_FLOAT_TOLERANCE = 1e-9   # 2026-10-28: a stop built AT the cap (p*(1-0.05)) reads back as
                                   # 0.05000000000000004 > 0.05 for ~77% of prices, so the cap
                                   # vetoed exactly the trades its own formula is designed to emit
                                   # (INIT daily_breakout, "5.0% exceeds the 5.0% cap").
MOMENTUM_BREAKOUT_MAX_STOP_PCT = 0.05   # 2026-10-01, real finding: the flat 3% cap above was
                                 # miscalibrated for daily_breakout/majors_breakout
                                 # specifically. Those two signal_types' OWN stop formula
                                 # (majors_breakout._compute_daily_breakout()/_compute_breakout())
                                 # already caps itself between 1% and 5% by design -- a UNIFORM
                                 # 3% veto on top cuts off the upper half of a range that formula
                                 # was deliberately built to use. Checked against real data by
                                 # signal_type (not just aggregated across all of momentum, which
                                 # was dominated by daily_breakout's own volume -- 61% of all
                                 # historical momentum trades): daily_breakout's 0-3% bucket nets
                                 # +$30.81 (26 trades), its OWN 3-5% bucket (within its designed
                                 # range) is a near-breakeven +$0.87 (8 trades) -- not a loser at
                                 # all -- while the real damage sits ABOVE 5% (-$62.04, 39 trades),
                                 # a ceiling that signal's OWN entry formula should never even
                                 # produce (almost certainly the same tranche-2 averaging effect
                                 # MOMENTUM_MAX_STOP_PCT's own tranche-2 clamp already fixes,
                                 # just capped at the wrong ceiling for this signal specifically).
                                 # structure_fade, by contrast, is BAD even at 3-5% (-$24.88, 5
                                 # trades) -- confirms one flat cap can't serve both signal
                                 # shapes; structure_fade and plain momentum (no signal_type) stay
                                 # on MOMENTUM_MAX_STOP_PCT's tighter 3%, only daily_breakout/
                                 # major_breakout get this wider, formula-matched ceiling.
MOMENTUM_RATCHET_TRIGGER_PRICE_PCT = 0.008   # FIXED 2026-09-11 -- was ROE-based (0.12),
                                   # same leverage-scaling bug as RISK_PROFILES' own
                                   # profit_ratchet_trigger_roe -> _price_pct rename, see
                                   # module docstring. Re-derived from the momentum log's
                                   # own MFE data the same way (backtest: +$165.09 on the
                                   # 38 real momentum trades, from -$150.76 to +$14.33).
MOMENTUM_RATCHET_LOCK_FRACTION = 0.40
# 2026-11-21 momentum profit lock -- see manage_open_positions()'s momentum branch.
MOMENTUM_PROFIT_LOCK_ARM_R = 1.0      # arm once the peak favorable move >= 1x original risk
MOMENTUM_PROFIT_LOCK_FRACTION = 0.5   # then the stop keeps 50% of the peak move
MOMENTUM_RUNNER_KEEP = 0.5            # after TP1 fills, the runner's stop keeps 50% of the peak (was: breakeven)
MOMENTUM_RATCHET_MIN_STEP_PCT = 0.01
MOMENTUM_ENTRY_PRICE_TOLERANCE = 0.004
MOMENTUM_STALE_ENTRY_MINUTES = 45
STALE_ENTRY_OWN_ORDER_WINDOW_MS = 120_000   # stale-entry cancel: orders placed within 2 min of the row = this entry's own
MOMENTUM_DRAWDOWN_KILL_SWITCH_PCT = 0.35   # ON again 2026-11-09 (user: "add the kill switch");
                            # was OFF (1.0) 2026-10-30 at user request.
                            # was 0.20 -- raised 2026-07-22 after it
                            # engaged at a real 27.5% drawdown ($400.92 vs peak
                            # $552.68) and blocked new entries at exactly the point a
                            # fast/volatile strategy like this needs more room, not
                            # less, before the safety net kicks in. Relative
                            # peak-equity watermark, NOT this file's own absolute-
                            # dollar MIN_EQUITY_FLOOR -- gates ONLY momentum's own new
                            # entries, on top of (not instead of) the shared
                            # MIN_EQUITY_FLOOR/margin-utilization/
                            # OVERALL_DRAWDOWN_KILL_SWITCH_PCT gates both
                            # strategies share below. Still a real floor, just wider.
# MIN_TRADE_NOTIONAL_FLOOR/MIN_TRADE_MARGIN_FLOOR are numerically identical
# between the two strategies today -- momentum reuses this file's own constants
# of the same name, no MOMENTUM_ prefix needed for those two.

# News strategy (2026-09-14) -- whale-headline entries, merged in from the
# standalone news_entry_bot.py (own wallet, own process, own bucket-cap
# sizing) as a THIRD strategy sharing this file's own equity/margin pool,
# same "merge it in, don't keep it a separate silo" move already made for
# momentum (48_momentum_executor.py). Deliberately MORE conservative than
# momentum's own risk/leverage range -- momentum has real closed-trade
# history behind its tuning; this signal has NONE (see news_entry_bot.py's
# own "HONEST LIMITATION" -- no historical headline archive exists anywhere
# in this suite to backtest against, forward-tested only, by design).
NEWS_MAX_RISK_PCT = 0.015   # was 0.03 -- halved 2026-10-09
#
NEWS_MIN_LEVERAGE = 1.5
NEWS_MAX_LEVERAGE = 2.5
NEWS_MAX_POSITION_PCT = 50.0
# The deterministic scan (named whale actor + explicit buy/sell verb) is a
# binary qualify/reject bar, not a graded score -- news_entry_bot.py never
# had a conviction concept at all (flat $BET_SIZE_USD regardless). Picked
# a flat, moderate value once merged into a conviction-scaled sizing
# pipeline: matches AUTONOMOUS_MIN_CONFIDENCE's own floor below, so a
# deterministic hit and a bare-minimum-confidence AI-autonomous hit size
# the same, and a HIGH-confidence AI read can still size up from there.
NEWS_DETERMINISTIC_CONVICTION = 0.6
NEWS_VOL_WINDOW = 20                # trailing daily bars for the ATR-style vol estimate
NEWS_SL_ATR_MULT = 1.5              # same as news_entry_bot.py's own SL_ATR_MULT
NEWS_TP_ATR_MULT = 2.5              # same as news_entry_bot.py's own TP_ATR_MULT
NEWS_MAX_HOLD_HOURS = 48.0          # UNCONDITIONAL time-stop (closes even a winner) --
                                      # same as news_entry_bot.py's own MAX_HOLD_HOURS_DEFAULT,
                                      # same "the news-driven move either played out or it
                                      # didn't by now" reasoning; see manage_open_positions()'s
                                      # news max-hold block (mirrors the cascade-continuation
                                      # time-stop's own unconditional-close shape).
NEWS_STALE_ENTRY_MINUTES = 30       # cancel an unfilled bracket after this long -- same as
                                      # news_entry_bot.py's own STALE_ENTRY_MINUTES (tighter
                                      # than momentum's 45min: a headline-driven setup that
                                      # hasn't filled in 30min has likely already moved on).
NEWS_ENTRY_PRICE_TOLERANCE = 0.015  # wider than momentum's 0.4% -- news moves gap, matches
                                      # news_entry_bot.py's own ENTRY_PRICE_TOLERANCE.

# AI-autonomous trial mode (2026-09-13 in news_entry_bot.py originally, ported
# here unchanged) -- explicit, opt-in, BOUNDED window: also lets an LLM decide
# WHETHER/WHICH-DIRECTION on headlines the deterministic scan above would
# reject outright (see llm_advisor.get_llm_autonomous_headline_read()'s own
# docstring for the exact decision boundary). Auto-expires and must be
# re-armed explicitly -- never silently keeps extending itself. Uses ITS OWN
# state file, separate from news_entry_bot.py's own news_ai_autonomous_
# state.json, so an independently-run standalone news_entry_bot.py process
# (if you still run one) never shares -- or silently consumes -- the SAME
# 24h trial window as this merged-in copy. Path itself is set just below,
# once SUITE_DIR exists (needs os.path.join(SUITE_DIR, ...), same as every
# other *_STATE_PATH constant in this file).
NEWS_AI_AUTONOMOUS_MAX_HOURS = 24.0
NEWS_AUTONOMOUS_MIN_CONFIDENCE = 0.6

SUITE_DIR = os.path.dirname(os.path.abspath(__file__))
LOG_PATH = os.path.join(SUITE_DIR, "live_orders_log.csv")
SHADOW_ALLOCATOR_LOG_PATH = os.path.join(SUITE_DIR, "shadow_allocator_log.csv")   # remapped per-profile in main()
MOMENTUM_STATE_PATH = os.path.join(SUITE_DIR, "main_momentum_gate_state.json")   # remapped per-profile in main()
NEWS_AI_AUTONOMOUS_STATE_PATH = os.path.join(SUITE_DIR, "main_news_ai_autonomous_state.json")   # remapped per-profile in main()
SIGNAL_STREAK_STATE_PATH = os.path.join(SUITE_DIR, "main_momentum_signal_streak_state.json")   # remapped
                                                        # per-profile in main() -- see MOMENTUM_SIGNAL_PERSISTENCE_SCANS
STOP_COVERAGE_ALERT_STATE_PATH = os.path.join(SUITE_DIR, "main_stop_coverage_alert_state.json")   # remapped
                                                        # per-profile in main() -- see check_stop_coverage_gaps()
OVERALL_STATE_PATH = os.path.join(SUITE_DIR, "main_overall_gate_state.json")   # OVERALL_DRAWDOWN_KILL_SWITCH_PCT's
                                                                                # peak-equity watermark; separate file
                                                                                # from MOMENTUM_STATE_PATH so the two
                                                                                # kill switches don't stomp each
                                                                                # other's peak. Remapped per-profile
                                                                                # in main(), same as momentum's.
ADOPTION_CANDIDATE_STATE_PATH = os.path.join(SUITE_DIR, "main_adoption_candidates_state.json")
PENDING_NEWS_FLIP_STATE_PATH = os.path.join(SUITE_DIR, "main_pending_news_flips_state.json")   # remapped per-profile in main()
QUANTILE_TRANCHE_SHADOW_LOG_PATH = os.path.join(SUITE_DIR, "shadow_quantile_tranche_log.csv")   # remapped per-profile in main()
EFFICIENCY_RATIO_SHADOW_LOG_PATH = os.path.join(SUITE_DIR, "shadow_efficiency_ratio_log.csv")   # remapped per-profile in main()
# Shadow-only (2026-10-05) -- see _log_shadow_efficiency_ratio(). Labels only,
# no entry is ever blocked or resized off these yet.
ER_SHADOW_LOW = 0.2    # 1h/10-bar ER below this = "chop" (the would-block bucket)
ER_SHADOW_HIGH = 0.4   # above this = "trending"
TOKEN_UNLOCK_SHADOW_LOG_PATH = os.path.join(SUITE_DIR, "shadow_token_unlock_log.csv")   # remapped per-profile in main()
# Shadow-only (2026-10-22) -- see _log_shadow_token_unlock(). A LONG entered
# within this many days before a cliff unlock of at least this % of supply is
# flagged would_dampen (event study: -2.1% to -3.7% vs the coin's own drift in
# that week, token_unlocks.py's docstring). No entry is blocked or resized yet.
TOKEN_UNLOCK_SHADOW_DAYS = 7
BTC_VOL_SHADOW_LOG_PATH = os.path.join(SUITE_DIR, "shadow_btc_vol_log.csv")   # remapped per-profile in main()
# Shadow-only (2026-11-04) -- see _log_shadow_btc_vol(). Market-wide vol
# targeting: size x clip(1 / (BTC vol now / its 30d median), lo, hi). No
# entry is resized off this yet.
BTC_VOL_SHADOW_CAP = (0.5, 2.0)
_btc_vol_ratio_cache = {}
WEEKLY_RSI_SHADOW_LOG_PATH = os.path.join(SUITE_DIR, "shadow_weekly_rsi_log.csv")   # remapped per-profile in main()
# Shadow-only (2026-11-04) -- see _log_shadow_weekly_rsi(). Weekly RSI(14)
# below this = "weekly downtrend": a LONG would be blocked, a SHORT favored.
# No entry is blocked or resized off this yet.
WEEKLY_RSI_SHADOW_LEVEL = 50.0
_weekly_rsi_cache = {}
KEY_LEVELS_SHADOW_LOG_PATH = os.path.join(SUITE_DIR, "shadow_key_levels_log.csv")   # remapped per-profile in main()
TRADE_CONTEXT_SHADOW_LOG_PATH = os.path.join(SUITE_DIR, "shadow_trade_context_log.csv")   # remapped per-profile in main()
TOKEN_UNLOCK_SHADOW_MIN_PCT = 2.0

# --shadow (2026-11-21, user request: "this week I don't want to lose further
# money but I want the bot to collect data"). Every NEW entry (meanrevert,
# momentum, news, alt book, Scout, news flips) is suppressed at the moment it
# would be sent and logged with status SHADOW instead; meanrevert/momentum/news
# shadow entries are also followed to an exit by shadow_tracker.py. Everything
# else -- managing positions that are ALREADY open (stops, TPs, ratchet,
# invalidation closes, adoption) -- runs exactly as the flags say, so
# `--live --shadow` keeps protecting existing real positions while risking
# nothing new. Status filters on the order log are whitelists
# (PENDING/PLACED/SL_ONLY/TP_FAILED), so SHADOW rows are never reconciled as
# real trades.
SHADOW_ENTRY_DETAIL = "SHADOW mode (--shadow) -- order NOT sent; followed in shadow_trades_log.csv"


def _real_entries(args):
    """True only when a NEW entry may actually be sent to the exchange."""
    return bool(args.live) and not getattr(args, "shadow", False)


def _shadow_exit_rules(strategy, profile, signal_type=None):
    """The live exit constants shadow_tracker.simulate() mirrors -- passed at
    record time so a later constant change can't silently rewrite old trades.
    Time-based exits (2026-11-25, found when a shadow ETH cascade trade was
    held 1h10m to its safety-net TP): max_hold_hours = unconditional close
    (news 48h, cascade_continuation 1h); stale_hold_hours = close only while
    still losing (manage_open_positions()'s stale-thesis exit). Both are
    measured from the decision timestamp, as live does."""
    preset = RISK_PROFILES[profile]
    ratchet = {"ratchet_trigger": preset["profit_ratchet_trigger_price_pct"],
               "ratchet_lock": preset["profit_ratchet_lock_fraction"],
               "min_step": PROFIT_RATCHET_MIN_STEP_PCT}
    stale = {"stale_hold_hours": 24.0 * MAX_ADVERSE_HOLD_DAYS_BY_STRATEGY.get(strategy, MAX_ADVERSE_HOLD_DAYS)}
    if strategy == "momentum":
        rules = {"lock_arm_r": MOMENTUM_PROFIT_LOCK_ARM_R, "lock_fraction": MOMENTUM_PROFIT_LOCK_FRACTION,
                 "runner_keep": MOMENTUM_RUNNER_KEEP, "min_step": MOMENTUM_RATCHET_MIN_STEP_PCT, **stale}
        if signal_type == "cascade_continuation":
            rules["max_hold_hours"] = float(majors_breakout.CASCADE_HOLD_HOURS)
        return rules
    if strategy == "news":
        return {**ratchet, **stale, "max_hold_hours": NEWS_MAX_HOLD_HOURS}
    return {**ratchet, **stale}


def _shadow_record(row, args):
    if row.get("status") != "SHADOW":
        return
    try:
        shadow_tracker.record(row, _shadow_exit_rules(row.get("strategy") or "meanrevert", args.profile,
                                                      row.get("signal_type")))
    except Exception as e:
        print(f"  [shadow] record failed for {row.get('ticker')} (non-fatal): {e}")


def _shadow_busy_coins(args):
    """Coins with an unresolved shadow trade count as taken, the same way a
    resting real bracket does -- otherwise --shadow would 're-enter' the same
    coin every cycle and the log would be one trade repeated 100 times."""
    if not getattr(args, "shadow", False):
        return set()
    try:
        return shadow_tracker.open_coins()
    except Exception as e:
        print(f"  [shadow] open-coin read failed (non-fatal): {e}")
        return set()
ORDERBOOK_IMBALANCE_LOG_PATH = os.path.join(SUITE_DIR, "orderbook_imbalance_log.csv")   # remapped per-profile in main()
ORDERBOOK_IMBALANCE_WEIGHTED_LOG_PATH = os.path.join(SUITE_DIR, "orderbook_imbalance_weighted_log.csv")
                                  # remapped per-profile in main() -- a SEPARATE file from
                                  # ORDERBOOK_IMBALANCE_LOG_PATH just above, deliberately: that one has
                                  # real rows on disk since 2026-09-16 with a fixed 8-column schema;
                                  # appending extra (order-count-weighted) columns to an existing CSV
                                  # via mode="a" writes them positionally, past a header that was never
                                  # rewritten -- silently misaligned/malformed rows, not a clean schema
                                  # migration. A new file with its own header sidesteps that entirely.
OI_SNAPSHOT_LOG_PATH = os.path.join(SUITE_DIR, "oi_snapshot_log.csv")   # see _log_oi_snapshot();
OI_SNAPSHOT_INTERVAL_MINUTES = 15                                          # market-wide, not per-profile
BOOK_PRESSURE_LOG_PATH = os.path.join(SUITE_DIR, "book_pressure_log.csv")   # remapped per-profile in main()
                                  # -- see _log_book_pressure()'s own comment


def _utc_now_naive() -> datetime:
    """
    BUG FIX (2026-09-14, found live: a user report of positions opening
    and closing "immediately" led here -- every log row's own "timestamp"
    field was written via plain datetime.now(), i.e. naive LOCAL time  # naive-ok: docstring prose, not code
    (Pacific, UTC-7 on this machine), while "exit_time" (reconcile_live_
    orders()) and fetch_intraday()'s own OHLCV index are both naive-but-
    UTC (pd.Timestamp(exchange_ms, unit="ms") never localizes). Any code
    comparing "timestamp" against either of those was silently off by the
    local UTC offset -- exactly the SAME class of bug already fixed in
    risk_guards.py's cooldown/loss-streak as_of defaults and macro_events.
    get_event_risk's as_of default, just never applied here. Concretely
    confirmed on real closed trades: naively computing hold-time as
    exit_time-minus-timestamp put a hard ~419-minute FLOOR under every
    single trade (should range from ~0 minutes up) -- a dead giveaway of
    a fixed ~7h (420min) skew hiding real fast closes rather than the
    genuine minimum hold time.

    This is the single source of "now" for every entry-row timestamp this
    file writes from here on (see all "timestamp": _utc_now_naive()...
    call sites), matching macro_events.py's own established idiom exactly
    (datetime.now(timezone.utc).replace(tzinfo=None)) so every "now" this
    suite computes agrees. Every READ site that compares row["timestamp"]
    against a fresh "now" (reconcile_live_orders()'s entry_ts_ms/MFE-MAE
    window, _finalize_forced_close()'s entry_ts_ms, the momentum stale-
    entry-cancel age check, the cascade-continuation/stale-thesis time-
    stops) was updated in the SAME pass to match -- changing only the
    write side while leaving a read site assuming naive-local would have
    silently DOUBLED the bug instead of fixing it.

    MIGRATION NOTE, stated plainly: rows written BEFORE this fix have a
    genuinely naive-LOCAL "timestamp" -- reading them under the new
    naive-UTC assumption shifts their interpreted entry time by the local
    UTC offset (~7h on this machine). For an already-closed trade this
    only affects historical mfe_pct/mae_pct (a stats field, recomputed
    only once at close time, already logged for old rows -- not touched
    retroactively). For a trade still OPEN across this deploy, it shifts
    that position's computed days_held/hours_held by ~7h -- a small
    fraction of the multi-day MAX_ADVERSE_HOLD_DAYS/CASCADE_HOLD_HOURS
    thresholds these guards use, not zero-risk but a minor, one-time,
    self-correcting skew (every NEW row logged after this fix is exact).
    """
    return datetime.now(timezone.utc).replace(tzinfo=None)

# How long a pending news-flip suggestion stays valid for --confirm-news-flip
# before it's considered stale and ignored (2026-09-10) -- a whale-buy
# headline that's 18 hours old by the time a human gets around to
# confirming it isn't the same trade anymore.
PENDING_NEWS_FLIP_EXPIRY_HOURS = 6.0
                                                                                # adopt_unprotected_positions()'s
                                                                                # grace-period memory (2026-08-05) --
                                                                                # remapped per-profile in main(), same
                                                                                # pattern as the two above.
LOG_COLS = ["timestamp", "mode", "ticker", "coin", "direction", "leverage",
            "entry_price", "size", "sl1", "tp1", "tp2", "tp1_sz", "tp2_sz",
            "status", "detail",
            "closed", "exit_price", "realized_pnl", "exit_time",
            "regime", "conviction", "fc_source", "fc_total",
            "ml_signal", "ml_confidence", "bayes_signal", "bayes_confidence",
            "sl_oid", "tranche2_oid", "tranche2_trigger_px", "tranche2_status", "peak_price",
            "tp1_oid", "tp2_oid",
            # Momentum-merge columns (see MOMENTUM_ section below) -- appended, not
            # inserted, so existing positional assumptions elsewhere never shift.
            # "strategy" identifies which signal source opened/owns a row
            # ("meanrevert"/"momentum") -- manage_open_positions() uses it to check
            # each tracked position against ONLY its own strategy's fresh signal,
            # never the other one's (see that function's docstring for the 2026-07-20
            # ACE/FARTCOIN/ADA incidents this fixes). "swing_score"/"day_score" are
            # momentum-only diagnostics (Script 27's dual-timeframe scores), NaN for
            # meanrevert rows. Momentum's single TP leg reuses tp1/tp1_oid -- no new
            # TP column needed, tp2* just stays NaN for momentum rows.
            "strategy", "swing_score", "day_score",
            # "origin" distinguishes a position THIS BOT decided to open off its
            # own signal ("bot_entry") from one adopt_unprotected_positions()
            # found already open and protected ("adopted") -- manage_open_
            # positions() permanently excludes "adopted" rows from signal-
            # invalidation closing, not just for the adoption cycle. See its
            # docstring for the 2026-07-20 ACE and ETH incidents this fixes: a
            # manually-opened position was never opened BECAUSE of this bot's
            # signal, so that signal later disagreeing is not a real reason to
            # close it -- only its own SL/TP (and the profit ratchet) should.
            "origin",
            # "sl_orig" (2026-11-21): entry-time stop, kept because sl1 is overwritten
            # whenever the stop moves -- the momentum profit lock measures R from it.
            "sl_orig",
            # "fc_v2" (2026-11-26): 20_adaptive_forecast.adaptive_forecast_v2's 5d
            # forecast, logged next to fc_total (which still drives decisions).
            "fc_v2"]


def _load_log():
    if os.path.exists(LOG_PATH):
        log_df = pd.read_csv(LOG_PATH)
    else:
        log_df = pd.DataFrame(columns=LOG_COLS)
    # Backfill any column added to LOG_COLS after this CSV was first created --
    # centralized here (not scattered per-caller) so every read site gets it
    # consistently. Every row logged before the momentum merge is factually a
    # meanrevert trade (momentum's standalone runs always wrote to their own
    # differently-named CSVs, never LOG_PATH), so that's the correct default,
    # not just a placeholder.
    if "strategy" not in log_df.columns:
        log_df["strategy"] = "meanrevert"
    else:
        log_df["strategy"] = log_df["strategy"].fillna("meanrevert")
    # Every row logged before "origin" existed was a bot-decided entry (adoption
    # rows only started existing once adopt_unprotected_positions() itself
    # started tagging "adopted" -- see below), so that's the correct default.
    if "origin" not in log_df.columns:
        log_df["origin"] = "bot_entry"
    else:
        log_df["origin"] = log_df["origin"].fillna("bot_entry")
    for col in ("swing_score", "day_score", "peak_price", "tp1_oid", "tp2_oid"):
        if col not in log_df.columns:
            log_df[col] = np.nan
    if "closed" not in log_df.columns:
        log_df["closed"] = False
    # Text columns (2026-11-27): read_csv types a column that is empty in every
    # row as float64, and writing a string into it (exit_time, detail, ...) is a
    # FutureWarning in pandas 2.x that becomes a TypeError in pandas 3 -- i.e.
    # reconcile/force-close would start failing after a pandas upgrade.
    for col in ("status", "detail", "exit_time", "tranche2_status"):
        log_df[col] = log_df[col].astype(object) if col in log_df.columns else pd.Series(
            np.nan, index=log_df.index, dtype=object)
    return log_df


def _save_log(log_df):
    """Single write path for LOG_PATH (2026-07-22) -- every prior direct
    `log_df.to_csv(LOG_PATH, index=False)` call site now goes through here
    instead, so the manual-trades mirror below can never drift out of sync
    with the main log (one place to update, not five). Writes the full
    log as always, AND mirrors every row tagged origin=="adopted" (a
    position this bot found already open with no tracked row of its own --
    i.e. opened by you directly, not by the bot's own entry logic) into a
    SEPARATE file alongside it. Bot management (profit ratchet, signal
    invalidation, close reconciliation) is completely unaffected -- it
    still reads/writes the SAME main log for adopted positions same as
    bot_entry ones, so an adopted position keeps its SL/TP/ratchet
    protection exactly as before. The mirror is purely an additional,
    derived view for your own tracking, not a second source of truth.

    Origin `"adopted_sibling"` (2026-07-31) -- a position genuinely opened
    by a sibling profile sharing this account, not by you -- deliberately
    does NOT match this filter and never lands in the manual mirror.

    Locked-file retry + atomic replace (2026-10-30): 4 --loop cycles died on
    PermissionError here (OneDrive sync / the CSV open in Excel) -- before
    adoption/stop-coverage ran, and at the cycle's END it would drop the rows
    for orders just placed (their sl_oid/tranche2_oid), so the next cycle
    would treat the bot's own entries as manual. Temp file + os.replace also
    means a crash mid-write can't leave a truncated log."""
    _write_csv_with_retry(log_df, LOG_PATH)
    manual_path = LOG_PATH.replace(".csv", "_manual.csv")
    manual_df = log_df[log_df.get("origin", pd.Series(dtype=str)) == "adopted"] if "origin" in log_df.columns else log_df.iloc[0:0]
    try:
        _write_csv_with_retry(manual_df, manual_path, attempts=2)
    except OSError as e:
        print(f"  manual-trades mirror not written ({e}) -- derived view only, main log is saved.")


def _write_csv_with_retry(df, path, attempts=8, delay=2.0):
    tmp = f"{path}.tmp"
    df.to_csv(tmp, index=False)
    for attempt in range(1, attempts + 1):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if attempt == attempts:
                raise
            print(f"  {os.path.basename(path)} is locked (OneDrive/Excel?) -- retry {attempt}/{attempts - 1}...")
            time.sleep(delay)


_UNSAVED_LOG_ROWS = []   # rows whose save failed -- retried on the next _append_log()


def _append_log(rows):
    rows = _UNSAVED_LOG_ROWS + list(rows or [])
    if not rows:
        return
    log_df = pd.concat([_load_log(), pd.DataFrame(rows)], ignore_index=True)
    try:
        _save_log(log_df)
    except OSError as e:
        # Never drop rows for orders that were really placed -- keep them in
        # memory and write them with the next cycle's rows.
        _UNSAVED_LOG_ROWS[:] = rows
        _alert_and_print(f"{os.path.basename(LOG_PATH)} could not be saved ({e}); {len(rows)} row(s) "
                         f"held in memory and retried next cycle -- close the file if it's open.")
        return
    _UNSAVED_LOG_ROWS.clear()


def _load_momentum_state():
    """Momentum's peak-equity watermark for MOMENTUM_DRAWDOWN_KILL_SWITCH_PCT --
    ported unchanged from 48_momentum_executor.py's _load_state(). Separate
    from the shared log (this is one running number, not per-trade history)
    and per-profile (see main()'s remap of MOMENTUM_STATE_PATH), same as
    LOG_PATH is remapped per-profile."""
    if os.path.exists(MOMENTUM_STATE_PATH):
        try:
            import json
            with open(MOMENTUM_STATE_PATH) as f:
                return json.load(f)
        except Exception:
            pass
    return {"peak_equity": None}


def _save_momentum_state(state):
    import json
    with open(MOMENTUM_STATE_PATH, "w") as f:
        json.dump(state, f)


def _wallet_state_key(account_address):
    address = str(account_address or "").strip().lower()
    if not address:
        raise ValueError("broker account_address is required for wallet-scoped drawdown state")
    return hashlib.sha256(address.encode("utf-8")).hexdigest()


def _wallet_drawdown_state(state, wallet_key):
    """Return one wallet's drawdown state, migrating legacy profile-wide peaks."""
    if not isinstance(state, dict):
        raise ValueError("drawdown state must be a JSON object")
    wallets = state.get("wallets")
    if wallets is None:
        wallets = {}
    elif not isinstance(wallets, dict):
        raise ValueError("wallet-scoped drawdown state must contain a wallets object")

    legacy_peak = state.pop("peak_equity", None)
    legacy_check = state.pop("last_ledger_check_ms", None)
    legacy_wallet_key = state.pop("wallet_key", None)
    if legacy_peak is not None:
        legacy_state = {"peak_equity": legacy_peak}
        if legacy_check is not None:
            legacy_state["last_ledger_check_ms"] = legacy_check
        if legacy_wallet_key:
            wallets.setdefault(legacy_wallet_key, legacy_state)
        else:
            state.setdefault("legacy_unscoped", legacy_state)

    state["wallets"] = wallets
    return wallets.setdefault(wallet_key, {"peak_equity": None})


def _load_overall_state():
    """Account-wide peak-equity watermark for OVERALL_DRAWDOWN_KILL_SWITCH_PCT --
    same JSON-state pattern as _load_momentum_state() above, kept in a
    separate file (OVERALL_STATE_PATH) so this gate and momentum's own don't
    overwrite each other's peak. Per-profile (see main()'s remap)."""
    if os.path.exists(OVERALL_STATE_PATH):
        try:
            import json
            with open(OVERALL_STATE_PATH) as f:
                return json.load(f)
        except Exception:
            pass
    return {"peak_equity": None}


def _save_overall_state(state):
    import json
    with open(OVERALL_STATE_PATH, "w") as f:
        json.dump(state, f)


def _load_stop_coverage_alert_state():
    if os.path.exists(STOP_COVERAGE_ALERT_STATE_PATH):
        try:
            import json
            with open(STOP_COVERAGE_ALERT_STATE_PATH) as f:
                return json.load(f)
        except Exception:
            pass
    return {}


def _stop_coverage_patch_oids():
    """Oids of the auto-cover patch stops check_stop_coverage_gaps() placed --
    bot orders, for manual_trade_guard's "did the USER set this SL/TP" test."""
    return {int(o) for k, v in _load_stop_coverage_alert_state().items()
            if k.endswith(":autocover") for o in v}


def _manual_trade_hands_off(log_df, open_positions, frontend_orders, profile):
    """Coins of manual positions with a user-placed SL/TP (see manual_trade_guard)."""
    try:
        exclude = _load_scout_owned_coins(profile) | alt_executor.owned_coins(profile)
        return manual_trade_guard.hands_off_coins(log_df, open_positions, frontend_orders,
                                                  exclude, _stop_coverage_patch_oids())
    except Exception as e:
        print(f"  manual-trade hands-off check failed ({e}) -- normal management this cycle.")
        return set()


def _bot_positions_with_user_exits(log_df, open_positions, frontend_orders, profile):
    """{coin: user SL/TP orders} for bot-opened positions (see manual_trade_guard)."""
    try:
        exclude = _load_scout_owned_coins(profile) | alt_executor.owned_coins(profile)
        return manual_trade_guard.bot_positions_with_user_exits(
            log_df, open_positions, frontend_orders, exclude, _stop_coverage_patch_oids())
    except Exception as e:
        print(f"  user SL/TP check failed ({e}) -- normal management this cycle.")
        return {}


def defer_to_user_exits(broker, user_exits, open_positions, frontend_orders, live=True):
    """2026-11-06, user rule for manual adds on a bot position: "protect the
    manual adds, however use my TP and SL instead of the bot one."

    For each bot-opened position in `user_exits` ({coin: the user's own
    SL/TP orders}):
      - user stop: the full position is protected at the user's trigger (the
        most protective one if several). A top-up stop is placed there for any
        size the user's stop doesn't cover BEFORE the bot's own stops at other
        triggers are cancelled, so protection never dips. Top-ups are tracked
        as auto-cover patches (check_stop_coverage_gaps() retires them once the
        user's own stop covers everything).
      - user TP: the bot's own TPs on the coin are cancelled.
    The profit ratchet skips these coins (run_once passes them to
    manage_open_positions as hands-off). Returns True if any order changed."""
    if not user_exits:
        return False
    state = _load_stop_coverage_alert_state()
    changed_state = acted = False
    is_stop = lambda o: "Stop" in str(o.get("orderType", ""))
    for coin, user_orders in user_exits.items():
        pos = open_positions.get(coin)
        sz = abs(pos.get("szi", 0)) if pos else 0
        if sz <= 0:
            continue
        is_long = pos["szi"] > 0
        user_oids = {int(o["oid"]) for o in user_orders if o.get("oid") is not None}
        bot_orders = [o for o in frontend_orders if o.get("coin") == coin
                      and (o.get("reduceOnly") or o.get("isTrigger"))
                      and o.get("oid") is not None and int(o["oid"]) not in user_oids]
        user_stops = [o for o in user_orders if is_stop(o) and o.get("triggerPx")]
        cancel = []
        if user_stops:
            trig = (max if is_long else min)(float(o["triggerPx"]) for o in user_stops)
            at_trig = lambda o: math.isclose(float(o.get("triggerPx") or 0), trig, rel_tol=1e-6)
            user_sz = (sz if any(o.get("isPositionTpsl") for o in user_stops)
                       else sum(float(o.get("sz", 0) or 0) for o in user_stops))
            topped = sum(float(o.get("sz", 0) or 0) for o in bot_orders if is_stop(o) and at_trig(o))
            gap = sz - user_sz - topped
            need = broker.round_size(coin, gap) if gap > sz * STOP_COVERAGE_ALERT_TOLERANCE_PCT else 0
            covered = True
            if need > 0:
                if not live:
                    print(f"  [DRY RUN] {coin}: your stop covers {user_sz:g} of {sz:g} -- would add a "
                          f"{need:g} stop at your trigger ${trig:,.6g}.")
                else:
                    try:
                        resp = _retry(lambda: broker.stop_loss(coin, not is_long, need, trig))
                        errors = _order_errors(resp)
                        if errors:
                            raise RuntimeError("; ".join(errors))
                        key = f"{coin}:autocover"
                        state[key] = sorted({int(o) for o in state.get(key, [])}
                                            | {int(o) for o in _order_oids(resp)})
                        changed_state = acted = True
                        msg = (f"{coin}: your stop covers {user_sz:g} of {sz:g} -- added a {need:g} "
                               f"stop at YOUR trigger ${trig:,.6g} for the rest.")
                        print(f"  {msg}")
                        send_alert(msg)
                    except Exception as e:
                        covered = False
                        print(f"  !! {coin}: stop at your trigger ${trig:,.6g} FAILED ({e}) -- "
                              f"keeping the bot's own stop(s) this cycle.")
            if covered:
                cancel += [o for o in bot_orders if is_stop(o) and not at_trig(o)]
        if any(not is_stop(o) for o in user_orders):
            cancel += [o for o in bot_orders if not is_stop(o)]
        for o in cancel:
            kind = "stop" if is_stop(o) else "TP"
            px = o.get("triggerPx") or o.get("limitPx")
            if not live:
                print(f"  [DRY RUN] {coin}: your own {kind} is set -- would cancel the bot's {kind} "
                      f"{o['oid']} (trigger {px}).")
                continue
            try:
                broker.cancel_order(coin, int(o["oid"]))
                acted = True
                msg = f"{coin}: your own {kind} is set -- cancelled the bot's {kind} (trigger {px})."
                print(f"  {msg}")
                send_alert(msg)
            except Exception as e:
                print(f"  !! {coin}: cancel of the bot's {kind} {o['oid']} failed ({e}) -- retrying next cycle.")
    if changed_state:
        _save_stop_coverage_alert_state(state)
    return acted


def _save_stop_coverage_alert_state(state):
    import json
    with open(STOP_COVERAGE_ALERT_STATE_PATH, "w") as f:
        json.dump(state, f)


WITHDRAWAL_LEDGER_OVERLAP_MS = 6 * 3600 * 1000   # re-scan window behind the ledger bookmark


def _withdrawal_adjusted_peak(broker, state):
    """Shifts a stored peak-equity watermark (momentum's or the overall
    account's) down by any WITHDRAWAL since this state was last checked,
    BEFORE the caller compares current equity to it -- otherwise a
    withdrawal reads identically to a real trading drawdown and can trip a
    kill switch off a cash-out instead of a losing streak. Confirmed live
    2026-08-06: the momentum kill switch fired at a reported 47.5% drawdown
    right after money was withdrawn; real trading drawdown was ~6%. Ported
    unchanged from 48_momentum_executor.py's own copy -- same
    duplicate-and-keep-in-sync pattern as its peak-equity gate itself.

    Deposits are deliberately NOT netted in here -- see hyperliquid_
    broker.py's get_total_withdrawals() docstring; a deposit already flows
    into the peak through this function's own caller (`if equity >
    peak_equity: peak_equity = equity`), so adjusting for it here too
    double-counts it (confirmed live: this exact bug briefly inflated the
    overall-account peak from ~$374 to ~$1020 off one funding deposit and
    halted ALL new entries, both strategies). First run after this shipped
    (no last_ledger_check_ms yet) looks back 30 days so an existing stale
    peak self-heals from real ledger history instead of needing a manual
    state-file reset.

    FIXED 2026-11-13: a $324.74 withdrawal landed during a network outage
    (Wi-Fi captive portal). The ledger fetch failed, the old code read that
    as "$0 withdrawn" and still moved last_ledger_check_ms to now, so that
    window was never read again. The peak stayed $600.78 against $273 equity
    and the 30% kill switch halted all entries with no trading loss. Now:
      * a failed fetch leaves the peak AND the bookmark untouched, so the
        next cycle re-reads the same window;
      * every scan re-reads WITHDRAWAL_LEDGER_OVERLAP_MS before the bookmark
        (a ledger entry that shows up late is still caught) and remembers
        each withdrawal's ledger hash in state["counted_withdrawals"], so
        the overlap never subtracts the same withdrawal twice."""
    peak_equity = state.get("peak_equity")
    if peak_equity is None:
        return peak_equity
    now_ms = int(time.time() * 1000)
    last_check_ms = state.get("last_ledger_check_ms")
    if last_check_ms is None:
        lookback_ms = now_ms - 30 * 24 * 3600 * 1000
    else:
        lookback_ms = max(0, last_check_ms - WITHDRAWAL_LEDGER_OVERLAP_MS)
    try:
        withdrawals = broker.get_withdrawals(lookback_ms)
    except Exception as e:
        print(f"  [drawdown] withdrawal ledger unreadable ({e}) -- peak left as is, "
              f"same window re-checked next cycle")
        return peak_equity
    counted = state.get("counted_withdrawals")
    if counted is None:
        # First run on this state: withdrawals at or before the old bookmark
        # were already subtracted by the previous logic -- record, don't re-count.
        counted = {w["id"]: w["time"] for w in withdrawals
                   if last_check_ms is not None and w["time"] is not None and w["time"] <= last_check_ms}
    for w in withdrawals:
        if w["id"] in counted:
            continue
        peak_equity -= w["amount"]
        counted[w["id"]] = w["time"] if w["time"] is not None else now_ms
        print(f"  [drawdown] withdrawal ${w['amount']:,.2f} taken off the peak "
              f"(a cash-out is not a trading loss)")
    keep_after = now_ms - 30 * 24 * 3600 * 1000
    state["counted_withdrawals"] = {k: v for k, v in counted.items() if v >= keep_after}
    state["last_ledger_check_ms"] = now_ms
    return peak_equity


def _load_adoption_candidates_state():
    """{coin: first_seen_iso_timestamp} for adopt_unprotected_positions()'s
    grace period -- same JSON-state pattern as the two above, per-profile
    (see main()'s remap)."""
    if os.path.exists(ADOPTION_CANDIDATE_STATE_PATH):
        try:
            import json
            with open(ADOPTION_CANDIDATE_STATE_PATH) as f:
                return json.load(f)
        except Exception:
            pass
    return {}


def _save_adoption_candidates_state(state):
    import json
    with open(ADOPTION_CANDIDATE_STATE_PATH, "w") as f:
        json.dump(state, f)


def _load_pending_news_flips_state():
    """{coin: {ticker, from_side, to_direction, margin_used, leverage,
    strategy, reason, created_iso}} -- news-driven flip suggestions
    awaiting a human --confirm-news-flip (2026-09-10, see manage_open_
    positions()'s news-defense block and _execute_confirmed_news_flips()).
    Same per-profile JSON-state pattern as this file's other state
    loaders."""
    if os.path.exists(PENDING_NEWS_FLIP_STATE_PATH):
        try:
            import json
            with open(PENDING_NEWS_FLIP_STATE_PATH) as f:
                return json.load(f)
        except Exception:
            pass
    return {}


def _save_pending_news_flips_state(state):
    import json
    with open(PENDING_NEWS_FLIP_STATE_PATH, "w") as f:
        json.dump(state, f)


def compute_squeeze_trade_levels(price, cv, direction):
    """
    Was ported unchanged from 48_momentum_executor.py; SL formula re-based
    2026-07-30 (see MOMENTUM_SQUEEZE_SL_MULT/_HOLD_BARS comments -- real
    losses traced to sizing an hours-long hold's stop off a single 15-min
    bar's volatility). TP still deliberately NOT Script 27's own
    compute_trade_levels() -- TP is a wide backstop, not the intended exit
    (manage_open_positions()'s per-strategy ratchet, using MOMENTUM_RATCHET_*
    params, is what's meant to actually capture a staged move), so it stays
    on raw single-bar cv on purpose -- only the SL needed the multi-bar fix.
    """
    cv = max(cv, 1e-4)
    multi_bar_cv = cv * np.sqrt(MOMENTUM_SQUEEZE_SL_HOLD_BARS)
    if direction == "LONG":
        sl = price * (1 - MOMENTUM_SQUEEZE_SL_MULT * multi_bar_cv)
        tp = price * (1 + MOMENTUM_SQUEEZE_TP_MULT * cv)
    else:
        sl = price * (1 + MOMENTUM_SQUEEZE_SL_MULT * multi_bar_cv)
        tp = price * (1 - MOMENTUM_SQUEEZE_TP_MULT * cv)
    return sl, tp


MOMENTUM_TP_QUANTILES = (0.60, 0.85)   # 2026-10-06: momentum exits in two halves at these
                            # quantiles of the coin's OWN 8h max-favorable-move distribution
                            # (last 30 days of 15m bars). Replay of 111 real momentum signals
                            # (44 taken + 67 veto-blocked): this ladder -0.083R/trade, stable
                            # across halves (-0.083/-0.083), best on bot-taken trades (-0.112R);
                            # vs what was live right after the trailing stop was disabled
                            # (30xcv backstop only, the ONLY exit) -0.237R; single TP @1.7R
                            # -0.074R (+0.033/-0.180, less stable); Ichimoku 4h levels -0.169R;
                            # 1R/2R/3R & runners -0.13..-0.19R. Exits cut the loss but momentum
                            # entries are still net negative -- this is not an edge by itself.
MOMENTUM_TP_HOLD_BARS = 32         # 8h of 15m bars -- same horizon as MOMENTUM_SQUEEZE_SL_HOLD_BARS
MOMENTUM_TP_MIN_R = 0.5            # a quantile target closer than this many R is ignored
MOMENTUM_TP_SIGNAL_TYPES_EXCLUDED = {"cascade_continuation"}   # own 1h time-stop design


def _momentum_quantile_tp_ladder(coin, direction, entry, sl):
    """(tp1, tp2) for a momentum entry -- see MOMENTUM_TP_QUANTILES. Mirrors
    the replay exactly: quantile targets nearer than MOMENTUM_TP_MIN_R are
    dropped and the ladder falls back to 1R / 2R. Never raises."""
    sign = 1 if direction == "LONG" else -1
    risk = abs(entry - sl)
    fallback = [entry + sign * 1.0 * risk, entry + sign * 2.0 * risk]
    levels = []
    try:
        df = fetch_intraday(f"{coin}/USDC:USDC", interval="15m", limit=3000)
        if df is not None and len(df) >= 500 and risk > 0:
            c, h, l = df["close"].values, df["high"].values, df["low"].values
            H = MOMENTUM_TP_HOLD_BARS
            fav = [(h[i + 1:i + 1 + H].max() / c[i] - 1) if sign > 0 else (1 - l[i + 1:i + 1 + H].min() / c[i])
                   for i in range(0, len(c) - H, 4)]
            qs = np.quantile(fav, MOMENTUM_TP_QUANTILES)
            levels = [entry * (1 + sign * q) for q in qs if q * entry >= MOMENTUM_TP_MIN_R * risk]
    except Exception:
        levels = []
    ladder = sorted((levels + fallback)[:2], key=lambda px: sign * (px - entry))
    return ladder[0], ladder[1]


def _load_signal_streak_state():
    """{"COIN_DIRECTION": {"count": int, "last_seen": iso_ts}} for
    MOMENTUM_SIGNAL_PERSISTENCE_SCANS -- ported from 48_momentum_executor.py
    2026-08-21 (see that constant's comment for why this file needed its
    own copy). Same small-JSON pattern as this file's other state loaders,
    kept in its own file so a corrupt/missing streak file never risks
    anything else (peak-equity watermark, adoption candidates, ...)."""
    if os.path.exists(SIGNAL_STREAK_STATE_PATH):
        try:
            import json
            with open(SIGNAL_STREAK_STATE_PATH) as f:
                return json.load(f)
        except Exception:
            pass
    return {}


def _save_signal_streak_state(state):
    import json
    with open(SIGNAL_STREAK_STATE_PATH, "w") as f:
        json.dump(state, f)


def _filter_by_signal_persistence(plans, open_positions):
    """Only gates NEW entries (a coin not already in open_positions) --
    existing positions keep getting managed/protected every cycle
    regardless, this never touches that. For everything else, a plan's
    (ticker, direction) has to show up on MOMENTUM_SIGNAL_PERSISTENCE_SCANS
    CONSECUTIVE calls to this function before it's allowed through; a miss
    (direction flips, or the coin drops off the actionable list entirely)
    resets that coin's streak to zero. Identical logic to
    48_momentum_executor.py's function of the same name -- ported 2026-08-21
    (see MOMENTUM_SIGNAL_PERSISTENCE_SCANS' comment for why THIS copy never
    had it before now, despite being the one actually placing real trades)."""
    streaks = _load_signal_streak_state()
    # 2026-09-16: was datetime.now() -- naive LOCAL time; this file already has
    # _utc_now_naive() (below) established for exactly this reason -- use it.
    now_iso = _utc_now_naive().isoformat()
    seen_keys = set()
    passed = []

    for plan in plans:
        coin = plan["ticker"]
        if coin in open_positions:
            passed.append(plan)   # existing position -- persistence doesn't apply
            continue
        key = f"{coin}_{plan['direction']}"
        seen_keys.add(key)
        prior = streaks.get(key, {"count": 0})
        count = int(prior.get("count", 0)) + 1
        streaks[key] = {"count": count, "last_seen": now_iso}
        needed = (MAJORS_BREAKOUT_PERSISTENCE_SCANS if plan.get("signal_type") == "major_breakout"
                  else MOMENTUM_SIGNAL_PERSISTENCE_SCANS)
        if count >= needed:
            passed.append(plan)
        else:
            print(f"  {coin} {plan['direction']}: signal seen {count}/"
                  f"{needed} consecutive scans -- "
                  f"waiting for persistence before entering.")

    # Any (coin, direction) tracked from a prior cycle but NOT re-seen this
    # cycle had its streak broken -- drop it so a later reappearance starts
    # counting from zero again, not resuming a stale streak.
    streaks = {k: v for k, v in streaks.items() if k in seen_keys}
    _save_signal_streak_state(streaks)
    return passed


MOMENTUM_STOP_CAP_BY_SIGNAL_TYPE = {"daily_breakout": MOMENTUM_BREAKOUT_MAX_STOP_PCT,
                                    "major_breakout": MOMENTUM_BREAKOUT_MAX_STOP_PCT,
                                    # 2026-10-28: ma_cross's own stop formula is clip(1.5*vol,
                                    # 1%, 5%) -- under the generic 3% cap every alt with >2%
                                    # daily vol was vetoed (798 of 1,145 signals in one log,
                                    # CRV included). Formula-matched cap, same as the two above.
                                    "ma_cross": MOMENTUM_BREAKOUT_MAX_STOP_PCT}
                                    # see MOMENTUM_BREAKOUT_MAX_STOP_PCT's own comment for why
                                    # these two signal_types use a wider, formula-matched cap
                                    # instead of the generic MOMENTUM_MAX_STOP_PCT every other
                                    # momentum signal_type (structure_fade, plain momentum,
                                    # ma_cross) still uses by default.


def _apply_momentum_max_stop_veto(plans, max_stop_pct=MOMENTUM_MAX_STOP_PCT):
    """Drops any momentum candidate whose SL implies a stop distance wider
    than its signal_type's own cap -- MOMENTUM_STOP_CAP_BY_SIGNAL_TYPE for
    daily_breakout/major_breakout, max_stop_pct (MOMENTUM_MAX_STOP_PCT by
    default) for everything else. See those constants' own comments for
    the real findings this backstops. cascade_continuation bypasses every
    other momentum veto too (chasing an extreme move IS its entire
    backtested premise -- see majors_breakout.scan_eth_cascade_
    continuation()'s own comment -- and there's no live cascade_
    continuation trade data to justify restricting it the same way).

    Returns a NEW list (never mutates `plans`), same convention as
    _exclude_already_positioned_from_allocator() -- called directly on
    momentum_plans in run_once(), right after the signal-persistence
    filter and before sizing, so a vetoed candidate never reaches
    coin resolution, tranche logic, or the allocator at all."""
    kept = []
    for pl in plans:
        sig_type = pl.get("signal_type")
        if sig_type == "cascade_continuation":
            kept.append(pl)
            continue
        entry, sl1 = pl.get("entry"), pl.get("sl1")
        if not entry or sl1 is None:
            kept.append(pl)   # fail-open -- never block a candidate on malformed/missing data
            continue
        cap = MOMENTUM_STOP_CAP_BY_SIGNAL_TYPE.get(sig_type, max_stop_pct)
        stop_pct = abs(entry - sl1) / entry
        if stop_pct > cap + STOP_CAP_FLOAT_TOLERANCE:
            print(f"  {pl['ticker']}: {sig_type or 'momentum'} {pl.get('direction')} vetoed -- implied stop "
                  f"{stop_pct:.1%} exceeds the {cap:.1%} cap (wide-stop momentum trades "
                  f"are this bot's single biggest loss driver so far -- see MOMENTUM_MAX_STOP_PCT).")
            continue
        kept.append(pl)
    return kept


WEEKLY_FADE_CONFIRM_QUANTILE = 0.75   # symmetric -- the LOW side check uses
                                        # round(1.0 - this, 2) = 0.25


def _weekly_fade_confirmed(ticker: str, side: str) -> bool:
    """Confirms a daily-timeframe fade setup against the WEEKLY return
    distribution before it's allowed to fire (2026-09-14, explicit user
    critique: a daily-only "extreme" has no idea whether it's actually
    fighting a much bigger weekly/monthly move -- "shouldn't it look at
    weekly or monthly... otherwise we are always entering at median...
    just mean reversion... going back after a spike"). Scoped to the
    structure-fade entries specifically -- same precedent as the
    compression veto (see that variable's own comment) -- NOT wired into
    17_trade_planner.py's generate_plan() itself, which is shared by
    backtesting/validation scripts (16_backtesting.py, 29_live_accuracy_
    check.py, run.py) that this shouldn't risk touching; meanrevert's own
    quantile-extreme branch is a separate, deliberately deferred follow-up.

    BUG FIXED 2026-09-14 (found writing this function's own tests, before
    it ever reached a live decision): the first version converted the
    weekly quantile into a PRICE level via quantile_levels(returns, price,
    ...) and compared `price` against that -- but quantile_levels() builds
    that level by multiplying `price` (the value BEING checked) by
    exp(quantile_return), so "price >= level" collapses to "0 >= that
    quantile's own return sign," independent of where price actually
    stands historically. This is the EXACT anchor trap
    quantile_extreme_signal()'s own docstring already documents and fixed
    on 2026-07-27 for the daily case (built by multiplying TODAY's own
    price by a return quantile, then compared against today's own price
    -- "mathematically guaranteed... structurally almost unsatisfiable").
    Fixed by reusing quantile_extreme_signal() directly instead of
    re-deriving the same comparison in price-space: it already does the
    correct return-vs-return-quantile comparison, just needs weekly
    returns instead of daily ones.

    `side`: "high" confirms the most recent WEEK's own move was ITSELF an
    extreme UP move (quantile_extreme_signal reads "SHORT" on weekly
    returns -- its own convention: last return above the high quantile
    threshold) -- required before fading/shorting a daily "top". "low"
    mirrors it -- confirms an extreme DOWN week (reads "LONG") -- required
    before fading/longing a daily "bottom". HARD GATE (explicit user
    choice over a conviction-only dampener): a daily extreme the weekly
    view doesn't confirm is a skip, not just a smaller size -- an
    ADDITIONAL requirement layered onto an already-passing daily setup
    (RSI + proximity to a daily level already both cleared before this is
    even checked), not a replacement for any of that.

    Fails OPEN (returns True, doesn't block) on any data problem --
    insufficient weekly history, fetch failure, missing symbol mapping --
    same fail-open contract as every other check in this file. A missing
    weekly confirmation must never itself become the reason a real setup
    is skipped."""
    try:
        import data_loader as dl   # local import, see _process_ticker's own comment
        symbol = dl.SYMBOLS.get(ticker) or dl.COMMON_SYMBOLS.get(ticker)
        if not symbol:
            return True
        df = dl.drop_forming_bar(dl.fetch_ohlcv(symbol, period_days=400))
        if df is None or len(df) < 60:
            return True
        # BUG FIXED 2026-11-27: resample("W") made the "most recent week" the
        # in-progress CALENDAR week incl. today's forming bar -- 1-2 days old on
        # a Monday/Tuesday (rarely extreme -> this hard gate vetoed), ~7 on a
        # Sunday, so the same setup passed or failed by weekday. Weeks are now
        # non-overlapping 7-closed-day blocks ending at the last CLOSED day (the
        # day the daily signal itself judges), so the latest week is always a
        # full one.
        weekly_close = df["close"].iloc[::-1].iloc[::7].iloc[::-1]
        weekly_returns = np.log(weekly_close).diff().dropna()
        if len(weekly_returns) < 20:
            return True
        signal = _r17.quantile_extreme_signal(weekly_returns, lookback=min(52, len(weekly_returns)),
                                              extreme_pct=WEEKLY_FADE_CONFIRM_QUANTILE)
        wanted = "SHORT" if side == "high" else "LONG"
        return bool(signal["direction"] == wanted)
    except Exception:
        return True


def generate_momentum_signals():
    """
    Ported unchanged from 48_momentum_executor.py. Runs both of Script 27's
    profiles fresh and returns actionable LONG (EXPLOSIVE) / SHORT
    (EXHAUSTION) plans for every coin clearing the score floor on BOTH
    timeframes at once. Entry/SL/TP use the DAY (15m) timeframe's price and
    volatility. Returns (plans, squeeze_pctile_by_ticker):
      - plans: a LIST of dicts (not a coin-keyed dict like meanrevert's
        plan_by_coin) -- callers build their own coin-keyed views.
      - squeeze_pctile_by_ticker: {ticker: funding_fuel_pctile} for EVERY
        coin scanned this cycle (not just actionable ones) -- 2026-09-11,
        added so manage_open_positions() can check an EXISTING open SHORT
        for rising squeeze risk using this SAME real, already-computed
        cross-sectional percentile, instead of only ever gating NEW
        entries against it (see crowded_short's comment below for the
        entry-side veto this mirrors, and manage_open_positions()'s
        squeeze_pctile_by_coin param for the real incident this closes:
        the crowded-short veto protected new entries but nothing was
        watching an ALREADY-OPEN short for the same funding regime
        turning against it after entry).
    """
    swing = _r27.scan_once("swing", plot=False)
    day = _r27.scan_once("day", plot=False)
    if swing is None or day is None:
        return [], {}

    common = swing.index.intersection(day.index)
    plans = []
    squeeze_pctile_by_ticker = {}
    global _last_momentum_strength_by_ticker
    _last_momentum_strength_by_ticker = {}
    macro_reason_groups = {}   # see the deferred, grouped print after this loop
    for name in common:
        sw, dy = swing.loc[name], day.loc[name]
        price, cv = float(dy["price"]), float(dy["cv"])
        squeeze_pctile_by_ticker[name] = float(dy.get("funding_fuel_pctile", 0.0))
        # Every scanned coin's scores, for meanrevert's counter-breakout veto.
        _last_momentum_strength_by_ticker[name] = {
            "sw_explosion": float(sw.get("explosion_score", np.nan)),
            "dy_explosion": float(dy.get("explosion_score", np.nan)),
            "sw_exhaustion": float(sw.get("exhaustion_score", np.nan)),
            "dy_exhaustion": float(dy.get("exhaustion_score", np.nan)),
            "dy_vol_z": float(dy.get("vol_z", np.nan)),
        }

        # Trend veto (2026-07-28, widened to multi-timeframe 2026-08-06):
        # don't chase an EXPLOSIVE breakout LONG against a bearish trend, and
        # don't short an EXHAUSTION "top" while trend is still bullish --
        # same incident class, same fix pattern 17_trade_planner.py's
        # quantile branch already got on 2026-07-24 (see that fix's own
        # comment).
        #
        # Corrected 2026-07-29 (an earlier version of this comment overclaimed
        # its own scope): rigorously reconstructed day_trend at the EXACT
        # entry bar for all four incident tickers. Only KAITO was genuinely
        # BULLISH (+0.80% 3h lookback) -- this veto DOES block that one,
        # confirmed. LIT (-0.95%) and AAVE (-0.92%) actually read BEARISH at
        # entry -- this veto would NOT have blocked either of them (BEARISH
        # passes the SHORT check); their losses came from a different cause
        # (a false top inside a choppy range, price reverting against the
        # short within an hour -- a signal-quality/timing problem, not a
        # trend-conflict one). BNB was borderline (+0.47%, just under the
        # 0.5% BULLISH threshold). Don't cite "would have blocked every one
        # of them" as settled fact -- it wasn't, for 3 of the 4.
        #
        # Widened 2026-08-06 (separate, later LIT incident, explicit user
        # diagnosis): originally checked DAY's trend only. LIT got shorted
        # repeatedly over ~18h while DAY (15m, noisy) kept reading NEUTRAL on
        # each pullback, even though SWING (4h, far less noisy) was already
        # confirming BULLISH underneath the whole time. DAY alone doesn't
        # catch "one timeframe already disagrees" until DAY itself flips.
        # Now requires BOTH timeframes to not contradict the trade.
        day_trend = dy.get("trend", "NEUTRAL")
        swing_trend = sw.get("trend", "NEUTRAL")
        trend_bearish = "BEARISH" in (day_trend, swing_trend)
        trend_bullish = "BULLISH" in (day_trend, swing_trend)

        already_exhausted = float(dy.get("exhaustion_score", 0.0)) >= MOMENTUM_MAX_EXHAUSTION_FOR_LONG_ENTRY

        # Macro-event dampener (2026-08-19, see macro_events.py) -- FOMC +
        # known crypto-policy dates. Applies to BOTH directions (event risk
        # is elevated-volatility-either-way, not a directional bet) -- see
        # that module's docstring for the 2026-08-19 White House summit
        # incident this is a direct response to (real losses held short
        # through a publicly-telegraphed catalyst).
        event = macro_events.get_event_risk(name)   # UTC handled internally now, see that function's own comment
        if event["active"]:
            # DEFERRED, GROUPED print (2026-09-30, real log-noise gap found
            # live: a single active macro event printed its full reason --
            # 3-4 headlines, repeated in full -- once per SCANNED ticker,
            # 60+ near-identical lines for a ~60-name universe, real
            # signal lines drowned out in the wall of text). Grouped by
            # the reason text with the ticker name stripped out (below),
            # so tickers that share the EXACT same calendar+headline set
            # (the common case) collapse into one line, while a ticker
            # with genuinely EXTRA news of its own (confirmed live: ZEC's
            # own "Bitget hackers move $4 million into Zcash's private
            # pool" headline, on top of the shared calendar/UK/SEC/AI
            # items every other ticker also had) still gets its own,
            # distinct line -- no information lost, just deduplicated.
            # 2026-10-01, real bug found live: the ticker's own name is
            # embedded in this reason string TWICE -- once in the outer
            # "macro-event caution (TICKER): " wrapper (stripped above),
            # and AGAIN inside the live-news component itself
            # (news_feed.get_live_event_risk()'s own f"live news
            # ({ticker}): ..."). A single .replace(..., 1) only stripped
            # the first, so reason_key still differed per ticker any time
            # live news was active (confirmed: the common case tonight --
            # hours of continuous "SEC custody rules"/"CLARITY Act"
            # headlines) -- every ticker landed in its own, size-1 group,
            # silently reverting this to the exact one-line-per-ticker
            # noise it was built to collapse. Strip EVERY occurrence, not
            # just the first, so two tickers sharing the identical
            # calendar+headline set (the common case) still collapse into
            # one line regardless of whether a live-news component is
            # present -- a ticker with genuinely extra news of its own
            # (e.g. ZEC's own headline on top of the shared set) still
            # keeps a distinct reason_key, since ITS OWN extra text still
            # differs after stripping.
            reason_key = event["reason"].replace(f"({name}): ", "")
            macro_reason_groups.setdefault(reason_key, []).append(name)
        momentum_explosion_min_eff = MOMENTUM_EXPLOSION_SCORE_MIN + event["score_bump"]
        momentum_exhaustion_min_eff = MOMENTUM_EXHAUSTION_SCORE_MIN + event["score_bump"]
        event_conviction_mult = event["conviction_mult"]

        # Squeeze-crowding veto (2026-08-19) -- don't ADD a fresh position
        # into a funding regime that's already in the most-crowded tail of
        # today's universe on the side that would get squeezed. See
        # 27_momentum_screener.py's funding_fuel_pctile/crowded_long_pctile
        # comments for why this reads the raw percentile rather than the
        # blended score (which only ever used this to REWARD the opposite
        # side riding the squeeze, never to veto walking into one).
        crowded_short = float(dy.get("funding_fuel_pctile", 0.0)) >= _r27.SQUEEZE_CROWDING_VETO_PCTILE
        crowded_long_funding = float(dy.get("crowded_long_pctile", 0.0)) >= _r27.SQUEEZE_CROWDING_VETO_PCTILE

        # Daily structure veto (2026-08-19, see daily_structure.py) -- 4h/
        # 15m bars have no concept of the actual daily chart. A LONG within
        # MOMENTUM_DAILY_LEVEL_PROXIMITY_PCT of an uncleared daily
        # resistance shelf, or a SHORT within it of an unbroken daily
        # support shelf, is entering right where the crowd's stops/squeeze
        # fuel sits -- fetch_ohlcv is 12h-cached so this is cheap after the
        # first call per ticker each half-day.
        struct = daily_structure.get_daily_structure(name, price=price)
        near_resistance = (struct["resistance_dist_pct"] is not None
                            and struct["resistance_dist_pct"] <= MOMENTUM_DAILY_LEVEL_PROXIMITY_PCT)

        # Compression + live macro event veto (2026-09-14, explicit user
        # request: "we will be using these so Aug 18 doesn't happen again" --
        # see daily_structure.py's own "Density-distribution compression
        # zones" section for the full incident). VALIDATED the same day
        # across 24 assets x 5 historical dates before this was wired in:
        # compression ALONE showed ~zero correlation with the size of the
        # next move (r=0.02 across 120 observations) -- NOT a standalone
        # signal, deliberately not used as one here. The one date it
        # clearly worked (2026-08-19, XRP +54.1% in 3 days off a single
        # compressed reading) was a real, already-calendared macro event
        # (macro_events.py's own White House-summit/CLARITY-Act entry) --
        # so this only ever fires on BOTH conditions at once: an active
        # calendar event (`event`, already computed above) AND price
        # currently sitting in its own densest recent zone. Scoped to the
        # structure-fade entries specifically (below) -- the literal
        # "open shorts and longs at support/resistance" feature, and the
        # one still explicitly marked UNVALIDATED -- not the EXHAUSTION/
        # EXPLOSIVE near_resistance/near_support branches above, which
        # already have their own separate stop-tightening logic and
        # history; revisit those separately if this proves out.
        compressed_during_event = False
        if event["active"]:
            density = daily_structure.get_density_zones(name, price=price, timeframe="daily")
            compressed_during_event = bool(density.get("compressed"))
            if compressed_during_event:
                print(f"  {name}: price is in a compressed zone ({density['price_zone_fraction_of_max']:.0%} "
                      f"of peak density) during an active macro event ({event['reason']}) -- fading "
                      f"support/resistance here is disabled this cycle (2026-08-19 pattern).")
        near_support = (struct["support_dist_pct"] is not None
                         and struct["support_dist_pct"] <= MOMENTUM_DAILY_LEVEL_PROXIMITY_PCT)

        # Chase veto (2026-08-21, real incident: ETH swing RSI 97.5 -> 98.8
        # while the account tried to time entries off single scans of it --
        # see MOMENTUM_CHASE_RSI_MAX/_MIN's own comment). A standalone,
        # hard check -- NOT folded into explosion_score/exhaustion_score,
        # which only weight RSI as one factor among several and can dilute
        # an actually-extreme reading past the point where it should still
        # block something. Checked on BOTH timeframes, same "either one is
        # enough" convention as the trend veto above.
        chasing_long = float(sw.get("rsi", 50.0)) >= MOMENTUM_CHASE_RSI_MAX or float(dy.get("rsi", 50.0)) >= MOMENTUM_CHASE_RSI_MAX
        chasing_short = float(sw.get("rsi", 50.0)) <= MOMENTUM_CHASE_RSI_MIN or float(dy.get("rsi", 50.0)) <= MOMENTUM_CHASE_RSI_MIN

        # Breakout confirmation (2026-09-11, explicit user request) -- is
        # THIS coin's own recent move a genuine statistical outlier against
        # its own history (see 27_momentum_screener.MOMENTUM_BREAKOUT_
        # ZSCORE_MIN's own comment), not just "elevated" on the
        # cross-sectional score alone. Direction-agnostic (checked on
        # magnitude, |z|) for BOTH branches -- EXPLOSIVE wants a genuine
        # outlier move to ride, EXHAUSTION wants the extension that
        # justifies calling it "exhausted" to itself be real, not a mild
        # drift the cross-sectional score happened to rank highly this
        # cycle. Checked on DAY only (day's own 8-bar/2h window is the
        # more responsive of the two intervals for "did something
        # unusual just happen").
        breakout_confirmed = abs(float(dy.get("breakout_zscore", 0.0))) >= _r27.MOMENTUM_BREAKOUT_ZSCORE_MIN

        # Squeeze-breakout override (2026-09-17, explicit user request after
        # ZEC's real +18% pump (2026-09-16, 18:00-19:19 UTC) was missed --
        # resimulated afterward and confirmed the day-timeframe features at
        # the moment it broke out were already a textbook signal
        # (vol_z=4.07, squeeze_breakout=True, breakout_z=3.54, RSI=70.2 well
        # under the chase ceiling) -- the missed catch was an uptime gap
        # that night, not a signal-quality problem, but auditing the entry
        # gate afterward found a real second gap: requiring BOTH swing AND
        # day explosion_score to independently clear the floor is stricter
        # than a confirmed squeeze breakout on its own needs to be.
        # squeeze_breakout (27_momentum_screener.py's compute_features) is
        # directionally unambiguous by construction -- it only ever fires
        # on an upside break (close > upper Bollinger band after a real
        # recent squeeze), never a downside one -- so treating it as
        # sufficient for a LONG doesn't risk the wrong direction.
        #
        # Deliberately requires the FLAGGED timeframe to independently clear
        # momentum_explosion_min_eff (the already-event-adjusted floor) on
        # its OWN -- relaxes only the "both timeframes must simultaneously
        # agree" requirement, not the absolute score bar and not the macro-
        # event dampener. A squeeze breakout during an active FOMC-class
        # event still needs to clear the elevated floor, same as the
        # ordinary path -- letting it bypass the dampener entirely would
        # undermine a separate, already-reasoned safety mechanism for a
        # reason unrelated to why that mechanism exists.
        #
        # Does NOT bypass the other standing vetoes below (chase/exhaustion/
        # crowding/resistance) -- those protect against a different
        # question (is it too late/too risky to enter NOW), which a
        # confirmed breakout doesn't answer on its own. Also satisfies
        # breakout_confirmed -- squeeze_breakout is already its own real,
        # differently-computed statistical breakout signal, gating it
        # through the separate z-score check too would just double-count
        # the same "is this genuine" question. A trade entered via this
        # path on a weaker OTHER-timeframe score still gets a
        # correspondingly lower blended conviction (the formula right below
        # is unchanged), which sizes it smaller through the allocator --
        # this widens WHEN entry can trigger, not how big it gets sized
        # once it does.
        squeeze_breakout_confirmed = (
            (bool(dy.get("squeeze_breakout")) and dy["explosion_score"] >= momentum_explosion_min_eff)
            or (bool(sw.get("squeeze_breakout")) and sw["explosion_score"] >= momentum_explosion_min_eff)
        )

        if ((squeeze_breakout_confirmed
             or (sw["explosion_score"] >= momentum_explosion_min_eff
                 and dy["explosion_score"] >= momentum_explosion_min_eff))
                and not trend_bearish and not already_exhausted
                and not crowded_long_funding and not near_resistance and not chasing_long
                and (breakout_confirmed or squeeze_breakout_confirmed)):
            if squeeze_breakout_confirmed:
                print(f"  {name}: confirmed squeeze breakout (day={bool(dy.get('squeeze_breakout'))}, "
                      f"swing={bool(sw.get('squeeze_breakout'))}) -- entering LONG regardless of "
                      f"whether both timeframes independently clear the explosion-score floor.")
            conviction = (float(sw["explosion_score"]) + float(dy["explosion_score"])) / 200.0
            conviction *= event_conviction_mult
            sl, tp = compute_squeeze_trade_levels(price, cv, "LONG")
            if near_support:
                # Tighten stop toward support (2026-09-11, data-driven fix --
                # see the matching SHORT/near_resistance comment below for
                # the full incident; same logic mirrored for a LONG faded
                # near support). max() picks whichever is TIGHTER (closer to
                # entry, i.e. higher) -- never widens past the original
                # volatility-based stop, only tightens it when support is
                # closer to price than that stop already was.
                sl = max(sl, struct["support"] * (1 - STRUCTURE_BREACH_BUFFER_PCT))
            plans.append({"ticker": name, "direction": "LONG", "entry": price, "sl1": sl, "tp1": tp,
                          "conviction": conviction, "swing_score": float(sw["explosion_score"]),
                          "day_score": float(dy["explosion_score"]),
                          "structure_level": struct["support"] if near_support else None,
                          "regime": f"{swing_trend}/{day_trend}"})
        elif already_exhausted and (squeeze_breakout_confirmed
                or (sw["explosion_score"] >= momentum_explosion_min_eff
                    and dy["explosion_score"] >= momentum_explosion_min_eff)):
            print(f"  {name}: {'confirmed squeeze breakout' if squeeze_breakout_confirmed else 'EXPLOSIVE score clears the floor'} "
                  f"but day exhaustion_score "
                  f"({float(dy['exhaustion_score']):.0f}) is already at/above "
                  f"{MOMENTUM_MAX_EXHAUSTION_FOR_LONG_ENTRY:.0f} -- already overextended, looks "
                  f"like chasing the top (ACE/AVAX 2026-08-14 pattern). Skipping LONG entry.")
        elif crowded_long_funding and (squeeze_breakout_confirmed
                or (sw["explosion_score"] >= momentum_explosion_min_eff
                    and dy["explosion_score"] >= momentum_explosion_min_eff)):
            print(f"  {name}: {'confirmed squeeze breakout' if squeeze_breakout_confirmed else 'EXPLOSIVE score clears the floor'} "
                  f"but funding is already in the "
                  f"top {(1 - _r27.SQUEEZE_CROWDING_VETO_PCTILE) * 100:.0f}% most-crowded-long of "
                  f"today's universe -- long-squeeze/flush-down risk. Skipping LONG entry.")
        elif near_resistance and (squeeze_breakout_confirmed
                or (sw["explosion_score"] >= momentum_explosion_min_eff
                    and dy["explosion_score"] >= momentum_explosion_min_eff)):
            print(f"  {name}: {'confirmed squeeze breakout' if squeeze_breakout_confirmed else 'EXPLOSIVE score clears the floor'} "
                  f"but price ({price:.4g}) is within "
                  f"{MOMENTUM_DAILY_LEVEL_PROXIMITY_PCT:.1%} of daily resistance "
                  f"({struct['resistance']:.4g}, {struct['lookback_days']}d lookback, "
                  f"{struct['resistance_touches']}x tested) and hasn't cleared it -- would be "
                  f"longing the top. Skipping LONG entry.")
        elif event["active"] and (squeeze_breakout_confirmed
                or (sw["explosion_score"] >= MOMENTUM_EXPLOSION_SCORE_MIN
                    and dy["explosion_score"] >= MOMENTUM_EXPLOSION_SCORE_MIN)):
            print(f"  {name}: {'confirmed squeeze breakout' if squeeze_breakout_confirmed else f'EXPLOSIVE score clears the normal floor ({MOMENTUM_EXPLOSION_SCORE_MIN:.0f})'} "
                  f"but not the macro-event-dampened floor ({momentum_explosion_min_eff:.0f}) -- "
                  f"skipping LONG entry.")
        elif chasing_long and (squeeze_breakout_confirmed
                or (sw["explosion_score"] >= momentum_explosion_min_eff
                    and dy["explosion_score"] >= momentum_explosion_min_eff)):
            print(f"  {name}: {'confirmed squeeze breakout' if squeeze_breakout_confirmed else 'EXPLOSIVE score clears the floor'} "
                  f"but RSI (swing={float(sw.get('rsi', 0)):.0f}, "
                  f"day={float(dy.get('rsi', 0)):.0f}) is already at/above {MOMENTUM_CHASE_RSI_MAX:.0f} -- "
                  f"chasing an already-stretched move (ETH 2026-08-21 pattern). Skipping LONG entry.")
        elif (not breakout_confirmed and sw["explosion_score"] >= momentum_explosion_min_eff
                and dy["explosion_score"] >= momentum_explosion_min_eff):
            print(f"  {name}: EXPLOSIVE score clears the floor but day breakout_zscore "
                  f"({float(dy.get('breakout_zscore', 0.0)):+.2f}) doesn't clear "
                  f"+-{_r27.MOMENTUM_BREAKOUT_ZSCORE_MIN:.1f} -- ranks high cross-sectionally but "
                  f"isn't a genuine outlier against its own history. Skipping LONG entry.")

        if (sw["exhaustion_score"] >= momentum_exhaustion_min_eff
                and dy["exhaustion_score"] >= momentum_exhaustion_min_eff
                and not trend_bullish and not crowded_short and not near_support and not chasing_short
                and breakout_confirmed):
            conviction = (float(sw["exhaustion_score"]) + float(dy["exhaustion_score"])) / 200.0
            conviction *= event_conviction_mult
            sl, tp = compute_squeeze_trade_levels(price, cv, "SHORT")
            if near_resistance:
                # Tighten stop toward resistance (2026-09-11, data-driven fix
                # -- confirmed real via Monte Carlo: momentum's book has a
                # genuine negative edge, n=38, only 12% of resamples net
                # positive, not noise. Pulled the actual losing trades: the
                # biggest ones (XRP -$77.55, NEAR -$18.83, VVV -$15.31, LIT
                # -$32.51) all show a small favorable move (1-3% MFE)
                # followed by a LARGE adverse one (6-13% MAE) before the
                # pure volatility-based stop from compute_squeeze_trade_
                # levels() -- which has zero awareness of the resistance
                # this trade was faded against -- ever got hit. The entire
                # thesis of an EXHAUSTION short here is "resistance holds"
                # -- if it breaks, that's a fast, cheap invalidation, not a
                # reason to ride a stop all the way out to 13% away. min()
                # picks whichever is TIGHTER (closer to entry) -- never
                # widens past the original volatility-based stop, only
                # tightens it when resistance is closer to price than that
                # stop already was. Same buffer as the post-entry structure-
                # breach guard's mild tier (STRUCTURE_BREACH_BUFFER_PCT) --
                # deliberately, so the entry stop and that reactive guard
                # agree on what "the level broke" means instead of using
                # two different thresholds for the same judgment.
                sl = min(sl, struct["resistance"] * (1 + STRUCTURE_BREACH_BUFFER_PCT))
            plans.append({"ticker": name, "direction": "SHORT", "entry": price, "sl1": sl, "tp1": tp,
                          "conviction": conviction, "swing_score": float(sw["exhaustion_score"]),
                          "day_score": float(dy["exhaustion_score"]),
                          "structure_level": struct["resistance"] if near_resistance else None,
                          "regime": f"{swing_trend}/{day_trend}"})
        elif (crowded_short and sw["exhaustion_score"] >= momentum_exhaustion_min_eff
                and dy["exhaustion_score"] >= momentum_exhaustion_min_eff):
            print(f"  {name}: EXHAUSTION score clears the floor but funding is already in the "
                  f"top {(1 - _r27.SQUEEZE_CROWDING_VETO_PCTILE) * 100:.0f}% most-crowded-short of "
                  f"today's universe -- short-squeeze risk (SOL/XRP/UNI/ETH 2026-08-19 pattern). "
                  f"Skipping SHORT entry.")
        elif (near_support and sw["exhaustion_score"] >= momentum_exhaustion_min_eff
                and dy["exhaustion_score"] >= momentum_exhaustion_min_eff):
            print(f"  {name}: EXHAUSTION score clears the floor but price ({price:.4g}) is within "
                  f"{MOMENTUM_DAILY_LEVEL_PROXIMITY_PCT:.1%} of daily support "
                  f"({struct['support']:.4g}, {struct['lookback_days']}d lookback, "
                  f"{struct['support_touches']}x tested) and hasn't broken it -- would be "
                  f"shorting the bottom. Skipping SHORT entry.")
        elif (event["active"] and sw["exhaustion_score"] >= MOMENTUM_EXHAUSTION_SCORE_MIN
                and dy["exhaustion_score"] >= MOMENTUM_EXHAUSTION_SCORE_MIN):
            print(f"  {name}: EXHAUSTION score clears the normal floor ({MOMENTUM_EXHAUSTION_SCORE_MIN:.0f}) "
                  f"but not the macro-event-dampened floor ({momentum_exhaustion_min_eff:.0f}) -- "
                  f"skipping SHORT entry.")
        elif (chasing_short and sw["exhaustion_score"] >= momentum_exhaustion_min_eff
                and dy["exhaustion_score"] >= momentum_exhaustion_min_eff):
            print(f"  {name}: EXHAUSTION score clears the floor but RSI (swing={float(sw.get('rsi', 0)):.0f}, "
                  f"day={float(dy.get('rsi', 0)):.0f}) is already at/below {MOMENTUM_CHASE_RSI_MIN:.0f} -- "
                  f"chasing an already-oversold dump. Skipping SHORT entry.")
        elif (not breakout_confirmed and sw["exhaustion_score"] >= momentum_exhaustion_min_eff
                and dy["exhaustion_score"] >= momentum_exhaustion_min_eff):
            print(f"  {name}: EXHAUSTION score clears the floor but day breakout_zscore "
                  f"({float(dy.get('breakout_zscore', 0.0)):+.2f}) doesn't clear "
                  f"+-{_r27.MOMENTUM_BREAKOUT_ZSCORE_MIN:.1f} -- the extension that would justify "
                  f"calling this 'exhausted' isn't itself a real outlier. Skipping SHORT entry.")

        # Structure-fade entries (2026-08-19, explicit user request: "open
        # shorts and longs at support and resistance") -- see
        # 48_momentum_executor.py's identical block for the full rationale.
        # Independent of EXPLOSION/EXHAUSTION scores; only one plan per
        # ticker per cycle. UNVALIDATED -- no graded trade history yet.
        # Gated by `not compressed_during_event` (2026-09-14, see that
        # variable's own comment above) -- this is the literal "fade a
        # level" feature the 2026-08-18/19 incident hit directly, so it's
        # where that veto is scoped to first.
        already_planned = any(p["ticker"] == name for p in plans)
        if (not already_planned and near_support and not trend_bearish and not already_exhausted
                and not compressed_during_event
                and float(dy.get("rsi", 50.0)) <= MOMENTUM_STRUCTURE_FADE_RSI_OVERSOLD
                and _weekly_fade_confirmed(name, "low")):
            conviction = (MOMENTUM_STRUCTURE_FADE_CONVICTION_BASE
                          + 0.15 * min(1.0, struct["support_touches"] / 3.0))
            conviction *= event_conviction_mult
            sl, tp = compute_squeeze_trade_levels(price, cv, "LONG")
            sl = min(sl, struct["support"] * (1 - MOMENTUM_STRUCTURE_FADE_LEVEL_SL_BUFFER_PCT))
            if struct["resistance"] is not None:
                tp = min(tp, struct["resistance"])
            plans.append({"ticker": name, "direction": "LONG", "entry": price, "sl1": sl, "tp1": tp,
                          "conviction": conviction, "swing_score": float(sw.get("exhaustion_score", 0.0)),
                          "day_score": float(dy.get("rsi", 0.0)), "signal_type": "structure_fade",
                          "structure_level": struct["support"], "regime": f"{swing_trend}/{day_trend}"})
            print(f"  {name}: structure-fade LONG -- price ({price:.4g}) within "
                  f"{MOMENTUM_DAILY_LEVEL_PROXIMITY_PCT:.1%} of daily support ({struct['support']:.4g}, "
                  f"{struct['support_touches']}x tested), day RSI {float(dy['rsi']):.0f} "
                  f"(<= {MOMENTUM_STRUCTURE_FADE_RSI_OVERSOLD:.0f}), trend not bearish. "
                  f"conviction={conviction:.2f}")
        elif (not already_planned and near_resistance and not trend_bullish
                and not compressed_during_event
                and float(dy.get("rsi", 50.0)) >= MOMENTUM_STRUCTURE_FADE_RSI_OVERBOUGHT
                and _weekly_fade_confirmed(name, "high")):
            conviction = (MOMENTUM_STRUCTURE_FADE_CONVICTION_BASE
                          + 0.15 * min(1.0, struct["resistance_touches"] / 3.0))
            conviction *= event_conviction_mult
            sl, tp = compute_squeeze_trade_levels(price, cv, "SHORT")
            sl = max(sl, struct["resistance"] * (1 + MOMENTUM_STRUCTURE_FADE_LEVEL_SL_BUFFER_PCT))
            if struct["support"] is not None:
                tp = max(tp, struct["support"])
            plans.append({"ticker": name, "direction": "SHORT", "entry": price, "sl1": sl, "tp1": tp,
                          "conviction": conviction, "swing_score": float(sw.get("explosion_score", 0.0)),
                          "day_score": float(dy.get("rsi", 0.0)), "signal_type": "structure_fade",
                          "structure_level": struct["resistance"], "regime": f"{swing_trend}/{day_trend}"})
            print(f"  {name}: structure-fade SHORT -- price ({price:.4g}) within "
                  f"{MOMENTUM_DAILY_LEVEL_PROXIMITY_PCT:.1%} of daily resistance "
                  f"({struct['resistance']:.4g}, {struct['resistance_touches']}x tested), day RSI "
                  f"{float(dy['rsi']):.0f} (>= {MOMENTUM_STRUCTURE_FADE_RSI_OVERBOUGHT:.0f}), "
                  f"trend not bullish. conviction={conviction:.2f}")

    # Majors breakout (2026-09-11, user-requested: "how do we cash [catch]
    # movement like that next time" -- see majors_breakout.py's docstring
    # for the real, confirmed gap this closes: BTC/ETH's cross-sectional
    # percentile score structurally under-rates their own big moves
    # against an alt-heavy universe -- confirmed live the same day, ZERO
    # EXPLOSIVE rows for either ticker across a +3.3%/+6.7% move. Judged
    # against each major's OWN history instead, additive to everything
    # above (never overrides an existing plan for the same coin). Still
    # runs through the SAME trend/chase-RSI vetoes as every other momentum
    # entry -- new signal, not a new unvetted path. Macro-event risk is
    # DAMPENED (conviction cut), not hard-blocked, same as everywhere else
    # in this function -- deliberately, since the incident that motivated
    # this feature was itself a macro-event-window move this dampening
    # style is specifically designed to still allow through.
    for major in majors_breakout.scan_majors_breakout():
        name = major["ticker"]
        if name not in common or any(p["ticker"] == name for p in plans):
            continue   # no fresh trend/macro context for this cycle, or
                       # already has a plan from the normal path above --
                       # never send two competing plans for the same coin.
        sw, dy = swing.loc[name], day.loc[name]
        day_trend = dy.get("trend", "NEUTRAL")
        swing_trend = sw.get("trend", "NEUTRAL")
        trend_bearish = "BEARISH" in (day_trend, swing_trend)
        trend_bullish = "BULLISH" in (day_trend, swing_trend)
        chasing_long = (float(sw.get("rsi", 50.0)) >= MOMENTUM_CHASE_RSI_MAX
                         or float(dy.get("rsi", 50.0)) >= MOMENTUM_CHASE_RSI_MAX)
        chasing_short = (float(sw.get("rsi", 50.0)) <= MOMENTUM_CHASE_RSI_MIN
                          or float(dy.get("rsi", 50.0)) <= MOMENTUM_CHASE_RSI_MIN)
        event = macro_events.get_event_risk(name)   # UTC handled internally now, see that function's own comment

        if major["direction"] == "LONG" and (trend_bearish or chasing_long):
            print(f"  {name}: majors-breakout LONG (z={major['breakout_zscore']:+.2f}) vetoed -- "
                  f"{'trend bearish' if trend_bearish else 'RSI already chasing'}.")
            continue
        if major["direction"] == "SHORT" and (trend_bullish or chasing_short):
            print(f"  {name}: majors-breakout SHORT (z={major['breakout_zscore']:+.2f}) vetoed -- "
                  f"{'trend bullish' if trend_bullish else 'RSI already chasing'}.")
            continue

        major["conviction"] = min(1.0, major["conviction"] * event["conviction_mult"])
        major["regime"] = f"{swing_trend}/{day_trend}"
        plans.append(major)
        print(f"  {name}: majors-breakout {major['direction']} -- self-referential z-score "
              f"{major['breakout_zscore']:+.2f} vs its own {majors_breakout.BREAKOUT_HISTORY_BARS}-bar "
              f"history, vol_z {major['breakout_vol_z']:.2f}"
              f"{' (macro-dampened)' if event['active'] else ''}. conviction={major['conviction']:.2f}")

    # Daily breakout, full universe (2026-09-22) -- see majors_breakout.py's
    # own "scan_daily_breakout()" docstring section for the real alt-rally
    # incident this closes: the SAME self-referential idea as the BTC/ETH
    # block just above, generalized to every scanned ticker, with a daily
    # (not 2h) window so it catches a slow multi-day grind, not just a
    # sharp spike. Same collision/veto treatment as majors-breakout above
    # -- additive, never overrides an existing plan, same trend/chase-RSI/
    # macro-dampener gates, no exhaustion/crowding/resistance check (this
    # is a fresh-history-based signal, not the cross-sectional one those
    # vetoes were built against).
    daily_tickers = {name: f"{name}/USDC:USDC" for name in common}
    for cand in majors_breakout.scan_daily_breakout(daily_tickers):
        name = cand["ticker"]
        if name not in common or any(p["ticker"] == name for p in plans):
            continue
        sw, dy = swing.loc[name], day.loc[name]
        day_trend = dy.get("trend", "NEUTRAL")
        swing_trend = sw.get("trend", "NEUTRAL")
        trend_bearish = "BEARISH" in (day_trend, swing_trend)
        trend_bullish = "BULLISH" in (day_trend, swing_trend)
        chasing_long = (float(sw.get("rsi", 50.0)) >= MOMENTUM_CHASE_RSI_MAX
                         or float(dy.get("rsi", 50.0)) >= MOMENTUM_CHASE_RSI_MAX)
        chasing_short = (float(sw.get("rsi", 50.0)) <= MOMENTUM_CHASE_RSI_MIN
                          or float(dy.get("rsi", 50.0)) <= MOMENTUM_CHASE_RSI_MIN)
        event = macro_events.get_event_risk(name)

        if cand["direction"] == "LONG" and (trend_bearish or chasing_long):
            print(f"  {name}: daily-breakout LONG (z={cand['breakout_zscore']:+.2f}) vetoed -- "
                  f"{'trend bearish' if trend_bearish else 'RSI already chasing'}.")
            continue
        if cand["direction"] == "SHORT" and (trend_bullish or chasing_short):
            print(f"  {name}: daily-breakout SHORT (z={cand['breakout_zscore']:+.2f}) vetoed -- "
                  f"{'trend bullish' if trend_bullish else 'RSI already chasing'}.")
            continue

        cand["conviction"] = min(1.0, cand["conviction"] * event["conviction_mult"])
        cand["regime"] = f"{swing_trend}/{day_trend}"
        plans.append(cand)
        print(f"  {name}: daily-breakout {cand['direction']} -- self-referential z-score "
              f"{cand['breakout_zscore']:+.2f} vs its own "
              f"{cand.get('breakout_history_bars', majors_breakout.DAILY_BREAKOUT_HISTORY_BARS)}-day "
              f"history, vol_z {cand['breakout_vol_z']:.2f}"
              f"{' (macro-dampened)' if event['active'] else ''}. conviction={cand['conviction']:.2f}")

    # MA cross (2026-09-30, explicit user request) -- ma_cross_screener.py's
    # SMA(10)/SMA(30) crossover, the SAME MA_Cross 16_backtesting.py has
    # backtested for a while (and 62_strategy_selector.py already validates
    # per-ticker for the MEANREVERT engine's own quiet override). This is
    # the first place it runs as an explicit, universe-wide live signal
    # rather than a buried single-ticker override -- see ma_cross_screener.
    # py's own module docstring for why it's wired here (signal_type, not a
    # new top-level strategy) and why it deliberately reuses momentum's
    # existing tranche/ratchet/sizing/allocator/concentration-cap machinery
    # instead of forking a second copy of it. Same collision/veto treatment
    # as majors-breakout/daily-breakout above -- additive, never overrides
    # an existing plan, same trend/chase-RSI/macro-dampener gates.
    ma_cross_tickers = {name: f"{name}/USDC:USDC" for name in common}
    for cand in ma_cross_screener.scan_ma_cross(ma_cross_tickers):
        name = cand["ticker"]
        if name not in common or any(p["ticker"] == name for p in plans):
            continue
        sw, dy = swing.loc[name], day.loc[name]
        day_trend = dy.get("trend", "NEUTRAL")
        swing_trend = sw.get("trend", "NEUTRAL")
        trend_bearish = "BEARISH" in (day_trend, swing_trend)
        trend_bullish = "BULLISH" in (day_trend, swing_trend)
        chasing_long = (float(sw.get("rsi", 50.0)) >= MOMENTUM_CHASE_RSI_MAX
                         or float(dy.get("rsi", 50.0)) >= MOMENTUM_CHASE_RSI_MAX)
        chasing_short = (float(sw.get("rsi", 50.0)) <= MOMENTUM_CHASE_RSI_MIN
                          or float(dy.get("rsi", 50.0)) <= MOMENTUM_CHASE_RSI_MIN)
        event = macro_events.get_event_risk(name)

        if cand["direction"] == "LONG" and (trend_bearish or chasing_long):
            print(f"  {name}: ma-cross LONG (fast {cand['ma_fast']:.4g} > slow {cand['ma_slow']:.4g}) "
                  f"vetoed -- {'trend bearish' if trend_bearish else 'RSI already chasing'}.")
            continue
        if cand["direction"] == "SHORT" and (trend_bullish or chasing_short):
            print(f"  {name}: ma-cross SHORT (fast {cand['ma_fast']:.4g} < slow {cand['ma_slow']:.4g}) "
                  f"vetoed -- {'trend bullish' if trend_bullish else 'RSI already chasing'}.")
            continue

        cand["conviction"] = min(1.0, cand["conviction"] * event["conviction_mult"])
        cand["regime"] = f"{swing_trend}/{day_trend}"
        plans.append(cand)
        print(f"  {name}: ma-cross {cand['direction']} -- SMA{ma_cross_screener.MA_CROSS_FAST_PERIOD} "
              f"{cand['ma_fast']:.4g} vs SMA{ma_cross_screener.MA_CROSS_SLOW_PERIOD} {cand['ma_slow']:.4g}"
              f"{' (macro-dampened)' if event['active'] else ''}. conviction={cand['conviction']:.2f}")

    # ETH cascade-continuation (2026-09-11) -- see majors_breakout.
    # scan_eth_cascade_continuation()'s own docstring for the full
    # backtest rationale (fading loses money, following an extreme move
    # is where the real, ETH-only edge is). Deliberately does NOT run
    # through the trend/chase-RSI vetoes every other momentum entry
    # above gets -- those exist to stop CHASING an already-stretched
    # move for the EXPLOSIVE/EXHAUSTION signal class, but chasing the
    # move IS this signal's entire premise (it enters BECAUSE the move
    # was extreme); applying that veto here would silently gut the
    # exact thing that was backtested. Still gets the same macro-event
    # conviction dampening as everything else, for consistency.
    cascade = majors_breakout.scan_eth_cascade_continuation()
    if cascade and cascade["ticker"] not in {p["ticker"] for p in plans}:
        event = macro_events.get_event_risk(cascade["ticker"])   # UTC handled internally now
        cascade["conviction"] = min(1.0, cascade["conviction"] * event["conviction_mult"])
        plans.append(cascade)
        print(f"  {cascade['ticker']}: cascade-continuation {cascade['direction']} -- "
              f"self-referential z-score {cascade['cascade_zscore']:+.2f} on the last closed "
              f"hourly bar (ETH-only, {majors_breakout.CASCADE_HOLD_HOURS}h unconditional hold)"
              f"{' (macro-dampened)' if event['active'] else ''}. conviction={cascade['conviction']:.2f}")

    # Grouped, deduplicated macro-event print -- see macro_reason_groups'
    # own comment inside the per-ticker loop above. One line per DISTINCT
    # reason (almost always just one -- everyone sharing the same active
    # calendar event/headline set -- occasionally two or three, when a
    # ticker has genuinely extra news of its own), not one per ticker.
    for reason_key, tickers in macro_reason_groups.items():
        print(f"  {', '.join(tickers)}: {reason_key}")

    # Squeeze-guard consistency (2026-10-20, real finding): the additive
    # paths above (majors/daily breakout, MA cross, cascade) skip the
    # crowded-short veto, but manage_open_positions()'s squeeze defense
    # reads this SAME funding_fuel_pctile and force-closes a flat-or-losing
    # short at the same threshold -- W x3, BNB, JUP, WLFI, BTC, XMR were all
    # entered then closed ~1 min later (10/13-10/20), paying fees for
    # nothing. Never open a short the guard would close on its next pass.
    kept = []
    for p in plans:
        pctile = squeeze_pctile_by_ticker.get(p["ticker"], 0.0)
        if p["direction"] == "SHORT" and pctile >= _r27.SQUEEZE_CROWDING_VETO_PCTILE:
            print(f"  {p['ticker']}: {p.get('signal_type') or 'momentum'} SHORT vetoed -- funding in the "
                  f"most-crowded-short tail (pctile={pctile:.2f}); the squeeze guard would close it at once.")
            continue
        kept.append(p)
    plans = kept

    return plans, squeeze_pctile_by_ticker


# ============================================================
# News strategy -- merged in from news_entry_bot.py (2026-09-14). See the
# NEWS_* constants' own comment block for why this exists as a third
# strategy here instead of staying a separate standalone process.
# ============================================================
def _load_news_ai_autonomous_state():
    if os.path.exists(NEWS_AI_AUTONOMOUS_STATE_PATH):
        try:
            import json
            with open(NEWS_AI_AUTONOMOUS_STATE_PATH) as f:
                return json.load(f)
        except Exception:
            pass
    return {"enabled_at": None}


def _save_news_ai_autonomous_state(state):
    import json
    with open(NEWS_AI_AUTONOMOUS_STATE_PATH, "w") as f:
        json.dump(state, f)


def news_ai_autonomous_hours_remaining(requested: bool):
    """Ported unchanged (semantics) from news_entry_bot.py's own
    ai_autonomous_hours_remaining() -- returns (is_active_now,
    hours_remaining_or_None). First time --news-ai-autonomous is passed,
    starts a real 24h clock persisted to disk (survives across --loop
    cycles and restarts); once NEWS_AI_AUTONOMOUS_MAX_HOURS elapses,
    autonomy switches itself back off automatically -- re-passing the flag
    afterward starts a fresh window rather than silently resuming a stale
    one. Uses this file's OWN state path (NEWS_AI_AUTONOMOUS_STATE_PATH),
    not news_entry_bot.py's -- see that constant's own comment."""
    if not requested:
        return False, None
    state = _load_news_ai_autonomous_state()
    now = datetime.now(timezone.utc)
    enabled_at = state.get("enabled_at")
    if enabled_at is None:
        state["enabled_at"] = now.isoformat()
        _save_news_ai_autonomous_state(state)
        print(f"  !! NEWS AI-AUTONOMOUS TRIAL STARTED -- expires automatically in "
              f"{NEWS_AI_AUTONOMOUS_MAX_HOURS:.0f}h ({now.isoformat()}).")
        return True, NEWS_AI_AUTONOMOUS_MAX_HOURS
    started = datetime.fromisoformat(enabled_at)
    elapsed_hours = (now - started).total_seconds() / 3600.0
    remaining = NEWS_AI_AUTONOMOUS_MAX_HOURS - elapsed_hours
    if remaining <= 0:
        print(f"  !! NEWS AI-AUTONOMOUS TRIAL EXPIRED ({elapsed_hours:.1f}h elapsed, limit "
              f"{NEWS_AI_AUTONOMOUS_MAX_HOURS:.0f}h) -- reverting to deterministic-only "
              f"news scanning. Pass --news-ai-autonomous again to start a fresh trial window.")
        return False, 0.0
    return True, remaining


def _fetch_price_and_vol(ticker):
    """Shared price/daily-vol lookup for both news scan paths below --
    returns (price, cv) or (None, None) if data isn't available. Local
    data_loader import matches this file's own established pattern (see
    main()'s "import data_loader as dl") -- not imported at module level,
    so every call site that needs it imports it locally."""
    import data_loader as dl
    symbol = dl.SYMBOLS.get(ticker) or dl.COMMON_SYMBOLS.get(ticker)
    if not symbol:
        return None, None
    try:
        df = dl.fetch_ohlcv(symbol)
        if df is None or len(df) < NEWS_VOL_WINDOW + 5:
            return None, None
        price = float(df["close"].iloc[-1])                       # live price = entry anchor
        closed = dl.drop_forming_bar(df)                          # vol from closed days only
        cv = float(closed["log_return"].tail(NEWS_VOL_WINDOW).std())
        if not cv or cv <= 0 or not np.isfinite(cv):
            return None, None
        return price, cv
    except Exception as e:
        print(f"  {ticker}: price/vol fetch failed, skipping news candidate -- {e}")
        return None, None


def _news_candidate_plan(ticker, direction, price, cv, conviction, whale_actor, title, source):
    """Builds one news-entry plan dict, same ATR-style SL/TP convention
    news_entry_bot.py's own scan_candidates()/scan_autonomous_candidates()
    used (NEWS_SL_ATR_MULT/NEWS_TP_ATR_MULT on daily-bar volatility, NOT
    re-invented here). Shaped to match momentum's own plan dict
    (ticker/direction/entry/sl1/tp1/conviction/...) so it flows through
    the SAME downstream sizing/allocation/entry-processing code."""
    if direction == "bullish":
        direction = "LONG"
    elif direction == "bearish":
        direction = "SHORT"
    if direction == "LONG":
        sl1 = price * (1 - NEWS_SL_ATR_MULT * cv)
        tp1 = price * (1 + NEWS_TP_ATR_MULT * cv)
    else:
        sl1 = price * (1 + NEWS_SL_ATR_MULT * cv)
        tp1 = price * (1 - NEWS_TP_ATR_MULT * cv)
    return {"ticker": ticker, "direction": direction, "entry": price, "sl1": sl1, "tp1": tp1,
            "conviction": conviction, "whale_actor": whale_actor, "headline_title": title,
            "signal_type": "news_entry", "source": source, "structure_level": None, "regime": None}


def generate_news_signals(ai_autonomous_requested: bool = False, exclude_tickers=None):
    """
    Returns a list of actionable news-entry plans, same shape as
    generate_momentum_signals()'s own plans list. Combines TWO independent
    scan paths, exactly as news_entry_bot.py's own run_once() did:
      1. Deterministic (news_feed.scan_headline_entry_candidates) -- a
         named whale actor + an unambiguous buy/sell verb, ALWAYS active
         once --enable-news is on, no separate opt-in.
      2. AI-autonomous (news_feed.get_soft_headline_candidates +
         llm_advisor.get_llm_autonomous_headline_read) -- only when
         news_ai_autonomous_hours_remaining() says the bounded trial is
         currently armed. Uses the LLM's own confidence AS this
         candidate's conviction (graded, unlike the deterministic path's
         flat NEWS_DETERMINISTIC_CONVICTION), gated by
         NEWS_AUTONOMOUS_MIN_CONFIDENCE as a second, code-side floor on
         top of the LLM's own high should_trade bar.
    `exclude_tickers`: same role as news_entry_bot.py's own call (coins
    already open, so headlines about a position we're already in don't
    also generate a second, redundant "new entry" candidate).
    """
    exclude_tickers = set(exclude_tickers or [])
    plans = []
    try:
        raw = news_feed.scan_headline_entry_candidates(exclude_tickers=exclude_tickers)
    except Exception as e:
        print(f"  news scan failed, skipping this cycle: {e}")
        raw = []
    for cand in raw:
        price, cv = _fetch_price_and_vol(cand["ticker"])
        if price is None:
            continue
        plan = _news_candidate_plan(cand["ticker"], cand["direction"], price, cv,
                                    NEWS_DETERMINISTIC_CONVICTION, cand["whale_actor"],
                                    cand["title"], "deterministic")
        plans.append(plan)
        print(f"  {cand['ticker']}: news entry candidate ({plan['direction']}) -- "
              f"whale={cand['whale_actor']!r}: \"{cand['title']}\"  conviction={plan['conviction']:.2f}")

    ai_active, ai_hours_left = news_ai_autonomous_hours_remaining(ai_autonomous_requested)
    if ai_active:
        print(f"  news AI-autonomous trial ACTIVE ({ai_hours_left:.1f}h remaining) -- also scanning "
              f"headlines the deterministic scan above would reject...")
        already_found = exclude_tickers | {p["ticker"] for p in plans}
        try:
            soft_raw = news_feed.get_soft_headline_candidates(exclude_tickers=already_found)
        except Exception as e:
            print(f"  news AI-autonomous scan failed, skipping this cycle: {e}")
            soft_raw = []
        for cand in soft_raw:
            ticker = cand["ticker"]
            price, cv = _fetch_price_and_vol(ticker)
            if price is None:
                continue
            judgment = llm_advisor.get_llm_autonomous_headline_read(
                ticker, cand["title"], {"price": price, "recent_daily_volatility": cv})
            if not judgment["active"] or judgment["confidence"] < NEWS_AUTONOMOUS_MIN_CONFIDENCE:
                continue
            print(f"  {ticker}: AI-autonomous {judgment['direction']} "
                  f"(confidence={judgment['confidence']:.0%}) -- {judgment['reasoning']}")
            plan = _news_candidate_plan(ticker, judgment["direction"], price, cv,
                                        judgment["confidence"], f"AI ({judgment['confidence']:.0%} conf)",
                                        cand["title"], "ai_autonomous")
            plans.append(plan)
    return plans


ALERTS_CONFIG_PATH = os.path.join(SUITE_DIR, "alerts_config.json")
_alerts_config_cache = None


def _load_alerts_config():
    """Cached (loaded once per process) -- alerts_config.json is optional:
    missing file or blank fields means alerting is disabled, not an error."""
    global _alerts_config_cache
    if _alerts_config_cache is None:
        _alerts_config_cache = {}
        if os.path.exists(ALERTS_CONFIG_PATH):
            try:
                import json
                with open(ALERTS_CONFIG_PATH) as f:
                    _alerts_config_cache = json.load(f)
            except Exception:
                pass   # malformed config -- alerting stays disabled, never crashes the trading loop over this
    return _alerts_config_cache


def send_alert(message: str):
    """Best-effort Telegram notification for anything that needs a human's
    attention between --loop cycles (ERROR placements, TP_FAILED, an
    untracked/unprotected position found, a signal-invalidation close) --
    the console output from a background --loop process isn't something
    anyone's watching in real time. Never raises: a failed alert must never
    be the thing that takes down the trading loop, and running without
    alerts_config.json configured at all is a fully supported (silent)
    no-op, not a misconfiguration."""
    cfg = _load_alerts_config()
    token = cfg.get("telegram_bot_token")
    chat_id = cfg.get("telegram_chat_id")
    if not token or not chat_id:
        return
    if _alert_recently_sent(message):
        return
    try:
        import requests
        requests.post(f"https://api.telegram.org/bot{token}/sendMessage",
                       json={"chat_id": chat_id, "text": f"[Script 30] {message}"},
                       timeout=10)
    except Exception:
        pass


def _alert_and_print(message: str):
    """send_alert + the console/log file. alt_executor reports outcomes ONLY
    through its alert callback, so with plain send_alert every vol-breakout
    stop-entry rejection since 10/20 reached Telegram and nowhere else --
    bot_logs showed nothing at all (found 2026-10-22)."""
    print(f"  {message}")
    send_alert(message)


ALERT_DEDUPE_PATH = os.path.join(SUITE_DIR, "alert_dedupe_state.json")
ALERT_REPEAT_COOLDOWN_H = 4.0

# 2026-11-21, explicit user decision: adverse news NEVER force-closes a
# position -- alert only, the stop-loss / take-profit brackets decide the
# exit. Real incident: a BTC LONG (momentum major_breakout, entry 60578) was
# market-closed at 60293 for -$0.61 because news_feed's keyword heuristic
# read "Bitcoin rebounds above $60,000 after $1.8 billion crypto liquidation
# wave" as BEARISH; neither SL (59335) nor TP1 (61410) had been touched.
# Closing on a headline second-guesses the TP/SL the trade was sized for.
# Set True only to restore the old auto-close behavior.
NEWS_FORCE_CLOSE_ENABLED = False


def _alert_recently_sent(message):
    """True if the same alert already went out within ALERT_REPEAT_COOLDOWN_H.

    2026-10-20, real finding: condition-based alerts re-fire every cycle
    while the condition holds -- "XPL margin below floor" went out ~440
    times and "SQUEEZE RISK on ADOPTED XMR" ~100 times over a few days, one
    Telegram message every 2-5 minutes. Numbers are stripped before
    comparing (a moving price/pnl isn't a new alert), so the first
    occurrence always sends and a still-true condition re-alerts every few
    hours instead of every cycle. Fails open: any state-file problem sends."""
    import re
    key = re.sub(r"[-+$]?\d[\d,.]*%?", "#", message)[:300]
    now = time.time()
    try:
        with open(ALERT_DEDUPE_PATH) as f:
            state = json.load(f)
    except Exception:
        state = {}
    last = state.get(key)
    if last is not None and now - last < ALERT_REPEAT_COOLDOWN_H * 3600:
        return True
    state = {k: v for k, v in state.items() if now - v < ALERT_REPEAT_COOLDOWN_H * 3600}
    state[key] = now
    try:
        with open(ALERT_DEDUPE_PATH + ".tmp", "w") as f:
            json.dump(state, f)
        os.replace(ALERT_DEDUPE_PATH + ".tmp", ALERT_DEDUPE_PATH)
    except Exception:
        pass
    return False


def _cancel_superseded_order(broker, coin, oid, context):
    """Cancel a resting order that's being replaced by a fresh one (a new
    SL after the ratchet/tranche-finalize widens it, a stale tranche-2 add
    once its own SL has already fired). Best-effort and NEVER raises, same
    contract as every `try: broker.cancel_order(...) except Exception:
    pass` call site this replaces -- but unlike a bare swallow, a FAILED
    cancel is checked against the live open-orders list before being
    written off as "already gone".

    BUG FIX (2026-09-21/22, found live): every one of those call sites
    assumed a cancel exception always meant the order had already
    triggered/filled/vanished. Confirmed false: the profit ratchet's own
    old-SL cancel failed silently on a real ETH position and left a
    stale, undersized stop (0.0164 of a since-grown 0.1488 position)
    resting for ~5 hours alongside the new one -- invisible in every log,
    only found by cross-checking the exchange's own open-orders list
    directly. A cancel failure is still MOSTLY benign (the common case
    really is "already gone"), so this still never retries or blocks the
    caller -- it only makes a GENUINE leftover order visible instead of
    silently vanishing, by paying for one extra get_open_orders() call
    ONLY on the failure path (the common, order-really-gone path costs
    nothing extra)."""
    if oid is None or (isinstance(oid, float) and pd.isna(oid)):
        return
    try:
        broker.cancel_order(coin, int(oid))
        return
    except Exception as e:
        cancel_err = e
    try:
        still_resting = any(o.get("oid") == int(oid) for o in broker.get_open_orders())
    except Exception:
        return   # can't verify either way -- assume benign, same as the old blanket behavior
    if still_resting:
        print(f"  !! {coin}: cancel of superseded order {oid} ({context}) FAILED and it is STILL "
              f"RESTING on the exchange ({cancel_err}) -- left in place, needs manual cleanup.")


def _attach_tranche1_tps(broker, coin, is_buy, row):
    """Place TP1/TP2 for tranche 1's own size (row tp1_sz/tp2_sz, set at
    entry against tranche 1 only) at the row's ORIGINAL tp1/tp2. A zero-size
    leg (too small to split -> one full-size leg at tp1) is skipped rather
    than sent as a $0 order. Raises on the first rejected leg. Returns
    (tp1_oid, tp2_oid), either possibly None."""
    oids = []
    for sz_col, px_col in (("tp1_sz", "tp1"), ("tp2_sz", "tp2")):
        sz = float(row[sz_col]) if pd.notna(row.get(sz_col)) else 0.0
        if sz <= 0 or pd.isna(row.get(px_col)):
            oids.append(None)
            continue
        resp = _retry(lambda: broker.take_profit(coin, not is_buy, sz, float(row[px_col])))
        errors = _order_errors(resp)
        if errors:
            raise RuntimeError("; ".join(errors))
        got = _order_oids(resp)
        oids.append(got[0] if got else None)
    return oids[0], oids[1]


def _close_fills_for_this_trade(fills):
    """
    Close fills belonging to ONE logical trade: everything from the first
    fill in `fills` up to and including the fill that takes the position
    back to flat. Later fills on the same coin are a different trade.

    BUG FIX (2026-09-21, found auditing the printed live "track record"
    against the exchange's own fills): reconcile_live_orders() and
    _finalize_forced_close() used to sum EVERY Close fill on the coin since
    the row's entry, assuming at most one trade per coin is ever open at a
    time. That breaks when a second position on the same coin opens after
    this row's own trade already flattened and has no logged row of its own
    (opened by hand, or by a path that never logs here). Confirmed live:
    the ETH row (entry 2026-09-18 14:12, real trade stopped out +$0.49 at
    15:45) also swept up a separate ETH long opened 82s later (closed
    09-19 13:39, +$5.17), so it logged +$5.66, a blended exit price and the
    wrong exit_time -- $5.17 of another trade's P&L inside the "automated"
    win-rate/total.

    Uses the exchange's own `startPosition` on each fill (size held BEFORE
    that fill), so it is stateless. Same-timestamp fills sort largest
    remaining position first so a partial close is never processed after
    the fill that flattens it. A fill that flips through zero ends the
    trade but is not counted as a close (unchanged: its size mixes the
    close and the re-open). Fills without startPosition/side fall back to
    the old open-ended behavior rather than guessing.
    """
    closes = []
    for f in sorted(fills, key=lambda f: (f.get("time", 0), -abs(float(f.get("startPosition") or 0.0)))):
        if "Close" in f.get("dir", ""):
            closes.append(f)
        if f.get("startPosition") is None or f.get("side") is None:
            continue
        before = float(f["startPosition"])
        sz = float(f["sz"])
        after = before + (sz if f["side"] == "B" else -sz)
        flat = abs(after) <= 1e-9 * max(abs(before), sz, 1.0)
        flipped = after != 0 and before != 0 and (before > 0) != (after > 0)
        if before != 0 and (flat or flipped):
            break
    return closes


def _fees_for_this_trade(fills, closes):
    """Total exchange fees (open + add + close fills) for the trade that
    `closes` (from _close_fills_for_this_trade) ends -- every fill from the
    row's entry up to its last close. 2026-10-28: realized_pnl is the
    exchange's closedPnl, which is GROSS of fees, so the track record, win
    rate, loss-streak guard and Kelly all overstated results (a trade that
    lost money after fees still counted as a win). Stored separately in
    fees_paid; risk_guards.net_pnl() is the net figure."""
    if not closes:
        return None
    t_end = max(f["time"] for f in closes)
    return sum(float(f.get("fee") or 0.0) for f in fills if f.get("time", 0) <= t_end)


FEE_BACKFILL_ROWS_PER_CYCLE = 15   # closed rows from before fees_paid existed, filled in a few
                                   # per cycle (one read-only fills call each) so the clean-epoch
                                   # record becomes net of fees without a burst of API calls.
_FEE_BACKFILL_TRIED = set()        # (timestamp, coin) already attempted this process -- an
                                   # unmatchable row must not eat the budget every cycle.


def reconcile_live_orders(broker):
    """
    live_orders_log.csv only records intent at entry time -- this fills in
    what actually happened. For every LIVE row that placed an entry
    (status PLACED or SL_ONLY) and isn't marked closed yet: if that coin no
    longer shows an open position on Hyperliquid, pull fills since the
    entry's timestamp and sum the closing ones up to the point the position
    returns to flat (_close_fills_for_this_trade -- NOT every later Close
    fill on the coin, which would absorb any second trade on it) into a
    realized exit price and P&L. Mirrors Script 29's resolve_open_trades()
    for paper trades, applied to real fills instead of daily OHLC.

    Also computes MFE/MAE (Maximum Favorable/Adverse Excursion, 2026-07-29)
    at the same time -- unlike Script 29's paper trades (daily bars, day-
    scale holds), real trades here often resolve within hours, so this
    fetches 1h intraday bars (via fetch_intraday, cheap/cached) spanning
    entry->exit and walks the actual high/low path, not daily OHLC. Same
    interpretation as Script 29's version: large MAE on winners suggests
    sl1 is cutting some short before they'd have recovered; large MFE on
    losers suggests tp1 is leaving profit on the table before reversal.
    Best-effort -- if intraday history doesn't reach back far enough (a
    long-held trade, or one from before this feature existed), mfe_pct/
    mae_pct are just left NaN; never blocks the P&L reconciliation itself.
    """
    log_df = _load_log()
    if log_df.empty:
        return log_df, []

    for col in ("exit_price", "realized_pnl", "exit_time", "mfe_pct", "mae_pct", "fees_paid"):
        if col not in log_df.columns:
            log_df[col] = np.nan
    if "closed" not in log_df.columns:
        log_df["closed"] = False
    log_df["closed"] = log_df["closed"].fillna(False).astype(bool)

    open_positions = broker.get_open_positions()
    # TP_FAILED included: that position IS live and SL-protected (see module
    # docstring) -- it just never got a take-profit leg attached. Without it
    # here, such a row is never reconciled once the real position closes and
    # its P&L silently vanishes from the log forever.
    pending_mask = ((log_df["mode"] == "LIVE") & log_df["status"].isin(["PLACED", "SL_ONLY", "TP_FAILED"])
                     & (~log_df["closed"]))

    newly_closed = []
    for idx in log_df[pending_mask].index:
        row = log_df.loc[idx]
        coin = row["coin"]
        if coin in open_positions:
            continue   # still open -- nothing to reconcile yet

        # tz="UTC" LOCALIZES the naive-but-UTC "timestamp" field (attaches UTC
        # tzinfo to the existing wall-clock value, does not shift it) so
        # .timestamp() computes the correct epoch regardless of this
        # machine's own system timezone -- see _utc_now_naive()'s docstring
        # for the naive-local-vs-naive-UTC bug this replaces.
        entry_ts_ms = int(pd.Timestamp(row["timestamp"], tz="UTC").timestamp() * 1000)
        try:
            fills = broker.get_fills_since(coin, entry_ts_ms)
        except Exception:
            continue   # transient API issue -- retry next run
        closes = _close_fills_for_this_trade(fills)
        if not closes:
            continue   # exchange hasn't reported the closing fill(s) yet -- retry next run

        total_pnl = sum(float(f["closedPnl"]) for f in closes)
        total_sz  = sum(float(f["sz"]) for f in closes)
        exit_px   = (sum(float(f["px"]) * float(f["sz"]) for f in closes) / total_sz
                     if total_sz else None)
        exit_time = pd.Timestamp(max(f["time"] for f in closes), unit="ms").isoformat()

        log_df.loc[idx, "exit_price"]   = exit_px
        log_df.loc[idx, "realized_pnl"] = total_pnl
        log_df.loc[idx, "fees_paid"]    = _fees_for_this_trade(fills, closes)
        log_df.loc[idx, "exit_time"]    = exit_time
        log_df.loc[idx, "closed"]       = True

        # Safety net (2026-10-06, live kBONK): a still-RESTING tranche-2 add on a
        # position that just went flat is an orphan entry order -- NOT reduce-only,
        # so if it fills it opens a fresh position with no tracked stop. Normally
        # reconcile_tranches() cancels it, but it only watches SL_ONLY rows, and
        # re-protection had flipped kBONK's row to PLACED.
        t2_oid = row.get("tranche2_oid")
        if row.get("tranche2_status") == "RESTING" and pd.notna(t2_oid):
            _cancel_superseded_order(broker, coin, t2_oid, "orphaned tranche-2 add, position closed")
            log_df.loc[idx, "tranche2_status"] = "CANCELLED"

        try:
            intraday = fetch_intraday(f"{coin}/USDC:USDC", interval="1h", limit=720)
            if intraday is not None and len(intraday):
                entry_ts = pd.Timestamp(row["timestamp"])
                exit_ts = pd.Timestamp(exit_time)
                window = intraday[(intraday.index >= entry_ts) & (intraday.index <= exit_ts)]
                if len(window):
                    entry_price = float(row["entry_price"])
                    if row["direction"] == "LONG":
                        mfe_pct = (float(window["high"].max()) - entry_price) / entry_price
                        mae_pct = (entry_price - float(window["low"].min())) / entry_price
                    else:
                        mfe_pct = (entry_price - float(window["low"].min())) / entry_price
                        mae_pct = (float(window["high"].max()) - entry_price) / entry_price
                    log_df.loc[idx, "mfe_pct"] = mfe_pct
                    log_df.loc[idx, "mae_pct"] = mae_pct
        except Exception:
            pass   # best-effort -- MFE/MAE unavailable must never block P&L reconciliation itself

        fees = log_df.loc[idx, "fees_paid"]
        newly_closed.append({"ticker": row["ticker"], "coin": coin, "exit_px": exit_px,
                             "pnl": total_pnl - (float(fees) if pd.notna(fees) else 0.0)})   # net of fees

    _backfill_fees(broker, log_df)
    _save_log(log_df)
    return log_df, newly_closed


def _backfill_fees(broker, log_df):
    """fees_paid for clean-epoch rows closed before that column existed --
    FEE_BACKFILL_ROWS_PER_CYCLE per call, newest first. A row whose close
    fills can't be found stays NaN (counted gross) and is retried next cycle."""
    try:
        ts = pd.to_datetime(log_df["timestamp"], format="mixed", errors="coerce")
        todo = log_df[(log_df["mode"] == "LIVE") & log_df["closed"].fillna(False).astype(bool)
                      & log_df["realized_pnl"].notna() & log_df["fees_paid"].isna()
                      & (ts >= pd.Timestamp(CLEAN_DATA_START))]
    except Exception:
        return
    todo = [i for i in todo.index[::-1] if (todo.at[i, "timestamp"], todo.at[i, "coin"]) not in _FEE_BACKFILL_TRIED]
    for idx in todo[:FEE_BACKFILL_ROWS_PER_CYCLE]:
        _FEE_BACKFILL_TRIED.add((log_df.at[idx, "timestamp"], log_df.at[idx, "coin"]))   # once per process
        try:
            row = log_df.loc[idx]
            entry_ts_ms = int(pd.Timestamp(row["timestamp"], tz="UTC").timestamp() * 1000)
            fills = broker.get_fills_since(row["coin"], entry_ts_ms)
            closes = _close_fills_for_this_trade(fills)
            # Only trust the match if it reproduces the logged P&L -- a fills
            # window truncated by the API would otherwise pin a LATER trade's fees.
            if not closes or abs(sum(float(f["closedPnl"]) for f in closes) - float(row["realized_pnl"])) > 0.01:
                continue
            log_df.loc[idx, "fees_paid"] = _fees_for_this_trade(fills, closes)
        except Exception:
            continue   # best-effort -- the gross figure is still there; retried next cycle


def reconcile_pending_entries(broker, open_positions=None, resting_coins=None, live=True):
    """
    live=False (2026-07-29): makes "dry run" actually mean dry run. Before
    this, --live only gated NEW entry placement -- every reconcile/manage
    function still wrote real orders (TP attach, stale-entry cancel here)
    for any REAL position/order already on the account, regardless of the
    flag. Confirmed this caused a real, unintended position close during a
    supposedly-inert timing test. When live=False, every broker WRITE call
    below is skipped and replaced with a print describing what WOULD have
    happened -- read-only calls (get_open_positions, get_open_orders) still
    run, so the printed preview is accurate, just never executed.

    A PENDING row means a GTC entry+SL bracket (see
    hyperliquid_broker.bracket_entry) was submitted but hadn't filled as
    of that run -- the SL is already safely tied to the position the
    instant it fills (atomic with the entry), but TP1/TP2 are placed
    separately and can only be submitted once a real position exists to
    reduce. This checks what's happened since:
      - filled (coin now in open_positions) -> attach TP1/TP2 now, using
        the sizes saved at submission time. SL is already active either
        way; this only affects whether a profit target is also set.
        EXCEPTION: a row still watching for a tranche-2 add (tranche2_status
        == "RESTING") transitions to SL_ONLY instead -- see
        reconcile_tranches(), which owns TP attachment for those rows once
        tranche 2's fate is known.
      - still resting (an open order exists for that coin, no position
        yet) -> leave as PENDING, check again next cycle.
      - neither (no position, no resting order) -> the GTC bracket was
        cancelled/expired without filling -- mark EXPIRED and stop
        tracking it.

    `open_positions`/`resting_coins` accept the caller's already-fetched
    snapshot (run_once() fetches both moments earlier every cycle) to avoid
    two redundant Hyperliquid round-trips; only fetched here if not given
    (e.g. when called standalone).
    """
    log_df = _load_log()
    if log_df.empty:
        return log_df, []

    if "closed" not in log_df.columns:
        log_df["closed"] = False
    log_df["closed"] = log_df["closed"].fillna(False).astype(bool)

    pending_mask = (log_df["mode"] == "LIVE") & (log_df["status"] == "PENDING")
    if not pending_mask.any():
        return log_df, []

    if open_positions is None:
        open_positions = broker.get_open_positions()
    if resting_coins is None:
        try:
            resting_coins = {o.get("coin") for o in broker.get_open_orders()}
        except Exception:
            resting_coins = set()   # transient API issue -- treat conservatively as "unknown", re-check next cycle

    newly_filled = []
    for idx in log_df[pending_mask].index:
        row = log_df.loc[idx]
        coin = row["coin"]
        is_buy = row["direction"] == "LONG"
        strategy = row.get("strategy")
        strategy = "meanrevert" if pd.isna(strategy) else strategy

        if coin in open_positions:
            # A row still contingently watching for tranche 2 (see
            # reconcile_tranches()) skips TP attachment here -- attaching a
            # partial TP now would just need replacing again if tranche 2
            # goes on to fill. SL is already active either way (atomic with
            # tranche 1's entry), so this only defers the profit target, not
            # protection. Strategy-agnostic check (tranche2_status, not
            # `strategy`) -- fires for meanrevert AND momentum rows alike
            # since 2026-09-14 (momentum can now use tranches too, see
            # _process_momentum_ticker's own tranche block).
            #
            # 2026-10-20 change (real finding): "only defers the profit target"
            # cost real money -- STRK 10/13 ran 6% through BOTH TP levels with no
            # TP order on the book, then tranche 2 filled near the top and the
            # SL fired (-$14 instead of ~+$16). Tranche 1's own TPs are now
            # attached immediately; reconcile_tranches() replaces them with
            # full-size legs if tranche 2 fills, and cancels the add if a TP
            # takes profit first. Status stays SL_ONLY so reconcile still owns it.
            if row.get("tranche2_status") == "RESTING":
                log_df.loc[idx, "status"] = "SL_ONLY"
                if not live:
                    print(f"  [DRY RUN] {row['ticker']} ({coin}): tranche 1 filled -- would attach "
                          f"tranche-1 TP now (tranche 2 still resting), no order sent.")
                    continue
                try:
                    tp1_oid, tp2_oid = _attach_tranche1_tps(broker, coin, is_buy, row)
                    log_df.loc[idx, "tp1_oid"] = tp1_oid
                    log_df.loc[idx, "tp2_oid"] = tp2_oid
                    log_df.loc[idx, "detail"] = "tranche 1 filled, SL + tranche-1 TP active; watching for tranche 2"
                except Exception as e:
                    log_df.loc[idx, "detail"] = (f"tranche 1 filled, SL active; tranche-1 TP attach failed "
                                                  f"({e}) -- retried when tranche 2 resolves")
                    send_alert(f"{row['ticker']} ({coin}): tranche 1 filled, SL live, but its TP failed to "
                               f"attach: {e}")
                newly_filled.append({"ticker": row["ticker"], "coin": coin})
                continue

            def _place_tp_leg(sz, px):
                resp = broker.take_profit(coin, not is_buy, sz, px)
                errors = _order_errors(resp)
                if errors:
                    raise RuntimeError("; ".join(errors))
                return resp

            if not live:
                print(f"  [DRY RUN] {row['ticker']} ({coin}): bracket filled -- would attach "
                      f"TP now, no order sent.")
                continue

            two_leg_momentum = (strategy == "momentum" and pd.notna(row.get("tp2_sz"))
                                and float(row["tp2_sz"]) > 0 and pd.notna(row.get("tp2")))
            if strategy == "news" or (strategy == "momentum" and not two_leg_momentum):
                # 2026-10-06: momentum rows carrying a two-leg ladder (tp2_sz > 0,
                # see MOMENTUM_TP_QUANTILES) take the TP1/TP2 branch below instead.
                # Momentum/news: one TP leg at the full size (Script 27 and
                # the news scan each produce one target, not two) -- stored
                # in tp1_oid like meanrevert's first leg, so manage_open_
                # positions()'s existing tp1/tp2 cancel-on-ratchet loop needs
                # no separate branch for either. BUG FIXED 2026-09-14 (found
                # wiring the news strategy in, before it was ever live): this
                # branch used to check strategy == "momentum" only -- a
                # filled NEWS row would have fallen into the else branch
                # below expecting tp1_sz/tp2_sz columns news rows don't have,
                # defaulting both to 0.0 and placing a $0 TP order (SL live,
                # but effectively no take-profit at all).
                sz = float(row["size"])
                try:
                    tp1_resp = _retry(lambda: _place_tp_leg(sz, float(row["tp1"])))
                    tp1_oids = _order_oids(tp1_resp)
                    log_df.loc[idx, "tp1_oid"] = tp1_oids[0] if tp1_oids else None
                    log_df.loc[idx, "status"] = "PLACED"
                    log_df.loc[idx, "detail"] = "bracket filled, TP attached"
                except Exception as e:
                    log_df.loc[idx, "status"] = "TP_FAILED"
                    log_df.loc[idx, "detail"] = f"bracket filled (SL already active), TP failed after retries: {e}"
                    send_alert(f"{row['ticker']} ({coin}) [{strategy}]: bracket filled and SL is "
                               f"live, but TP FAILED to attach after retries: {e}")
            else:
                tp1_sz = float(row["tp1_sz"]) if pd.notna(row.get("tp1_sz")) else 0.0
                tp2_sz = float(row["tp2_sz"]) if pd.notna(row.get("tp2_sz")) else 0.0
                try:
                    tp1_resp = _retry(lambda: _place_tp_leg(tp1_sz, float(row["tp1"])))
                    tp2_resp = _retry(lambda: _place_tp_leg(tp2_sz, float(row["tp2"])))
                    tp1_oids, tp2_oids = _order_oids(tp1_resp), _order_oids(tp2_resp)
                    log_df.loc[idx, "tp1_oid"] = tp1_oids[0] if tp1_oids else None
                    log_df.loc[idx, "tp2_oid"] = tp2_oids[0] if tp2_oids else None
                    log_df.loc[idx, "status"] = "PLACED"
                    log_df.loc[idx, "detail"] = "bracket filled, TP1/TP2 attached"
                except Exception as e:
                    log_df.loc[idx, "status"] = "TP_FAILED"
                    log_df.loc[idx, "detail"] = f"bracket filled (SL already active), TP failed after retries: {e}"
                    send_alert(f"{row['ticker']} ({coin}): bracket filled and SL is live, but "
                               f"TP1/TP2 FAILED to attach after retries: {e}")
            newly_filled.append({"ticker": row["ticker"], "coin": coin})
        elif coin in resting_coins:
            # Momentum/news actively cancel a still-unfilled entry once it's
            # old enough that the setup has likely faded -- unlike
            # meanrevert's GTC brackets, which rest indefinitely (a
            # daily-bar setup doesn't go stale in under an hour the way a
            # 15m breakout or a headline-driven move does). Each strategy
            # uses its own tuned threshold (news is tighter -- a headline
            # that hasn't filled in 30min has likely already moved on).
            stale_threshold_min = {"momentum": MOMENTUM_STALE_ENTRY_MINUTES,
                                   "news": NEWS_STALE_ENTRY_MINUTES}.get(strategy)
            if stale_threshold_min is not None:
                age_min = (_utc_now_naive() - pd.Timestamp(row["timestamp"]).to_pydatetime()).total_seconds() / 60.0
                if age_min >= stale_threshold_min:
                    if not live:
                        print(f"  [DRY RUN] {row['ticker']} ({coin}): stale unfilled entry "
                              f"({age_min:.0f}min) -- would cancel now, no order sent.")
                        continue
                    try:
                        # Only this entry's own orders (2026-11-06 audit): this
                        # cancelled EVERY order on the coin, including any order
                        # the user placed there by hand. The row has no entry
                        # oid, so the entry is matched by placement time -- it
                        # went in with this row's timestamp (naive UTC).
                        row_ms = pd.Timestamp(row["timestamp"]).value / 1e6
                        own = {int(float(x)) for x in (row.get("sl_oid"), row.get("tranche2_oid")) if pd.notna(x)}
                        for o in broker.get_open_orders():
                            if o.get("coin") != coin:
                                continue
                            placed = o.get("timestamp")
                            if (int(o["oid"]) in own or placed is None
                                    or abs(float(placed) - row_ms) <= STALE_ENTRY_OWN_ORDER_WINDOW_MS):
                                broker.cancel_order(coin, int(o["oid"]))
                            else:
                                print(f"  {coin}: leaving order {o['oid']} alone -- not part of this stale entry.")
                        log_df.loc[idx, "status"] = "EXPIRED"
                        log_df.loc[idx, "detail"] = f"cancelled unfilled after {age_min:.0f}min -- setup likely stale"
                    except Exception as e:
                        log_df.loc[idx, "detail"] = f"stale ({age_min:.0f}min), cancel attempt failed: {e}"
            continue   # still resting, not filled yet -- check again next cycle
        else:
            log_df.loc[idx, "status"] = "EXPIRED"
            log_df.loc[idx, "detail"] = "GTC bracket no longer resting and no position -- cancelled/expired without filling"

    _save_log(log_df)
    return log_df, newly_filled


def reconcile_tranches(broker, open_positions=None, open_orders=None, live=True):
    """
    live=False (2026-07-29): same contract as reconcile_pending_entries()'s
    own live param -- every broker WRITE below (cancel/SL/TP) is skipped
    and replaced with a preview print when False.

    Resolves rows still watching for a tranche-2 add (status SL_ONLY,
    tranche2_status RESTING -- see reconcile_pending_entries(), which routes
    them here instead of attaching TP immediately). Checked against the
    coin's CURRENT position size (not just whether it's open) and whether
    tranche2_oid is still resting:

      - position gone entirely -> the original SL fired before tranche 2
        ever filled. Cancel tranche 2's now-stale resting order -- it must
        never be allowed to fill later into a fresh, unprotected position,
        which is exactly the gap that made the CHIP incident possible.
        reconcile_live_orders() computes the realized P&L for the close
        itself (its own SL_ONLY handling, unchanged); this function only
        cleans up tranche 2.
      - position size roughly doubled -> tranche 2 filled too. Finalize:
        place a NEW reduce-only SL for the full size BEFORE cancelling the
        old one (never a window with zero protection -- a brief overlap of
        two SLs is harmless, both reduce-only), at a price computed so
        TOTAL dollar risk across both tranches still equals exactly what
        one normal single-entry trade risks (`final_stop = avg_price +
        (original_sl1 - original_entry)` -- same absolute risk-per-share as
        the original plan, just re-centered on the real average fill this
        is the bounded-averaging property). TP1/TP2 recomputed at the same
        absolute reward distance from the new average (preserves the
        original R:R), attached, split evenly across the full size.
      - position size unchanged AND tranche2_oid no longer resting ->
        tranche 2 expired/was cancelled without filling. Attach TP1/TP2 for
        the tranche-1-only size against the ORIGINAL entry (only one
        tranche ever filled, nothing to recompute).
      - position size unchanged AND tranche2_oid still resting -> still
        waiting, no action.

    Known, accepted limitation: if price gaps directly past tranche 1's
    entry straight to tranche 2's trigger, tranche 2 could fill first --
    rare (needs a gap spanning tranche 1's whole price band) and not worth
    a dedicated branch in this first version.

    If the finalize sequence (new SL + new TP legs) fails partway, `status`
    is deliberately left as SL_ONLY (not PLACED) so the entire sequence is
    retried next cycle -- worst case that produces a redundant extra SL/TP
    order (harmless, reduce-only) rather than ever leaving the doubled
    position under-protected.
    """
    log_df = _load_log()
    if log_df.empty:
        return log_df, []

    mask = ((log_df["mode"] == "LIVE") & (log_df["status"] == "SL_ONLY")
            & (log_df.get("tranche2_status") == "RESTING"))
    if not mask.any():
        return log_df, []

    if open_positions is None:
        open_positions = broker.get_open_positions()
    if open_orders is None:
        try:
            open_orders = broker.get_open_orders()
        except Exception:
            open_orders = []
    resting_oids = {o.get("oid") for o in open_orders}

    finalized = []
    for idx in log_df[mask].index:
        row = log_df.loc[idx]
        coin = row["coin"]
        is_buy = row["direction"] == "LONG"
        tranche_sz = float(row["size"])
        tranche2_oid = row.get("tranche2_oid")

        if coin not in open_positions:
            # Original SL fired before tranche 2 filled -- drop the now-stale
            # add order so it can never fill later into an unprotected position.
            if not live:
                print(f"  [DRY RUN] {row['ticker']} ({coin}): original SL fired before tranche 2 "
                      f"filled -- would cancel the stale add order now, no order sent.")
                continue
            if pd.notna(tranche2_oid):
                _cancel_superseded_order(broker, coin, tranche2_oid, "stale tranche-2 add, original SL fired")
            for tp_col in ("tp1_oid", "tp2_oid"):   # tranche-1 TPs (2026-10-20), reduce-only leftovers
                _cancel_superseded_order(broker, coin, row.get(tp_col), "tranche-1 TP, position already flat")
            log_df.loc[idx, "tranche2_status"] = "CANCELLED"
            # Keep a force-close reason (2026-10-30: every squeeze-guard close of
            # a two-tranche entry -- W x3, JUP x2 -- was relabeled "SL fired" here,
            # hiding which rule actually ended the trade).
            prior = str(log_df.loc[idx, "detail"]) if pd.notna(log_df.loc[idx, "detail"]) else ""
            log_df.loc[idx, "detail"] = (f"{prior}; tranche-2 add cancelled" if prior.startswith("force-closed")
                                         else "original SL fired before tranche 2 filled; add order cancelled")
            continue

        current_sz = abs(open_positions[coin]["szi"])

        if current_sz < tranche_sz * 0.99:
            # A tranche-1 TP took profit while tranche 2 was still resting
            # (only possible since 2026-10-20, when those TPs started being
            # attached immediately). Don't average into a trade that's already
            # paying out: cancel the add; the remaining TP leg + SL stay as-is.
            if not live:
                print(f"  [DRY RUN] {row['ticker']} ({coin}): tranche-1 TP filled before tranche 2 -- "
                      f"would cancel the add now, no order sent.")
                continue
            if pd.notna(tranche2_oid):
                _cancel_superseded_order(broker, coin, tranche2_oid, "tranche-2 add, tranche-1 TP already hit")
            log_df.loc[idx, "status"] = "PLACED"
            log_df.loc[idx, "tranche2_status"] = "CANCELLED"
            log_df.loc[idx, "detail"] = "tranche-1 TP hit before tranche 2 filled; add order cancelled"
            continue

        # The position growing is only OUR tranche 2 if our tranche-2 order is
        # actually gone from the book (2026-10-06, live ETH: a 1.38 manual web-UI
        # add while the bot's 0.05 tranche-2 order was still resting was taken as
        # "tranche 2 filled" -- avg entry recomputed from the trigger price, stop
        # and TPs resized/re-priced around size the bot never placed).
        resting_int = {int(o) for o in resting_oids if o is not None}
        t2_still_resting = pd.notna(tranche2_oid) and int(float(tranche2_oid)) in resting_int
        if current_sz > tranche_sz * 1.5 and t2_still_resting:
            note = "position grew but this bot's tranche-2 order is still resting -- extra size is NOT the bot's"
            if row.get("detail") != note:
                print(f"  !! {row['ticker']} ({coin}): {note} (position {current_sz} vs tranche {tranche_sz}).")
                send_alert(f"{row['ticker']} ({coin}): {note}. Not finalizing tranche 2.")
                log_df.loc[idx, "detail"] = note
            continue

        if current_sz > tranche_sz * 1.5:
            if not live:
                print(f"  [DRY RUN] {row['ticker']} ({coin}): tranche 2 filled -- would finalize "
                      f"(replace SL, attach TP1/TP2 for the combined size) now, no order sent.")
                continue
            # Tranche 2 filled too (position roughly doubled) -- finalize.
            entry_orig = float(row["entry_price"])
            sl1_orig = float(row["sl1"])
            tp1_orig = float(row["tp1"])
            tp2_orig = float(row["tp2"])
            trigger_px = float(row["tranche2_trigger_px"])
            # The exchange's own average entry (2026-10-28) -- (entry + trigger)/2
            # assumed equal tranche sizes AND a fill exactly at the trigger; a
            # stop-market add slips, so stops/TPs were anchored to a price the
            # position never actually had. Midpoint kept only as a fallback.
            exch_avg = open_positions[coin].get("entry_px")
            avg_price = float(exch_avg) if exch_avg else (entry_orig + trigger_px) / 2
            final_stop = avg_price + (sl1_orig - entry_orig)

            # 2026-10-01, real finding: preserving the ORIGINAL absolute dollar-
            # risk-per-share exactly (the line above) can push the BLENDED
            # stop's % distance from avg_price past MOMENTUM_MAX_STOP_PCT/
            # MEANREVERT_MAX_STOP_PCT even though tranche 1's own entry
            # comfortably cleared it at the time -- tranche 2 filling at a
            # MORE favorable price than tranche 1 moves avg_price closer to
            # the stop side, so the SAME absolute distance now reads as a
            # LARGER % of the new, closer average. Confirmed live:
            # ICP/ASTER/STX (momentum) all passed _apply_momentum_max_stop_
            # veto() at tranche-1 entry, then finalized at 5.3%/5.6%/6.1%
            # blended stops -- exactly the wide-stop pattern that veto
            # exists to prevent, just reached through a path it never sees
            # (tranche 2 is a FILL on an already-accepted position, not a
            # new candidate -- there's nothing left to veto, only where to
            # finally place the stop). Clamp instead of vetoing: never
            # place a final stop wider than the same cap a fresh entry has
            # to clear, accepting LESS than the original single-entry
            # dollar risk rather than preserving it exactly at the cost of
            # an already-proven-bad stop distance. Each strategy uses its
            # OWN cap (different SL formulas, different data-supported
            # breakpoints -- see each constant's own comment), and within
            # momentum, daily_breakout/major_breakout get their own wider,
            # formula-matched ceiling (MOMENTUM_STOP_CAP_BY_SIGNAL_TYPE),
            # same split _apply_momentum_max_stop_veto() uses at entry --
            # this is in fact the SAME real finding that motivated that
            # split: daily_breakout's own -$62.04/39-trade damage sat
            # almost entirely ABOVE 5%, a ceiling its own entry formula
            # should never produce on its own -- i.e. largely THIS exact
            # tranche-2 blending effect, just capped at the wrong ceiling.
            # momentum's cascade_continuation is exempt, same as its entry
            # veto (though it doesn't use tranche-2 averaging in practice).
            signal_type = row.get("signal_type")
            if row.get("strategy") == "momentum":
                strategy_cap = MOMENTUM_STOP_CAP_BY_SIGNAL_TYPE.get(signal_type, MOMENTUM_MAX_STOP_PCT)
            elif row.get("strategy") == "meanrevert":
                strategy_cap = MEANREVERT_MAX_STOP_PCT
            else:
                strategy_cap = None
            if strategy_cap is not None and signal_type != "cascade_continuation":
                max_dist = avg_price * strategy_cap
                if abs(final_stop - avg_price) > max_dist:
                    final_stop = avg_price - max_dist if is_buy else avg_price + max_dist

            new_tp1 = avg_price + (tp1_orig - entry_orig)
            new_tp2 = avg_price + (tp2_orig - entry_orig)

            try:
                new_sl_resp = _retry(lambda: broker.stop_loss(coin, not is_buy, current_sz, final_stop))
                # A rejection comes back as a normal response, not an exception
                # (2026-11-06 audit) -- without this the old stop was cancelled
                # with no new one resting, leaving the doubled position naked.
                sl_errors = _order_errors(new_sl_resp)
                if sl_errors:
                    raise RuntimeError("new full-size SL rejected: " + "; ".join(sl_errors))
                if pd.notna(row.get("sl_oid")):
                    _cancel_superseded_order(broker, coin, row["sl_oid"], "tranche-2 finalize, SL widened")
                # Track the new stop (2026-10-29: sl_oid kept pointing at the
                # cancelled tranche-1 stop, same as the partial-fill branch below).
                new_sl_oids = _order_oids(new_sl_resp)
                if new_sl_oids:
                    log_df.loc[idx, "sl_oid"] = new_sl_oids[0]
                tp1_sz = broker.round_size(coin, current_sz / 2)
                tp2_sz = round(current_sz - tp1_sz, 10)
                tp1_resp = _retry(lambda: broker.take_profit(coin, not is_buy, tp1_sz, new_tp1))
                tp2_resp = _retry(lambda: broker.take_profit(coin, not is_buy, tp2_sz, new_tp2))
                tp1_oids, tp2_oids = _order_oids(tp1_resp), _order_oids(tp2_resp)
                # New full-size legs are live -- now drop tranche 1's own TPs
                # (2026-10-20) so the book never holds both sets.
                for tp_col in ("tp1_oid", "tp2_oid"):
                    _cancel_superseded_order(broker, coin, row.get(tp_col), "tranche-1 TP, tranche-2 finalize")
                log_df.loc[idx, "status"] = "PLACED"
                log_df.loc[idx, "tranche2_status"] = "FILLED"
                log_df.loc[idx, "size"] = current_sz
                log_df.loc[idx, "sl1"] = final_stop
                log_df.loc[idx, "tp1"] = new_tp1
                log_df.loc[idx, "tp2"] = new_tp2
                log_df.loc[idx, "tp1_sz"] = tp1_sz
                log_df.loc[idx, "tp2_sz"] = tp2_sz
                log_df.loc[idx, "tp1_oid"] = tp1_oids[0] if tp1_oids else None
                log_df.loc[idx, "tp2_oid"] = tp2_oids[0] if tp2_oids else None
                log_df.loc[idx, "detail"] = (f"tranche 2 filled -- avg entry {avg_price:.6g}, "
                                              f"final stop {final_stop:.6g} (same total risk as a single-entry trade)")
                finalized.append({"ticker": row["ticker"], "coin": coin, "avg_price": avg_price})
            except Exception as e:
                log_df.loc[idx, "detail"] = f"tranche 2 filled, finalize failed, retrying next cycle: {e}"
            continue

        if tranche_sz < current_sz <= tranche_sz * 1.5:
            # Partial fill of tranche 2's GTC limit order (2026-07-28 fix):
            # neither the full-fill branch above (needs >1.5x tranche_sz) nor
            # the expired/cancelled branch below (needs tranche2_oid gone)
            # ever fired for this case -- current_sz sits strictly between
            # tranche_sz and 1.5x it, typically with tranche2_oid STILL
            # resting. The live SL, submitted atomically with tranche 1, only
            # ever covers the original tranche_sz -- if it fires as-is, only
            # tranche_sz worth closes, leaving the partial add with zero live
            # protection. Widen the SL to cover the CURRENT size at the SAME
            # sl1_orig price -- valid and safe as an interim stop (trigger_px
            # sits strictly between entry and sl1_orig by construction, so
            # sl1_orig hasn't been invalidated by the worse fill price) --
            # tranche2_oid stays resting so the remainder can still fill;
            # once size crosses the 1.5x threshold the branch above finalizes
            # with the properly re-centered stop. Only re-widens once size
            # has actually grown since the last widening, so an unchanged
            # partial fill doesn't resubmit an identical SL every cycle.
            last_protected = row.get("tranche_partial_protected_sz")
            last_protected = float(last_protected) if pd.notna(last_protected) else tranche_sz
            if current_sz > last_protected:
                if not live:
                    print(f"  [DRY RUN] {row['ticker']} ({coin}): tranche 2 partially filled "
                          f"({current_sz:.6g}) -- would widen SL to cover full current size now, "
                          f"no order sent.")
                    continue
                sl1_orig = float(row["sl1"])
                try:
                    new_sl_resp = _retry(lambda: broker.stop_loss(coin, not is_buy, current_sz, sl1_orig))
                    sl_errors = _order_errors(new_sl_resp)   # see the finalize branch above
                    if sl_errors:
                        raise RuntimeError("widened SL rejected: " + "; ".join(sl_errors))
                    if pd.notna(row.get("sl_oid")):
                        _cancel_superseded_order(broker, coin, row["sl_oid"], "tranche-2 partial fill, SL widened")
                    new_sl_oids = _order_oids(new_sl_resp)
                    if new_sl_oids:
                        log_df.loc[idx, "sl_oid"] = new_sl_oids[0]
                    log_df.loc[idx, "tranche_partial_protected_sz"] = current_sz
                    log_df.loc[idx, "detail"] = (f"tranche 2 partially filled ({current_sz:.6g} of up to "
                                                  f"{tranche_sz * 2:.6g}) -- SL widened to cover full current size")
                except Exception as e:
                    log_df.loc[idx, "detail"] = f"tranche 2 partial fill detected, SL widen failed, retrying next cycle: {e}"
            continue

        if pd.notna(tranche2_oid) and int(tranche2_oid) not in resting_oids:
            # Tranche 2 expired/was cancelled without filling -- only tranche
            # 1 ever filled, attach TP against the ORIGINAL entry (nothing to
            # recompute).
            if not live:
                print(f"  [DRY RUN] {row['ticker']} ({coin}): tranche 2 never filled -- would "
                      f"attach TP for tranche 1 only now, no order sent.")
                continue
            if pd.notna(row.get("tp1_oid")) or pd.notna(row.get("tp2_oid")):
                # Tranche-1 TPs already went on at fill time (2026-10-20) --
                # they're exactly the legs this branch would place.
                log_df.loc[idx, "status"] = "PLACED"
                log_df.loc[idx, "tranche2_status"] = "CANCELLED"
                log_df.loc[idx, "detail"] = "tranche 2 never filled (expired/cancelled); tranche-1 TP already attached"
                continue
            try:
                tp1_oid, tp2_oid = _attach_tranche1_tps(broker, coin, is_buy, row)
                log_df.loc[idx, "tp1_oid"] = tp1_oid
                log_df.loc[idx, "tp2_oid"] = tp2_oid
                log_df.loc[idx, "status"] = "PLACED"
                log_df.loc[idx, "tranche2_status"] = "CANCELLED"
                log_df.loc[idx, "detail"] = "tranche 2 never filled (expired/cancelled); TP attached for tranche 1 only"
            except Exception as e:
                log_df.loc[idx, "status"] = "TP_FAILED"
                log_df.loc[idx, "tranche2_status"] = "CANCELLED"
                log_df.loc[idx, "detail"] = f"tranche 2 never filled; TP attach failed after retries: {e}"
        elif pd.isna(row.get("tp1_oid")) and pd.isna(row.get("tp2_oid")):
            # Still waiting, but tranche 1 has no TP on the book (its fill-time
            # attach failed, or it filled before 2026-10-20) -- attach now.
            if not live:
                continue
            try:
                tp1_oid, tp2_oid = _attach_tranche1_tps(broker, coin, is_buy, row)
                log_df.loc[idx, "tp1_oid"] = tp1_oid
                log_df.loc[idx, "tp2_oid"] = tp2_oid
                log_df.loc[idx, "detail"] = "tranche 1 filled, SL + tranche-1 TP active; watching for tranche 2"
            except Exception as e:
                log_df.loc[idx, "detail"] = f"tranche 1 filled, SL active; tranche-1 TP attach failed ({e}), retrying"
        # else: tranche 2 still resting, size unchanged, TP on -- still waiting, no action.

    _save_log(log_df)
    return log_df, finalized


def _finalize_forced_close(log_df, idx, broker, coin, reason=None):
    """
    BUG FIX (2026-09-13, found via a duplicated "ADA closed -- exit~$0.21
    pnl=$-0.49" line printed twice in one live run): every force-close
    branch in manage_open_positions() below (news-adverse, squeeze-risk,
    structure-breach, cascade-continuation time-stop, stale-thesis
    time-stop, signal-invalidation) called broker.market_close(coin) but
    never updated that row's closed/exit_price/realized_pnl fields --
    that bookkeeping was left entirely to next cycle's
    reconcile_live_orders(). reconcile_live_orders() explicitly assumes
    "at most one logical trade per coin is ever open at a time" and has
    no bound on how far forward it looks for a coin's closing fills. If a
    NEW position on the same coin was opened and itself closed (SL/TP)
    before the next cycle ran, reconcile_live_orders() found TWO un-closed
    rows for that coin and, because its per-row fill lookup is open-ended
    (broker.get_fills_since(coin, entry_ts) with no upper bound), the
    OLDER row's lookup swept up the NEWER row's closing fill too --
    double-counting that fill's P&L into both rows (and into the "Live
    track record" win-rate/pnl stats computed from them).

    This closes that gap at the source: right after a force-close here
    actually executes, immediately try to pull the resulting fill(s) and
    mark the row closed -- so it never survives, un-closed, into a later
    cycle where a same-coin re-entry could collide with it. Mirrors
    reconcile_live_orders()'s own fill-lookup logic exactly (kept as a
    separate function rather than refactored into it -- that one is
    live/working and already runs every cycle regardless; this is a new,
    narrower call site and duplicating the ~15 lines is safer than
    threading a shared helper through both right now).

    Best-effort and silent: if the exchange hasn't reported the closing
    fill yet (a real but rare timing race immediately after
    market_close()), this simply leaves the row un-closed and
    reconcile_live_orders() catches it next cycle exactly as before --
    never raises, never blocks the force-close flow that called it.
    """
    if reason:
        # 2026-10-07: record WHY the bot force-closed -- before this, the log
        # couldn't distinguish its 7 forced-close rules (GRIFFAIN/PENDLE/ZEC
        # were force-closed minutes after entry with no way to tell which rule).
        log_df.loc[idx, "detail"] = f"force-closed: {reason}"
    try:
        row = log_df.loc[idx]
        # tz="UTC" LOCALIZES the naive-but-UTC "timestamp" field (attaches UTC
        # tzinfo to the existing wall-clock value, does not shift it) so
        # .timestamp() computes the correct epoch regardless of this
        # machine's own system timezone -- see _utc_now_naive()'s docstring
        # for the naive-local-vs-naive-UTC bug this replaces.
        entry_ts_ms = int(pd.Timestamp(row["timestamp"], tz="UTC").timestamp() * 1000)
        fills = broker.get_fills_since(coin, entry_ts_ms)
        closes = _close_fills_for_this_trade(fills)
        if not closes:
            return log_df   # not reported yet -- reconcile_live_orders() will catch it next cycle
        total_sz = sum(float(f["sz"]) for f in closes)
        for col in ("exit_price", "realized_pnl", "exit_time", "fees_paid"):
            if col not in log_df.columns:
                log_df[col] = np.nan
        log_df.loc[idx, "exit_price"] = (sum(float(f["px"]) * float(f["sz"]) for f in closes) / total_sz
                                          if total_sz else None)
        log_df.loc[idx, "realized_pnl"] = sum(float(f["closedPnl"]) for f in closes)
        log_df.loc[idx, "fees_paid"] = _fees_for_this_trade(fills, closes)
        log_df.loc[idx, "exit_time"] = pd.Timestamp(max(f["time"] for f in closes), unit="ms").isoformat()
        log_df.loc[idx, "closed"] = True
    except Exception:
        pass   # best-effort only -- next cycle's reconcile_live_orders() is the fallback
    return log_df


# Permanent per-ticker exemption from signal-invalidation closing (2026-10-02,
# explicit user request after it happened "multiple times" on KBONK) -- see
# the signal-invalidation block inside manage_open_positions() below for the
# adopted/momentum/news exemptions this joins. Real incident that prompted
# it: KBONK meanrevert SHORT reopened 16:53, tranche 2 filled 17:43, closed
# 17:44:39 (one cycle later) for +$0.75 -- essentially breakeven, so the
# "don't force-close a winner" guard never kicked in -- right as the fresh
# signal disagreed. KBONK then fell another ~5-6% over the next 45 minutes,
# a move the position would have ridden had the signal-invalidation check
# not cut it first. KBONK's meanrevert read evidently flips fast enough on
# noisy daily-bar data to repeatedly exit right before, not instead of, a
# real move -- this ticker is still fully protected by its own SL/TP and
# the profit ratchet below, just no longer force-closed on a same-cycle
# signal disagreement alone. Add another ticker here if the same pattern
# shows up elsewhere -- this is deliberately a static allowlist, not a
# behavior change for every coin.
#
# DASH added same day, same request -- its own log shows the identical
# shape twice: 2026-09-29 14:34 (tranche 2 filled, closed 15:59, -$0.48)
# and 17:05 (closed 17:08, three minutes later, -$0.04) -- both exits sat
# well inside the sl1/tp1 band (55.2/70.8 around a ~61.4 avg entry), so
# neither was an SL or TP fill; both are the same proactive signal-
# invalidation close as KBONK's, just realized at a small loss instead of
# essentially breakeven.
#
# USELESS added same day, same request -- but unlike KBONK/DASH, its real
# exchange history (4 manual opens 2026-09-17, 3 manual closes 2026-09-18,
# net +$2.05) has NO corresponding row in live_orders_log.csv at all, so
# the bot never tracked that position and signal-invalidation (which only
# acts on rows it has logged) could not have been what closed it -- that
# was a fully manual trade. Added here purely as a forward-looking
# safety net in case the bot ever opens USELESS on its own.
SIGNAL_INVALIDATION_EXEMPT_TICKERS = {"KBONK", "DASH", "USELESS"}


def _tp1_filled(row, pos, open_orders):
    """True once TP1 has taken its slice: the TP1 order is no longer resting
    AND the live position has shrunk by at least half of tp1_sz from the
    logged size (`size` is the filled size, updated on tranche-2 fills).
    Both are required, so a failed open-orders fetch (empty list) alone
    can't trigger it, and neither can a position that never had a TP1."""
    tp1_oid, tp1_sz, size = row.get("tp1_oid"), row.get("tp1_sz"), row.get("size")
    if pd.isna(tp1_oid) or pd.isna(tp1_sz) or pd.isna(size) or float(tp1_sz) <= 0:
        return False
    coin = row.get("coin")
    resting = {int(o["oid"]) for o in (open_orders or [])
               if o.get("coin") == coin and o.get("oid") is not None}
    if int(float(tp1_oid)) in resting:
        return False
    return abs(float(pos["szi"])) <= float(size) - 0.5 * float(tp1_sz)


def manage_open_positions(broker, plan_direction_by_coin_by_strategy, ratchet_params_by_strategy,
                           open_positions=None, open_orders=None,
                           skip_invalidation_coins=None, live=True, allow_news_flip=False,
                           squeeze_pctile_by_coin=None, hands_off_coins=()):
    """
    hands_off_coins (2026-11-03): manual positions with a user-placed SL/TP
    (manual_trade_guard) -- the profit ratchet never moves their stop.

    squeeze_pctile_by_coin (2026-09-11): {coin: funding_fuel_pctile}, the
    SAME cross-sectional squeeze-crowding percentile generate_momentum_
    signals() already computes fresh every momentum scan to veto NEW short
    entries into an already-crowded-short funding regime (see that
    function's docstring and 27_momentum_screener.py's funding_fuel_pctile
    comment). Real gap this closes: that veto only ever protected a trade
    BEFORE entry -- nothing was watching an ALREADY-OPEN short for the
    SAME funding regime turning against it after entry (the "short
    squeeze" case, user-requested 2026-09-11). None on a meanrevert-only
    cycle or when momentum is disabled -- the check below no-ops rather
    than blocking on stale/missing data (same fail-open convention as
    every other guard in this file).

    live=False (2026-07-29): makes "dry run" mean dry run for THIS function
    too -- the one confirmed to have actually closed real positions (NEAR,
    FET) during a supposedly-inert timing test that never passed --live.
    The profit ratchet, stale-thesis close, and signal-invalidation close
    below all touch the real broker regardless of --live in the original
    design (only NEW entries were ever gated) -- each now skips its
    market_close/stop_loss/cancel_order calls and prints a preview instead
    when live=False.

    Owns two live-position management behaviors that run every cycle,
    independent of whether this run's own gates (equity floor, margin
    ceiling, further down in run_once()) currently allow NEW entries --
    both only ever act on positions already open, never add exposure:

      1. Signal invalidation: if this cycle's fresh plan for a tracked
         coin has flipped to the opposite direction or gone NO TRADE, the
         edge that justified holding the position is gone -- market-close
         it and cancel every resting order for that coin (SL, TP legs, any
         stale tranche-2 add) so a later fresh entry on the same coin never
         collides with a leftover reduce-only order from the position just
         closed. reconcile_live_orders() picks up the resulting fill and
         realized P&L on the NEXT cycle, same as any other close.

      2. Profit ratchet: for a position NOT closed by (1), once the RAW
         favorable price move crosses PROFIT_RATCHET_TRIGGER_PRICE_PCT
         (fixed 2026-09-11 -- was ROE-based, a real leverage-scaling bug,
         see module docstring), the live SL is replaced with one at
         breakeven, then ratcheted further
         as price extends favorably -- always locking in
         PROFIT_RATCHET_LOCK_FRACTION of the peak favorable move seen since
         entry. The SL only ever moves in the position's favor -- a
         pullback after a new peak still exits at the better level already
         locked in, never back toward the original entry-time stop.

    Only acts on coins with a currently-tracked LIVE log row (status
    PLACED/SL_ONLY/TP_FAILED, not closed) -- a position opened or resized
    manually outside this bot has no sl_oid on file to safely cancel/
    replace, so it's left alone rather than guessed at.

    skip_invalidation_coins: coins to exempt from signal-invalidation
    closing THIS cycle only (profit ratchet still applies to them). Meant
    for coins adopt_unprotected_positions() just adopted this same
    run_once() call -- without this, a position could get adopted/protected
    and immediately market-closed in the same cycle purely because this
    bot's own signal doesn't happen to match whatever direction it was
    opened in, with zero chance for the market to move back in its favor
    first. See 2026-07-20's ACE incident: adopted, then closed at a ~$40
    loss in the same run, and the price recovered shortly after.

    plan_direction_by_coin_by_strategy: {"meanrevert": {...}, "momentum": {...}}
    -- each tracked row is checked against ONLY the direction dict for ITS
    OWN "strategy" column (default "meanrevert" for pre-merge rows), never
    the other strategy's. This is what fixes the 2026-07-20 collision where
    running momentum and meanrevert as separate processes on the same wallet
    let meanrevert force-close a momentum-opened ADA/FARTCOIN position
    purely because meanrevert's OWN signal for that coin disagreed -- not a
    real invalidation of the strategy that actually opened the trade.
    IMPORTANT: momentum's direction dict only ever contains coins the
    screener currently flags as actionable (no explicit "flat" entry the way
    generate_plan() returns "NO TRADE" for every ticker) -- so the lookup
    below defaults a miss in the momentum dict to "NO TRADE" specifically,
    not None. Defaulting to None there would mean a faded momentum position
    can never be invalidated at all, silently reproducing 48_momentum_
    executor.py's pre-merge gap (it never had real signal-invalidation)
    instead of fixing it.

    ratchet_params_by_strategy: {"meanrevert": (trigger_price_pct, lock_fraction,
    min_step_pct), "momentum": (...)} -- each strategy ratchets on its own
    tuned thresholds (momentum's are tighter/looser than meanrevert's own
    per-profile settings, see MOMENTUM_RATCHET_* constants).
    """
    log_df = _load_log()
    if log_df.empty:
        return log_df, []

    if "peak_price" not in log_df.columns:
        log_df["peak_price"] = np.nan
    if "structure_level" not in log_df.columns:
        log_df["structure_level"] = np.nan
    if "tp1_oid" not in log_df.columns:
        log_df["tp1_oid"] = np.nan
    if "tp2_oid" not in log_df.columns:
        log_df["tp2_oid"] = np.nan
    if "closed" not in log_df.columns:
        log_df["closed"] = False
    log_df["closed"] = log_df["closed"].fillna(False).astype(bool)

    tracked_mask = ((log_df["mode"] == "LIVE")
                     & log_df["status"].isin(["PLACED", "SL_ONLY", "TP_FAILED"])
                     & (~log_df["closed"]))
    if not tracked_mask.any():
        return log_df, []

    if open_positions is None:
        open_positions = broker.get_open_positions()
    if open_orders is None:
        try:
            open_orders = broker.get_open_orders()
        except Exception:
            open_orders = []

    # At most one logical trade open per coin at a time (see module
    # docstring elsewhere) -- if duplicates ever exist, manage the most
    # recently opened only.
    candidates = log_df[tracked_mask].sort_values("timestamp")
    latest_idx_by_coin = candidates.groupby("coin").tail(1).index

    invalidated = []
    for idx in latest_idx_by_coin:
        row = log_df.loc[idx]
        coin = row["coin"]
        pos = open_positions.get(coin)
        if pos is None:
            continue   # no live position for this coin -- reconcile_live_orders() will close this row out

        # MARGIN_FLOOR_ALERT (2026-07-29): alert-only, never acts. Entry-time
        # MIN_TRADE_MARGIN_FLOOR only ever runs once, at the moment of a new
        # trade -- it can't catch a position whose margin later drops below
        # that floor from a manual leverage change (confirmed live: BNB
        # entered fine, then a manual leverage bump on Hyperliquid took it
        # from ~$9-10 margin down to $2.67). This just surfaces it -- explicit
        # user decision (2026-07-29) to alert rather than auto-act, since an
        # automatic response here (resize? close? re-leverage down?) has real
        # tradeoffs the user wants to decide per-case, not have the bot guess.
        # 2026-10-20: only when leverage actually went UP vs entry -- margin
        # also dips under the floor from ordinary price moves and the 10/9
        # halved sizing, which fired this ~440x for XPL with a false "manual
        # leverage change" message. Implied leverage = position value / margin.
        margin_used = pos.get("margin_used")
        entry_lev = pd.to_numeric(row.get("leverage"), errors="coerce")
        implied_lev = (pos.get("position_value", 0.0) / margin_used) if margin_used else None
        leverage_raised = (implied_lev is not None and pd.notna(entry_lev) and entry_lev > 0
                           and implied_lev > entry_lev * 1.2)
        if margin_used is not None and margin_used < MIN_TRADE_MARGIN_FLOOR and leverage_raised:
            print(f"  !! {row['ticker']} ({coin}): leverage raised since entry ({entry_lev:.0f}x -> "
                  f"~{implied_lev:.0f}x), margin ${margin_used:.2f} now below the "
                  f"${MIN_TRADE_MARGIN_FLOOR:.0f} floor -- alert only, no automatic action taken.")
            send_alert(f"{row['ticker']} ({coin}): leverage raised since entry ({entry_lev:.0f}x -> "
                       f"~{implied_lev:.0f}x), margin now below the ${MIN_TRADE_MARGIN_FLOOR:.0f} "
                       f"floor -- alert only, review manually.")

        strategy = row.get("strategy")
        strategy = "meanrevert" if pd.isna(strategy) else strategy
        origin = row.get("origin")
        origin = "bot_entry" if pd.isna(origin) else origin
        direction_by_coin = plan_direction_by_coin_by_strategy.get(strategy, {})
        # Momentum's signal dict has no explicit "flat" entry (unlike meanrevert's
        # "NO TRADE") -- a miss there means "not on the actionable list THIS
        # SCAN", which is now excluded from invalidation entirely below (see
        # 2026-07-22 finding), so this distinction no longer drives a close for
        # momentum -- kept only so current_direction is still a meaningful value
        # for logging/diagnostics.
        miss_default = "NO TRADE" if strategy == "momentum" else None
        current_direction = direction_by_coin.get(coin, miss_default)

        # News-driven position defense (2026-09-10, real incident: a live
        # ETHFI SHORT held straight through BitMEX founder Arthur Hayes
        # publicly buying ETHFI while none of the bot's own signals had
        # changed -- see MEMORY). Checked BEFORE stale-thesis/signal-
        # invalidation below and applies across BOTH strategies (unlike
        # those two, news risk isn't "this strategy's edge specifically").
        # origin=="adopted" gets the SAME permanent exemption as every other
        # automated force-close in this function (explicit 2026-09-10 user
        # decision) -- alert only, never auto-closed: news_feed's directional
        # read is a keyword/whale-name heuristic, not real sentiment
        # analysis, and an adopted position was opened for a reason this bot
        # doesn't know regardless.
        news_sig = news_feed.get_position_news_signal(row["ticker"], pos["side"])
        if news_sig["adverse"] and origin == "adopted":
            print(f"  !! {row['ticker']} ({coin}): ADVERSE news while holding {pos['side']} -- "
                  f"{news_sig['reason']} -- ADOPTED position, alert only, not auto-closing.")
            send_alert(f"ADVERSE NEWS on ADOPTED {row['ticker']} ({pos['side']}): {news_sig['reason']} "
                       f"-- not auto-closing (adopted positions are permanently exempt from every "
                       f"automated force-close) -- review manually.")
        elif news_sig["adverse"] and not NEWS_FORCE_CLOSE_ENABLED:
            # See NEWS_FORCE_CLOSE_ENABLED: alert only, TP/SL stay in charge.
            print(f"  !! {row['ticker']} ({coin}): adverse news while holding {pos['side']} -- "
                  f"{news_sig['reason']} -- alert only, not closing (TP/SL decide the exit).")
            send_alert(f"ADVERSE NEWS on {row['ticker']} ({pos['side']}): {news_sig['reason']} "
                       f"-- not auto-closing, TP/SL still active.")
        elif news_sig["adverse"]:
            if not live:
                print(f"  [DRY RUN] {row['ticker']} ({coin}): adverse news ({news_sig['reason']}) "
                      f"-- would close now, no order sent.")
                continue
            try:
                broker.market_close(coin)
            except Exception as e:
                print(f"  {row['ticker']} ({coin}): adverse news ({news_sig['reason']}) but CLOSE "
                      f"FAILED: {e} -- still open, retrying next cycle.")
                send_alert(f"{row['ticker']} ({coin}): adverse-news close FAILED: {e} -- still open, "
                           f"will retry next cycle. Reason: {news_sig['reason']}")
                continue
            for o in open_orders:
                if o.get("coin") != coin:
                    continue
                oid = o.get("oid")
                if oid is None:
                    continue
                try:
                    broker.cancel_order(coin, int(oid))
                except Exception:
                    pass
            log_df = _finalize_forced_close(log_df, idx, broker, coin, reason=f"adverse news: {news_sig['reason']}")
            to_direction = "LONG" if pos["side"] == "SHORT" else "SHORT"
            print(f"  {row['ticker']} ({coin}): adverse news -- {news_sig['reason']} -- position "
                  f"closed, resting orders cancelled.")
            send_alert(f"{row['ticker']} ({coin}): closed on adverse news -- {news_sig['reason']}")
            if news_sig["severity"] == "extreme" and allow_news_flip:
                flip_state = _load_pending_news_flips_state()
                flip_state[coin] = {
                    "ticker": row["ticker"], "from_side": pos["side"], "to_direction": to_direction,
                    "margin_used": pos.get("margin_used", 0.0), "leverage": float(row.get("leverage") or 1.0),
                    "strategy": strategy, "reason": news_sig["reason"],
                    # 2026-09-16: was datetime.now() -- naive LOCAL time. Fixed together
                    # with the matching read side (_execute_confirmed_news_flips' own
                    # `now = datetime.now()`, below) -- both sides used the SAME
                    # convention before this fix so the age_h delta was accidentally
                    # still correct, but silently inconsistent with every other
                    # timestamp field in this file's own log (_utc_now_naive()).
                    "created_iso": _utc_now_naive().isoformat(),
                }
                _save_pending_news_flips_state(flip_state)
                print(f"  {row['ticker']}: EXTREME/whale-driven news -- pending flip to {to_direction} "
                      f"recorded, run --confirm-news-flip {row['ticker']} --live within "
                      f"{PENDING_NEWS_FLIP_EXPIRY_HOURS:.0f}h to execute.")
                send_alert(f"{row['ticker']}: extreme whale-driven news -- consider FLIPPING to "
                           f"{to_direction}. Run --confirm-news-flip {row['ticker']} --live within "
                           f"{PENDING_NEWS_FLIP_EXPIRY_HOURS:.0f}h to execute, or ignore to let it expire.")
            elif news_sig["severity"] == "extreme":
                send_alert(f"{row['ticker']}: this looked EXTREME (named whale action) but "
                           f"--allow-news-flip is not armed -- closed only, no flip suggested.")
            invalidated.append({"ticker": row["ticker"], "coin": coin,
                                 "from_side": pos["side"], "to_direction": "NEWS_ADVERSE_CLOSE"})
            continue   # nothing left to ratchet -- it's flat now

        # Short-squeeze defense (2026-09-11, user-requested: "so we don't
        # suffer through a short squeeze") -- see squeeze_pctile_by_coin's
        # param comment above for the gap this closes. Only fires for an
        # OPEN SHORT, using the exact same real funding-percentile data and
        # threshold (_r27.SQUEEZE_CROWDING_VETO_PCTILE) that already vetoes
        # a FRESH short from entering this same crowded regime -- this is
        # that same signal, checked again post-entry.
        #
        # origin=="adopted" gets the SAME permanent exemption as every other
        # automated force-close here (alert only, per the standing rule --
        # see the news-adverse block above). A position already in PROFIT
        # is never force-closed here either, mirroring signal-invalidation's
        # own "don't force-close a winner" rule just below -- the profit
        # ratchet is what should end a winner, not this. This only acts on
        # a short that's flat-or-losing AND sitting in a funding regime
        # that's already in the most-crowded-short tail of today's universe
        # -- exactly the setup that runs the position over, not merely
        # "funding is a bit negative."
        squeeze_pctile = (squeeze_pctile_by_coin or {}).get(coin)
        funding_squeeze = (pos["side"] == "SHORT" and squeeze_pctile is not None
                           and squeeze_pctile >= _r27.SQUEEZE_CROWDING_VETO_PCTILE)
        # Price-action squeeze (2026-11-21, user: "the squeeze should also be for
        # live action"): a qualifying 1h up-spike (entry_guards.check_spike_squeeze)
        # in the last 2h. Only checked for a short that is flat-or-losing -- the
        # branch below never closes a winner anyway -- so the candle fetch is rare.
        price_squeeze_reason = ""
        if (not funding_squeeze and pos["side"] == "SHORT" and origin != "adopted"
                and pos.get("unrealized_pnl", 0) <= 0 and strategy != "news"):
            _hit = entry_guards.recent_spike(coin, 2)
            if _hit is not None:
                price_squeeze_reason = (f"price squeeze: 1h move {_hit[1]:+.1%} at {_hit[0]:%H:00} UTC beat the "
                                        f"coin's own 30d q99 ({_hit[2]:+.1%}) right after a >=3% 24h drop")
        if funding_squeeze or price_squeeze_reason:
            squeeze_reason = (f"funding in the top {(1 - _r27.SQUEEZE_CROWDING_VETO_PCTILE) * 100:.0f}% "
                               f"most-crowded-short of today's universe (pctile={squeeze_pctile:.2f})"
                               if funding_squeeze else price_squeeze_reason)
            if origin == "adopted":
                print(f"  !! {row['ticker']} ({coin}): SQUEEZE RISK while holding SHORT -- "
                      f"{squeeze_reason} -- ADOPTED position, alert only, not auto-closing.")
                send_alert(f"SQUEEZE RISK on ADOPTED {row['ticker']} (SHORT): {squeeze_reason} -- "
                           f"not auto-closing (adopted positions are permanently exempt from every "
                           f"automated force-close) -- review manually.")
            elif pos.get("unrealized_pnl", 0) > 0:
                print(f"  {row['ticker']} ({coin}): squeeze risk ({squeeze_reason}) but position is "
                      f"in profit (unrealized pnl ${pos['unrealized_pnl']:.2f}) -- leaving open, "
                      f"profit ratchet will manage it.")
            else:
                if not live:
                    print(f"  [DRY RUN] {row['ticker']} ({coin}): squeeze risk ({squeeze_reason}) "
                          f"-- would close now, no order sent.")
                    continue
                try:
                    broker.market_close(coin)
                except Exception as e:
                    print(f"  {row['ticker']} ({coin}): squeeze risk ({squeeze_reason}) but CLOSE "
                          f"FAILED: {e} -- still open, retrying next cycle.")
                    send_alert(f"{row['ticker']} ({coin}): squeeze-defense close FAILED: {e} -- "
                               f"still open, will retry next cycle. Reason: {squeeze_reason}")
                    continue
                for o in open_orders:
                    if o.get("coin") != coin:
                        continue
                    oid = o.get("oid")
                    if oid is None:
                        continue
                    try:
                        broker.cancel_order(coin, int(oid))
                    except Exception:
                        pass
                log_df = _finalize_forced_close(log_df, idx, broker, coin, reason=f"short-squeeze risk: {squeeze_reason}")
                print(f"  {row['ticker']} ({coin}): squeeze risk -- {squeeze_reason} -- position "
                      f"closed, resting orders cancelled.")
                send_alert(f"{row['ticker']} ({coin}): closed on short-squeeze risk -- {squeeze_reason}")
                invalidated.append({"ticker": row["ticker"], "coin": coin,
                                     "from_side": pos["side"], "to_direction": "SQUEEZE_RISK_CLOSE"})
                continue   # nothing left to ratchet -- it's flat now

        # Structure-breach defense (2026-09-11, user observation, confirmed
        # real: "often times we open a short at resistance lvl and vice
        # versa... eth was at resistance level and the news made it have a
        # breakout"). daily_structure.py's resistance/support levels are
        # already used at ENTRY (see generate_momentum_signals()) -- both
        # to justify a SHORT/LONG faded against a level (structure_fade,
        # or a plain EXHAUSTION/EXPLOSIVE entry that happens to sit near
        # one) and, as of today, to RECORD which level (if any) it was
        # faded against (row["structure_level"]). Nothing ever checked
        # AFTERWARD whether that level actually held -- same blind spot as
        # the news/squeeze gaps above, just for price structure instead of
        # news/funding. A SHORT whose faded resistance has now been
        # decisively cleared (or a LONG whose faded support has been
        # decisively broken, see STRUCTURE_BREACH_BUFFER_PCT) is strong,
        # objective evidence the fade thesis failed, independent of
        # whether this cycle's recalculated score still nominally agrees.
        # Same rules as every other guard here: adopted exempt (alert
        # only), never force-closes a position already in profit -- the
        # profit ratchet manages winners, this doesn't second-guess it.
        structure_level = row.get("structure_level")
        if pos["side"] in ("SHORT", "LONG") and pd.notna(structure_level):
            entry_px = pos["entry_px"] if pos["entry_px"] else float(row["entry_price"])
            current_px = entry_px + pos["unrealized_pnl"] / pos["szi"] if pos.get("szi") else entry_px
            structure_level = float(structure_level)
            mild_threshold = (structure_level * (1 + STRUCTURE_BREACH_BUFFER_PCT) if pos["side"] == "SHORT"
                               else structure_level * (1 - STRUCTURE_BREACH_BUFFER_PCT))
            severe_threshold = (structure_level * (1 + STRUCTURE_BREACH_BUFFER_PCT * STRUCTURE_BREACH_SEVERE_MULT)
                                 if pos["side"] == "SHORT"
                                 else structure_level * (1 - STRUCTURE_BREACH_BUFFER_PCT * STRUCTURE_BREACH_SEVERE_MULT))
            mild_breach = (current_px > mild_threshold if pos["side"] == "SHORT" else current_px < mild_threshold)
            severe_breach = (current_px > severe_threshold if pos["side"] == "SHORT" else current_px < severe_threshold)

            breached = False
            if severe_breach:
                breached = True   # far enough past the level to act as its own evidence -- see
                                   # STRUCTURE_BREACH_SEVERE_MULT's comment, don't wait for a daily close.
            elif mild_breach:
                # Fake-breakout/trap filter (2026-09-11) -- a mere intraday poke this close to
                # the level could still reverse (bull/bear trap); only treat it as real once the
                # last COMPLETED daily candle confirms it.
                confirm = daily_structure.check_breakout_confirmation(
                    row["ticker"], structure_level, "above" if pos["side"] == "SHORT" else "below")
                if confirm["confirmed"]:
                    breached = True
                else:
                    print(f"  {row['ticker']} ({coin}): price is past its faded "
                          f"{'resistance' if pos['side'] == 'SHORT' else 'support'} (${structure_level:,.6g}) "
                          f"intraday but {confirm['reason']} -- possible fake breakout/trap, not closing "
                          f"yet, waiting for daily confirmation.")
            if breached:
                level_kind = "resistance" if pos["side"] == "SHORT" else "support"
                structure_reason = (f"faded {level_kind} ${structure_level:,.6g} decisively broken "
                                     f"(current ${current_px:,.6g})")
                if origin == "adopted":
                    print(f"  !! {row['ticker']} ({coin}): STRUCTURE BREACH while holding {pos['side']} -- "
                          f"{structure_reason} -- ADOPTED position, alert only, not auto-closing.")
                    send_alert(f"STRUCTURE BREACH on ADOPTED {row['ticker']} ({pos['side']}): {structure_reason} "
                               f"-- not auto-closing (adopted positions are permanently exempt from every "
                               f"automated force-close) -- review manually.")
                elif pos.get("unrealized_pnl", 0) > 0:
                    print(f"  {row['ticker']} ({coin}): structure breach ({structure_reason}) but position "
                          f"is in profit (unrealized pnl ${pos['unrealized_pnl']:.2f}) -- leaving open, "
                          f"profit ratchet will manage it.")
                else:
                    if not live:
                        print(f"  [DRY RUN] {row['ticker']} ({coin}): structure breach ({structure_reason}) "
                              f"-- would close now, no order sent.")
                        continue
                    try:
                        broker.market_close(coin)
                    except Exception as e:
                        print(f"  {row['ticker']} ({coin}): structure breach ({structure_reason}) but CLOSE "
                              f"FAILED: {e} -- still open, retrying next cycle.")
                        send_alert(f"{row['ticker']} ({coin}): structure-breach close FAILED: {e} -- "
                                   f"still open, will retry next cycle. Reason: {structure_reason}")
                        continue
                    for o in open_orders:
                        if o.get("coin") != coin:
                            continue
                        oid = o.get("oid")
                        if oid is None:
                            continue
                        try:
                            broker.cancel_order(coin, int(oid))
                        except Exception:
                            pass
                    log_df = _finalize_forced_close(log_df, idx, broker, coin, reason=f"structure breach: {structure_reason}")
                    print(f"  {row['ticker']} ({coin}): structure breach -- {structure_reason} -- position "
                          f"closed, resting orders cancelled.")
                    send_alert(f"{row['ticker']} ({coin}): closed on structure breach -- {structure_reason}")
                    invalidated.append({"ticker": row["ticker"], "coin": coin,
                                         "from_side": pos["side"], "to_direction": "STRUCTURE_BREACH_CLOSE"})
                    continue   # nothing left to ratchet -- it's flat now

        # Cascade-continuation time-stop (2026-09-11) -- see majors_breakout.
        # scan_eth_cascade_continuation()'s own docstring: this signal was
        # backtested (6mo real ETH hourly data, only 7% of bootstrap
        # resamples net losing) with an UNCONDITIONAL exit after exactly
        # CASCADE_HOLD_HOURS, regardless of profit or loss -- it is NOT a
        # stop-loss/take-profit-driven strategy. The SL/TP bracket this
        # trade was placed with is only a safety net for a move even more
        # extreme than the one that triggered entry; this time-stop is the
        # actual, validated exit mechanism, and fires even on a winner --
        # unlike every other time-based guard in this function, which only
        # ever closes a loser. Scoped narrowly via signal_type, so nothing
        # else here is affected.
        if str(row.get("signal_type")) == "cascade_continuation":
            entry_ts = pd.Timestamp(row["timestamp"])
            # entry_ts.tz is always None going forward (row["timestamp"] is naive-
            # but-UTC, see _utc_now_naive()) -- the tz-aware branch stays only as a
            # defensive fallback for any row that somehow carries an aware value.
            now_ts = pd.Timestamp.now(tz=entry_ts.tz) if entry_ts.tz is not None else pd.Timestamp(_utc_now_naive())
            hours_held = (now_ts - entry_ts).total_seconds() / 3600
            if hours_held >= majors_breakout.CASCADE_HOLD_HOURS:
                if not live:
                    print(f"  [DRY RUN] {row['ticker']} ({coin}): cascade-continuation "
                          f"{majors_breakout.CASCADE_HOLD_HOURS}h time-stop ({hours_held:.2f}h held) "
                          f"-- would close now, no order sent.")
                    continue
                try:
                    broker.market_close(coin)
                except Exception as e:
                    print(f"  {row['ticker']} ({coin}): cascade-continuation time-stop "
                          f"({hours_held:.2f}h held) but CLOSE FAILED: {e} -- still open, retrying next cycle.")
                    send_alert(f"{row['ticker']} ({coin}): cascade-continuation time-stop close FAILED: "
                               f"{e} -- still open, will retry next cycle.")
                    continue
                for o in open_orders:
                    if o.get("coin") != coin:
                        continue
                    oid = o.get("oid")
                    if oid is None:
                        continue
                    try:
                        broker.cancel_order(coin, int(oid))
                    except Exception:
                        pass
                log_df = _finalize_forced_close(log_df, idx, broker, coin, reason="cascade-continuation time-stop")
                print(f"  {row['ticker']} ({coin}): cascade-continuation time-stop -- held "
                      f"{hours_held:.2f}h, closing per the backtested {majors_breakout.CASCADE_HOLD_HOURS}h "
                      f"unconditional hold (unrealized pnl ${pos.get('unrealized_pnl', 0):.2f}).")
                send_alert(f"{row['ticker']} ({coin}): cascade-continuation {majors_breakout.CASCADE_HOLD_HOURS}h "
                           f"time-stop closed (pnl ${pos.get('unrealized_pnl', 0):.2f}).")
                invalidated.append({"ticker": row["ticker"], "coin": coin,
                                     "from_side": pos["side"], "to_direction": "CASCADE_TIMESTOP_CLOSE"})
                continue   # nothing left to ratchet -- it's flat now

        # News max-hold time-stop (2026-09-14, merged in from news_entry_bot.py's
        # own reconcile()) -- SAME unconditional shape as the cascade-continuation
        # time-stop just above (fires even on a winner, not just a loser): a
        # headline-driven move either played out within NEWS_MAX_HOLD_HOURS or it
        # didn't, and this signal has no ongoing "current thesis" to re-check the
        # way meanrevert's does (see the signal-invalidation exemption above --
        # same reasoning). Scoped by strategy alone, not signal_type (every news
        # row gets this, not a narrow subset) -- an adopted position never carries
        # strategy=="news" (adoption defaults to "meanrevert", see origin=="adopted"
        # handling elsewhere), so this can never fire on one.
        if strategy == "news":
            entry_ts = pd.Timestamp(row["timestamp"])
            now_ts = pd.Timestamp.now(tz=entry_ts.tz) if entry_ts.tz is not None else pd.Timestamp(_utc_now_naive())
            hours_held = (now_ts - entry_ts).total_seconds() / 3600
            if hours_held >= NEWS_MAX_HOLD_HOURS:
                if not live:
                    print(f"  [DRY RUN] {row['ticker']} ({coin}): news max-hold "
                          f"{NEWS_MAX_HOLD_HOURS:.0f}h time-stop ({hours_held:.2f}h held) "
                          f"-- would close now, no order sent.")
                    continue
                try:
                    broker.market_close(coin)
                except Exception as e:
                    print(f"  {row['ticker']} ({coin}): news max-hold time-stop "
                          f"({hours_held:.2f}h held) but CLOSE FAILED: {e} -- still open, retrying next cycle.")
                    send_alert(f"{row['ticker']} ({coin}): news max-hold time-stop close FAILED: "
                               f"{e} -- still open, will retry next cycle.")
                    continue
                for o in open_orders:
                    if o.get("coin") != coin:
                        continue
                    oid = o.get("oid")
                    if oid is None:
                        continue
                    try:
                        broker.cancel_order(coin, int(oid))
                    except Exception:
                        pass
                log_df = _finalize_forced_close(log_df, idx, broker, coin, reason="news max-hold time-stop")
                print(f"  {row['ticker']} ({coin}): news max-hold time-stop -- held "
                      f"{hours_held:.2f}h, closing per the {NEWS_MAX_HOLD_HOURS:.0f}h unconditional "
                      f"hold (unrealized pnl ${pos.get('unrealized_pnl', 0):.2f}).")
                send_alert(f"{row['ticker']} ({coin}): news max-hold {NEWS_MAX_HOLD_HOURS:.0f}h "
                           f"time-stop closed (pnl ${pos.get('unrealized_pnl', 0):.2f}).")
                invalidated.append({"ticker": row["ticker"], "coin": coin,
                                     "from_side": pos["side"], "to_direction": "NEWS_MAXHOLD_TIMESTOP_CLOSE"})
                continue   # nothing left to ratchet -- it's flat now

        # Stale-thesis time-stop (2026-07-24) -- see MAX_ADVERSE_HOLD_DAYS'
        # comment. Checked BEFORE, and independent of, the momentum-strategy
        # exemption below: a thesis that's been open this long without
        # turning profitable gets closed regardless of strategy or whether
        # the current signal still agrees.
        #
        # origin=="adopted" IS exempted here (2026-07-28, explicit user
        # decision after this audit flagged the contradiction) -- this used
        # to apply "regardless of adopted status," which conflicted with the
        # standing rule (see the origin=="adopted" comment just below) that
        # manual/adopted positions are PERMANENTLY excluded from any bot
        # force-close, not just the signal-invalidation one. An adopted
        # position was never opened because this bot's thesis said so, so
        # "thesis gone stale" doesn't apply to it either -- same reasoning,
        # just previously applied inconsistently between the two close paths.
        entry_ts = pd.Timestamp(row["timestamp"])
        # entry_ts.tz is always None going forward (row["timestamp"] is naive-but-UTC,
        # see _utc_now_naive()) -- the tz-aware branch stays only as a defensive
        # fallback for any row that somehow carries an aware value.
        now_ts = pd.Timestamp.now(tz=entry_ts.tz) if entry_ts.tz is not None else pd.Timestamp(_utc_now_naive())
        days_held = (now_ts - entry_ts).total_seconds() / 86400
        max_adverse_hold = MAX_ADVERSE_HOLD_DAYS_BY_STRATEGY.get(strategy, MAX_ADVERSE_HOLD_DAYS)
        if (days_held >= max_adverse_hold and pos.get("unrealized_pnl", 0) <= 0
                and origin != "adopted"):
            if not live:
                print(f"  [DRY RUN] {row['ticker']} ({coin}): stale thesis ({days_held:.1f}d >= "
                      f"{max_adverse_hold:.1f}d for {strategy}, still a loser) -- would close now, "
                      f"no order sent.")
                continue
            try:
                broker.market_close(coin)
            except Exception as e:
                print(f"  {row['ticker']} ({coin}): stale thesis ({days_held:.1f}d, still a loser) "
                      f"but CLOSE FAILED: {e} -- still open, retrying next cycle.")
                send_alert(f"{row['ticker']} ({coin}): stale thesis ({days_held:.1f}d, still a "
                           f"loser) but the close FAILED: {e} -- still open, will retry next cycle.")
                continue
            for o in open_orders:
                if o.get("coin") != coin:
                    continue
                oid = o.get("oid")
                if oid is None:
                    continue
                try:
                    broker.cancel_order(coin, int(oid))
                except Exception:
                    pass
            log_df = _finalize_forced_close(log_df, idx, broker, coin, reason="stale-thesis time-stop")
            print(f"  {row['ticker']} ({coin}): stale thesis -- held {days_held:.1f}d without "
                  f"turning profitable (unrealized pnl ${pos.get('unrealized_pnl', 0):.2f}), "
                  f"closing regardless of current signal.")
            send_alert(f"{row['ticker']} ({coin}): stale-thesis close -- held {days_held:.1f}d "
                       f"without turning profitable (pnl ${pos.get('unrealized_pnl', 0):.2f}).")
            invalidated.append({"ticker": row["ticker"], "coin": coin, "from_side": pos["side"],
                                 "to_direction": "STALE_THESIS_TIMEOUT"})
            continue
        # A position with origin=="adopted" was opened outside this bot entirely
        # (manual, or another process) -- it was never opened BECAUSE this bot's
        # signal said so, so that signal later disagreeing isn't a real
        # invalidation of anything, it's just this bot's opinion differing from
        # whatever reason the position was actually opened for. PERMANENTLY
        # excluded from this close, not just for the adoption cycle (the earlier
        # skip_invalidation_coins-based exemption only covered the same cycle --
        # see 2026-07-20's ACE incident (closed same-cycle) and ETH incident
        # (closed ~7h after adoption, well past that one-cycle window, -$4.07)).
        # Only its own SL/TP and the profit ratchet below can end an adopted
        # position now.
        #
        # strategy=="momentum" is ALSO permanently excluded here (2026-07-22,
        # same day MOMENTUM_LIVE_ENABLED first went True) -- confirmed live:
        # momentum's dual-timeframe signal requires BOTH swing AND day scores
        # >=65 SIMULTANEOUSLY, a narrow, transient condition that naturally
        # stops re-triggering for the same coin within one 3-15min rescan even
        # with no real reversal -- unlike meanrevert's slow daily-bar signal,
        # where "the signal disagrees now" is a meaningful change of view.
        # Treating "not re-flagged this scan" as invalidation force-closed
        # UNI/LDO/ONDO within minutes of opening, repeatedly, at a small loss
        # each time (real money, confirmed from live_orders_log.csv) -- pure
        # noise, not a thesis change. Momentum positions are now managed ONLY
        # by their own SL/TP and the trailing ratchet below, matching
        # 48_momentum_executor.py's original standalone design (its own module
        # docstring: "it never had real signal-invalidation at all").
        #
        # strategy=="news" (2026-09-14, merged in from news_entry_bot.py) gets
        # the SAME exemption, same reasoning again: a headline-driven entry
        # has no "current signal" to re-check each cycle at all -- the
        # headline that triggered it is a point-in-time event, not an
        # ongoing regime/score this bot recomputes fresh every scan the way
        # meanrevert's does. plan_direction_by_coin_by_strategy has no "news"
        # key at all (current_direction is already None for every news row
        # via miss_default above), so this exclusion is belt-and-suspenders
        # explicit rather than relying on that implicit empty-dict fallback --
        # a future change to that dict must not silently start invalidating
        # news positions on a "signal" concept that was never built for them.
        # News positions are managed ONLY by their own SL/TP, the trailing
        # ratchet below, and the unconditional NEWS_MAX_HOLD_HOURS time-stop.
        # Only a REVERSAL invalidates (2026-10-08): the fresh signal must point the
        # opposite way. "NO TRADE" (signal faded below threshold) no longer
        # force-closes -- the trade's own SL/TP manage it. First two logged
        # forced closes were both "-> NO TRADE" (PENDLE entered/closed 3x on 10/7);
        # replay since 9/28: 36 of 54 meanrevert trades were force-closed, and
        # holding them to SL/TP would have averaged +0.080R/trade better
        # (90% CI -0.088..+0.246, held better in 56%) -- leaning, not proven.
        if (current_direction in ("LONG", "SHORT") and current_direction != pos["side"]
                and origin != "adopted"
                and strategy not in ("momentum", "news")
                and coin not in (skip_invalidation_coins or ())
                and row["ticker"] not in SIGNAL_INVALIDATION_EXEMPT_TICKERS):
            if pos.get("unrealized_pnl", 0) > 0:
                # Don't force-close a winner just because the signal flipped --
                # the position's own SL/TP (and the profit ratchet below) are
                # what should end a profitable trade, not a same-cycle signal
                # change. Only an invalidated signal on a position at a loss
                # or breakeven gets force-closed here.
                print(f"  {row['ticker']} ({coin}): signal invalidated ({pos['side']} -> "
                      f"{current_direction}) but position is in profit (unrealized pnl "
                      f"${pos['unrealized_pnl']:.2f}) -- leaving open, not closing a winner.")
                continue
            if not live:
                print(f"  [DRY RUN] {row['ticker']} ({coin}): signal invalidated ({pos['side']} "
                      f"-> {current_direction}) -- would close now, no order sent.")
                continue
            try:
                broker.market_close(coin)
            except Exception as e:
                print(f"  {row['ticker']} ({coin}): signal invalidated ({pos['side']} -> "
                      f"{current_direction}) but CLOSE FAILED: {e} -- still open, retrying next cycle.")
                send_alert(f"{row['ticker']} ({coin}): signal invalidated ({pos['side']} -> "
                           f"{current_direction}) but the close FAILED: {e} -- still open, "
                           f"will retry next cycle.")
                continue
            for o in open_orders:
                if o.get("coin") != coin:
                    continue
                oid = o.get("oid")
                if oid is None:
                    continue
                try:
                    broker.cancel_order(coin, int(oid))
                except Exception:
                    pass   # already gone/triggered -- harmless
            log_df = _finalize_forced_close(log_df, idx, broker, coin, reason=f"signal invalidated ({pos['side']} -> {current_direction})")
            print(f"  {row['ticker']} ({coin}): signal invalidated ({pos['side']} -> "
                  f"{current_direction}) -- position closed, resting orders cancelled.")
            send_alert(f"{row['ticker']} ({coin}): signal invalidated ({pos['side']} -> "
                       f"{current_direction}) -- position closed, resting orders cancelled.")
            invalidated.append({"ticker": row["ticker"], "coin": coin,
                                 "from_side": pos["side"], "to_direction": current_direction})
            continue   # nothing left to ratchet -- it's flat now

        if pd.isna(row.get("sl_oid")):
            continue   # no tracked SL order id -- can't safely cancel/replace, leave alone
        if coin in hands_off_coins:
            continue   # manual trade with the user's own SL/TP -- leave as is
        margin_used = pos["margin_used"]
        if margin_used <= 0 or pos["szi"] == 0:
            continue
        is_buy = row["direction"] == "LONG"
        entry_px = pos["entry_px"] if pos["entry_px"] else float(row["entry_price"])
        current_px = entry_px + pos["unrealized_pnl"] / pos["szi"]
        roe = pos["unrealized_pnl"] / margin_used   # kept for the log/print message only -- see below
        # FIXED 2026-09-11: the trigger itself used to gate on `roe` (ROE =
        # raw price move x leverage), so the SAME nominal trigger needed a
        # much bigger real move at low leverage than at high leverage --
        # audited against 111 real closed trades, 97% of losers never once
        # crossed the old ROE trigger despite 79% of them genuinely moving
        # favorably first. Gates on the RAW price move now, independent of
        # whatever leverage this particular trade happened to get.
        favorable_pct = ((current_px - entry_px) / entry_px if is_buy
                          else (entry_px - current_px) / entry_px)

        prior_peak = float(row["peak_price"]) if pd.notna(row.get("peak_price")) else entry_px
        peak_px = max(prior_peak, current_px) if is_buy else min(prior_peak, current_px)
        log_df.loc[idx, "peak_price"] = peak_px

        # Trailing-stop ratchet OFF for these strategies (2026-10-06, user request after
        # XMR/kBONK were ratcheted out at +$1.67/+$0.43). Peak is still tracked above
        # (MFE data). See PROFIT_RATCHET_DISABLED_STRATEGIES for the evidence.
        if origin == "adopted":
            continue   # tuned on the bot's own meanrevert trades -- never trails a manual trade's stop

        if (strategy or "meanrevert") in PROFIT_RATCHET_DISABLED_STRATEGIES:
            # Momentum profit lock (2026-11-21, replaces "TP1 filled -> SL to
            # breakeven" from 2026-11-12). Candle replay of the 18 clean-epoch
            # momentum trades (5m bars, stop-first intrabar, fees+slippage):
            # locking MOMENTUM_PROFIT_LOCK_FRACTION of the peak once the trade is
            # up MOMENTUM_PROFIT_LOCK_ARM_R x its original risk, plus trailing the
            # post-TP1 runner at MOMENTUM_RUNNER_KEEP of the peak instead of flat
            # breakeven, was +0.04R/trade vs current (CI incl. 0, worse on 1/18,
            # USELESS 11/21 +0.39R -> +0.70R). A 75% TP1 trim was worse than 50%
            # in every cell, so the TP1/TP2 split is unchanged.
            if pd.isna(row.get("sl_orig")) and pd.notna(row.get("sl1")) and float(row["sl1"]) != entry_px:
                log_df.loc[idx, "sl_orig"] = float(row["sl1"])   # first sighting = entry-time stop
                row = log_df.loc[idx]
            orig_sl = float(row["sl_orig"]) if pd.notna(row.get("sl_orig")) else None
            risk_pct = abs(entry_px - orig_sl) / entry_px if orig_sl else 0.0
            peak_fav = ((peak_px - entry_px) / entry_px if is_buy else (entry_px - peak_px) / entry_px)
            keep = None
            reasons = []
            if risk_pct > 0 and peak_fav >= MOMENTUM_PROFIT_LOCK_ARM_R * risk_pct:
                keep = MOMENTUM_PROFIT_LOCK_FRACTION
                reasons.append(f"profit lock (peak {peak_fav / risk_pct:.1f}R)")
            if _tp1_filled(row, pos, open_orders):
                keep = max(keep or 0.0, MOMENTUM_RUNNER_KEEP)
                reasons.append("TP1 filled, runner trails")
            if keep is None:
                continue
            target_sl = (entry_px + keep * (peak_px - entry_px) if is_buy
                         else entry_px - keep * (entry_px - peak_px))
            min_step_pct = MOMENTUM_RATCHET_MIN_STEP_PCT
            if (current_px <= target_sl) if is_buy else (current_px >= target_sl):
                continue   # price already back through the lock level -- keep the current stop
            sl_reason = " + ".join(reasons)
        else:
            trigger_price_pct, lock_fraction, min_step_pct = ratchet_params_by_strategy.get(
                strategy, ratchet_params_by_strategy["meanrevert"])

            if favorable_pct < trigger_price_pct:
                continue

            breakeven = entry_px
            ratcheted = (entry_px + lock_fraction * (peak_px - entry_px) if is_buy
                         else entry_px - lock_fraction * (entry_px - peak_px))
            target_sl = max(breakeven, ratcheted) if is_buy else min(breakeven, ratcheted)
            sl_reason = "profit ratchet"

        current_sl = float(row["sl1"])
        improved = (target_sl > current_sl * (1 + min_step_pct) if is_buy
                    else target_sl < current_sl * (1 - min_step_pct))
        if not improved:
            continue

        if not live:
            print(f"  [DRY RUN] {row['ticker']} ({coin}): {sl_reason} would move SL to "
                  f"${target_sl:,.4g} (ROE {roe:+.1%}, peak ${peak_px:,.4g}) -- no order sent. "
                  f"NOTE: peak_price was still updated in the log above for accurate tracking "
                  f"even in dry run.")
            continue

        sz = abs(pos["szi"])
        try:
            new_sl_resp = _retry(lambda: broker.stop_loss(coin, not is_buy, sz, target_sl))
            errors = _order_errors(new_sl_resp)
            if errors:
                raise RuntimeError("; ".join(errors))
            # New SL is live BEFORE cancelling the old one -- never a window
            # with zero protection (a brief overlap of two SLs is harmless,
            # both reduce-only).
            _cancel_superseded_order(broker, coin, row["sl_oid"], f"{sl_reason}, SL moved")
            new_oids = _order_oids(new_sl_resp)
            log_df.loc[idx, "sl_oid"] = new_oids[0] if new_oids else row["sl_oid"]
            log_df.loc[idx, "sl1"] = target_sl

            # Changed 2026-07-30 (explicit user request): this used to cancel
            # TP1/TP2 the first time the ratchet fired, so the position could
            # ONLY exit via the trailing SL from then on -- no profit cap, but
            # also nothing capturing gains if price snapped back hard between
            # cycles. User wants the original TP(s) left resting instead: the
            # trailing SL keeps tightening as before, but TP1/TP2 (wherever
            # they were originally set) stay live as an upper backstop the
            # whole time. Nothing to do here now -- simply not touching tp1_oid/
            # tp2_oid is the fix; they were never modified by the ratchet in
            # the first place, only cancelled by the block this replaced.

            log_df.loc[idx, "detail"] = (f"{sl_reason}: SL moved to {target_sl:.6g} "
                                          f"(ROE {roe:.1%}, peak {peak_px:.6g})")
            print(f"  {row['ticker']} ({coin}): {sl_reason} — SL moved to ${target_sl:,.4g} "
                  f"(ROE {roe:+.1%}, peak ${peak_px:,.4g}).")
        except Exception as e:
            print(f"  {row['ticker']} ({coin}): {sl_reason} SL update FAILED "
                  f"(original SL still live): {e}")

    _save_log(log_df)
    return log_df, invalidated


def _load_scout_owned_coins(profile):
    """Coins with a currently OPEN position that new_listing_sniper.py
    ("Scout")'s own log knows about, for THIS profile -- same collision
    class/fix shape as _load_other_profile_owned_coins() below (a
    cross-process "don't adopt a coin another bot already owns" guard).
    {profile}_listing_bets_log.csv is the exact filename
    new_listing_sniper.py's own main() writes when run with
    `--profile main` (its own argparse comment: "'main'/.../'testnet'
    remain selectable here... so Scout's logic can be dry-run/tested...
    without needing a 4th wallet funded yet") -- 2026-09-11: the user
    opted to actually run Scout live on the MAIN wallet permanently
    (explicit choice, same "one wallet, not four" reasoning already
    behind the main/aggressive account-sharing fix in
    _load_other_profile_owned_coins() below), so this is no longer just
    a test convenience, Scout positions can show up on this exact wallet
    for real. Without this exclusion, adopt_unprotected_positions() below
    would sweep every Scout bet into ITS OWN tracking within one cycle
    (Scout's bracket_entry() gives it a live SL immediately, so it looks
    exactly like "untracked position, already has protection, just
    adopt") and then the profit ratchet would fight Scout's own
    client-side trailing stop over the same position's stop order --
    same failure mode already confirmed real for the scalp bot 2026-07-30.
    Best-effort: a missing/corrupt Scout log just means nothing gets
    excluded, never blocks adoption of a genuinely orphaned position."""
    scout_log_path = os.path.join(SUITE_DIR, f"{profile}_listing_bets_log.csv")
    if not os.path.exists(scout_log_path):
        return set()
    try:
        scout_df = pd.read_csv(scout_log_path)
        if scout_df.empty or "coin" not in scout_df.columns:
            return set()
        if "closed" in scout_df.columns:
            scout_df["closed"] = scout_df["closed"].fillna(False).astype(bool)
        else:
            scout_df["closed"] = False
        open_mask = (scout_df["status"] == "OPEN") & (~scout_df["closed"])
        return set(scout_df.loc[open_mask, "coin"].dropna())
    except Exception:
        return set()   # can't tell -- don't block adoption of a genuinely orphaned position over this



def _load_other_profile_owned_coins(broker, profile):
    """Coins with a currently tracked, un-closed LIVE position in ANOTHER
    profile's own log, but ONLY when that profile's broker resolves to the
    SAME account address as `broker` -- checked dynamically (a local config
    read, no network call), not hardcoded to any specific pair of profiles,
    so this stays correct if the account layout changes later.

    2026-07-31 fix (confirmed real, live-money, bidirectional): discovered
    config.aggressive.json and config.json point at the SAME real account
    (explicit user choice -- tracking two separate wallets was too much
    overhead) -- something this file had zero awareness of. Exactly the
    same collision class _load_scout_owned_coins() above already fixes
    against a standalone sibling bot, just between two of THIS file's own
    --profile runs instead. Confirmed on real data: main adopted
    aggressive's AAVE and ADA (both opened via aggressive's own tranche-
    averaging, aggressive's real SL + a non-protective resting tranche-2
    entry order misread as "2 protective orders, already covered", wrong
    sl_oid captured, no TP ever added on main's side) -- AND aggressive
    adopted main's already-fully-protected NEAR and BNB the same way, in
    the other direction. This has been happening since 2026-07-30, not
    just today. Fix: never adopt (or keep tracking) a coin that a sibling
    profile sharing this account already tracks as open -- leave it to
    whichever profile actually opened it.

    Best-effort throughout, same contract as _load_scout_owned_coins(): any
    profile that fails to construct (no config file, bad key) or whose log
    can't be read is just skipped, never blocks adoption of a genuinely
    orphaned position over it."""
    from hyperliquid_broker import HyperliquidBroker
    owned = set()
    for other in RISK_PROFILES:
        if other == profile:
            continue
        try:
            other_broker = HyperliquidBroker(profile=other)
            if other_broker.account_address != broker.account_address:
                continue
        except Exception:
            continue
        other_log_path = os.path.join(
            SUITE_DIR, "live_orders_log.csv" if other == "main" else f"{other}_orders_log.csv")
        if not os.path.exists(other_log_path):
            continue
        try:
            other_df = pd.read_csv(other_log_path)
            if other_df.empty or "coin" not in other_df.columns:
                continue
            if "closed" in other_df.columns:
                other_df["closed"] = other_df["closed"].fillna(False).astype(bool)
            else:
                other_df["closed"] = False
            tracked_mask = other_df["status"].isin(["PLACED", "SL_ONLY", "TP_FAILED"]) & (~other_df["closed"])
            owned |= set(other_df.loc[tracked_mask, "coin"].dropna())
        except Exception:
            continue
    return owned


ENTRY_LOCK_DIR = os.path.join(SUITE_DIR, ".entry_locks")
ENTRY_LOCK_STALE_AFTER_S = 120   # a crashed/hung process's lock is stolen rather than blocking forever


def _acquire_entry_lock(coin):
    """Cross-PROCESS mutex for "about to place a brand-new position-
    opening order for `coin`."

    2026-08-02 fix (confirmed real, live-money): main and aggressive
    share ONE real Hyperliquid account (config.aggressive.json ==
    config.json's address) but are separate OS processes with no shared
    memory -- the existing resting_coins Python set that prevents a
    double-entry race between meanrevert and momentum WITHIN one process
    (see _process_ticker()'s own 2026-07-28 comment) is invisible across
    processes. Confirmed on real fill history: ADA's short position grew
    to 31,826 units ($5,893 notional) via dozens of independent "Open
    Short" fills over many hours -- both bots' cycles repeatedly saw "no
    position yet" in their own stale per-cycle open_positions snapshot
    and both committed a fresh entry. One earlier such accumulation had
    already been closed for a confirmed -$203.32 realized loss before
    this was caught.

    Atomic exclusive file creation (os.O_CREAT | os.O_EXCL) as the mutex
    primitive -- identical semantics on Windows and POSIX, and the OS
    guarantees exactly one winner when two processes race to create the
    same path.

    A lock older than ENTRY_LOCK_STALE_AFTER_S is treated as abandoned
    (the process that held it crashed/was killed without releasing it)
    and is stolen rather than blocking forever -- deadlocking until
    manual cleanup would be worse than the rare case of two processes
    briefly overlapping right after a crash.

    Returns True if the lock was acquired (caller MUST call
    _release_entry_lock(coin) when done -- success, failure, or skip,
    always release), False if another process currently holds it."""
    os.makedirs(ENTRY_LOCK_DIR, exist_ok=True)
    lock_path = os.path.join(ENTRY_LOCK_DIR, f"{coin}.lock")
    try:
        fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.write(fd, str(os.getpid()).encode())
        os.close(fd)
        return True
    except FileExistsError:
        try:
            age_s = time.time() - os.path.getmtime(lock_path)
        except OSError:
            return False   # lock vanished between the exists-check and stat -- treat as still held, retry next cycle
        if age_s > ENTRY_LOCK_STALE_AFTER_S:
            try:
                os.remove(lock_path)
            except OSError:
                return False   # someone else already cleared/re-acquired it -- don't fight over it, just wait
            return _acquire_entry_lock(coin)   # one retry now that the stale lock is cleared
        return False


def _release_entry_lock(coin):
    lock_path = os.path.join(ENTRY_LOCK_DIR, f"{coin}.lock")
    try:
        os.remove(lock_path)
    except OSError:
        pass   # already gone -- fine, the goal (not blocking others) is already satisfied


PROCESS_LOCK_PATH_TEMPLATE = os.path.join(SUITE_DIR, ".process_lock_{profile}.json")


def _acquire_process_lock(profile):
    """Refuses a SECOND `--live` 30_live_executor.py process for the SAME
    profile from starting -- 2026-09-16, real incident: two `--profile
    main --live --loop` processes ran simultaneously for over 20 minutes,
    completely undetected, before being found and killed. _acquire_entry_
    lock() above only protects the MOMENT of committing to a brand-new
    entry -- it has no coverage at all for manage_open_positions()
    (profit ratchet, stale-thesis close, signal-invalidation close), so
    two uncoordinated processes were each independently managing the SAME
    real open positions. Root cause of an XPL close with literally no
    reconciled reason anywhere in the log by the time it was investigated
    -- neither process's own account of what happened could be trusted in
    isolation.

    Different shape than _acquire_entry_lock on purpose: that one is a
    per-coin, per-moment mutex released immediately after use; this one
    is a per-PROFILE mutex checked ONCE at startup and held for the
    entire life of the process (released via atexit on a clean exit, but
    correctness does NOT depend on that -- a crashed/killed process's
    stale lock is detected on the NEXT startup via psutil PID-liveness +
    cmdline verification, not mere file existence, so a dead process can
    never wedge this open).

    Scoped per-profile, not global -- main/restart/testnet/fade/scout are
    separate wallets and legitimately run concurrently; this only refuses
    a genuine duplicate of the SAME profile.

    Deliberately FAIL-CLOSED (returns False, caller must refuse to start)
    only when there is STRONG, VERIFIED evidence of a real running
    duplicate (a live PID whose own cmdline confirms it's this same
    script with this same --profile) -- every other case (psutil missing,
    lock file corrupt/unreadable, PID dead, cmdline doesn't match) fails
    OPEN, same convention as everything else in this file, because a
    broken safety check should never be the thing that stops a legitimate
    live run.

    Returns True if the lock was acquired (safe to proceed) or the check
    couldn't run, False only on a confirmed live duplicate."""
    lock_path = PROCESS_LOCK_PATH_TEMPLATE.format(profile=profile)
    try:
        import psutil
    except ImportError:
        print("  !! process-lock check skipped -- psutil not installed (pip install psutil "
              "to enable duplicate-process protection).")
        return True

    if os.path.exists(lock_path):
        try:
            import json
            with open(lock_path) as f:
                info = json.load(f)
            old_pid = info.get("pid")
            if old_pid and psutil.pid_exists(old_pid):
                proc = psutil.Process(old_pid)
                cmdline = proc.cmdline()
                is_this_script = any("30_live_executor.py" in a for a in cmdline)
                try:
                    found_profile = cmdline[cmdline.index("--profile") + 1]
                except (ValueError, IndexError):
                    found_profile = "main"   # argparse default when --profile is omitted
                if is_this_script and found_profile == profile:
                    print(f"  !! REFUSING TO START: another --live 30_live_executor.py process "
                          f"for --profile {profile} is already running (PID {old_pid}). "
                          f"Two processes managing the same real positions with no coordination "
                          f"caused a real incident on 2026-09-16 -- stop the other one first, or "
                          f"if you're certain it's actually dead, delete {lock_path}.")
                    return False
        except psutil.NoSuchProcess:
            pass   # process died between pid_exists() and Process() -- stale, fall through
        except Exception:
            pass   # corrupt/unreadable lock file or any other check failure -- fail open, overwrite below

    try:
        import json
        with open(lock_path, "w") as f:
            json.dump({"pid": os.getpid(),
                       "started": datetime.now(timezone.utc).isoformat()}, f)
        import atexit
        # Bind the EXACT path + our PID (2026-10-08, real incident): this used
        # to register _release_process_lock(profile), which re-resolved the
        # path at exit time -- in pytest the template is monkeypatched to a
        # tmp dir during the test but restored by exit, so EVERY test run
        # deleted the LIVE bot's real lock file. A second live bot then
        # started unopposed (8:59 AM 10/8) and the two ran for 2h: adopted
        # each other's entries, doubled CRV, and overwrote each other's log rows.
        atexit.register(_release_process_lock, profile, lock_path, os.getpid())
    except Exception:
        pass   # never block a real run over a lock-file write failure
    return True


def _release_process_lock(profile, lock_path=None, owner_pid=None):
    """Remove the lock -- but only the file we created, and only if it still
    names our PID (never another process's live lock)."""
    lock_path = lock_path or PROCESS_LOCK_PATH_TEMPLATE.format(profile=profile)
    try:
        if owner_pid is not None:
            import json
            with open(lock_path) as f:
                if json.load(f).get("pid") != owner_pid:
                    return   # someone else's lock -- leave it
        os.remove(lock_path)
    except (OSError, ValueError):
        pass   # already gone, never created, or unreadable -- fine either way


def _check_coin_concentration_cap(coin, notional, fresh_positions, real_equity, profile):
    """Hard backstop, INDEPENDENT of the entry-gating logic above (the
    "already open" checks, the cross-process lock) -- queries REAL broker
    state directly rather than trusting any of this file's own
    bookkeeping, so a future bug in that logic (not just the specific
    2026-08-02 cross-process race this file already fixes) can't
    reproduce the same failure. Confirmed real: ADA's real position hit
    $5,893 notional on a ~$700-equity account -- this check exists
    specifically so no single coin can ever again silently exceed this
    profile's own configured max_position_pct of REAL current equity,
    regardless of which code path (or which bug) tried to put it there.

    existing exposure for `coin` should normally be exactly 0 here (the
    "already open" checks fire first) -- checked anyway rather than
    assumed, since the whole point is not depending on that being true.

    Returns None if within the cap, or a human-readable reason string if
    not (caller skips the entry and logs the reason)."""
    if real_equity is None or real_equity <= 0:
        return None   # can't evaluate against a failed/zero equity fetch -- don't block a trade over this
    max_position_pct = RISK_PROFILES[profile]["max_position_pct"] or TRADE_PLANNER_MAX_POSITION_PCT
    existing_value = abs(fresh_positions.get(coin, {}).get("position_value", 0.0))
    total_value = existing_value + notional
    cap_value = real_equity * (max_position_pct / 100.0)
    if total_value > cap_value:
        return (f"would put ${total_value:,.2f} total into {coin} (existing ${existing_value:,.2f} "
                f"+ this order ${notional:,.2f}) -- over this profile's {max_position_pct:.0f}% of "
                f"equity (${cap_value:,.2f}) hard per-coin cap")
    return None


HARD_MAX_GROSS_EXPOSURE_PCT = 300.0   # 2026-10-05, architecture review item #5: a dumb,
                            # optimizer-independent ceiling on the WHOLE account's notional
                            # (every open position -- manual ones included, the blast radius
                            # is the account -- plus resting entry/tranche-2 orders, plus
                            # this order) as % of real equity. portfolio_allocator.py's
                            # cvxpy solve was the only gross limit in the order path, and
                            # its fallback (proportional sizing) has no tail-dependence
                            # constraints at all. Set well above normal operation (account
                            # sat at ~200% gross on 10/5 incl. manual positions) so it only
                            # bites on a runaway sizing/optimizer bug, the ADA-$5,893-on-
                            # $700-equity class (840%).


def _resting_entry_notional(frontend_orders):
    """Notional of resting orders that can still ADD exposure (non-reduce-
    only, non-trigger limits: pending bracket entries, tranche-2 adds).
    Needs get_frontend_open_orders()'s richer fields -- the plain
    open_orders endpoint has no reduceOnly flag."""
    total = 0.0
    for o in frontend_orders or []:
        if o.get("reduceOnly") or o.get("isTrigger"):
            continue
        try:
            total += abs(float(o["sz"]) * float(o["limitPx"]))
        except (KeyError, TypeError, ValueError):
            continue
    return total


def _check_gross_exposure_cap(notional, fresh_positions, resting_notional, real_equity,
                              manual_coins=()):
    """Hard gross-exposure backstop, independent of portfolio_allocator.py.
    Returns None if within HARD_MAX_GROSS_EXPOSURE_PCT of real equity, else
    a reason string. Fails open on a missing/zero equity read, same contract
    as _check_coin_concentration_cap().

    `manual_coins` (2026-11-07, user request): positions the bot didn't open
    are left out. The user's 38x manual BTC short ($3,082 on $1,190) alone used
    ~260% of the cap and blocked every bot entry (HYPE long 11/7). The cap's
    job is catching a runaway bot sizing bug; manual size is the user's call,
    and the 90% margin ceiling still counts every position."""
    if real_equity is None or real_equity <= 0:
        return None
    manual_value = sum(abs(p.get("position_value", 0.0) or 0.0)
                       for c, p in fresh_positions.items() if c in manual_coins)
    open_value = sum(abs(p.get("position_value", 0.0) or 0.0)
                     for c, p in fresh_positions.items() if c not in manual_coins)
    total = open_value + resting_notional + notional
    cap_value = real_equity * (HARD_MAX_GROSS_EXPOSURE_PCT / 100.0)
    if total > cap_value:
        manual_note = f", manual ${manual_value:,.2f} not counted" if manual_value else ""
        return (f"would put bot gross exposure at ${total:,.2f} (open ${open_value:,.2f} + "
                f"resting entries ${resting_notional:,.2f} + this order ${notional:,.2f}{manual_note}) -- over "
                f"the {HARD_MAX_GROSS_EXPOSURE_PCT:.0f}%-of-equity (${cap_value:,.2f}) hard gross cap")
    return None


def _hard_exposure_cap_reason(broker, coin, notional, fresh_positions, real_equity, profile):
    """Both optimizer-independent hard caps, per-coin then gross -- the one
    call every live entry path (meanrevert, momentum, news) makes right
    before sending an order. Returns the first breach reason, or None."""
    reason = _check_coin_concentration_cap(coin, notional, fresh_positions, real_equity, profile)
    if reason:
        return reason
    try:
        resting = _resting_entry_notional(broker.get_frontend_open_orders())
    except Exception:
        resting = 0.0   # can't see resting orders -- still check open positions + this order
    try:
        manual = manual_trade_guard.manual_positions(
            _load_log(), fresh_positions,
            _load_scout_owned_coins(profile) | alt_executor.owned_coins(profile))
    except Exception:
        manual = {}   # can't tell manual from bot -- count everything (the stricter read)
    return _check_gross_exposure_cap(notional, fresh_positions, resting, real_equity, manual_coins=manual)

ADOPTION_GRACE_PERIOD_MINUTES = 5.0   # 2026-08-05, after the FARTCOIN incident: main
                            # adopted a position aggressive had legitimately opened
                            # (real momentum signal, bracket TP already attached) just
                            # 2.5 MINUTES earlier, mislabeling it origin="adopted" with
                            # no strategy attached -- which then made it PERMANENTLY
                            # exempt from stale-thesis/signal-invalidation management
                            # (see that rule elsewhere in this file) even though it had
                            # a real, gradeable thesis behind it. _load_other_profile_
                            # owned_coins()'s check is correct and DID match this
                            # position's row when re-checked after the fact -- this
                            # looks like a timing race (main's adoption pass ran before
                            # aggressive's log write was visible/durable to it), the
                            # same category of race ENTRY_LOCK already fixed for new-
                            # order placement (2026-08-02), just not for THIS self-
                            # healing path. Fix: require a coin to show up as an
                            # adoption candidate on two cycles at least this many
                            # minutes apart before actually adopting it -- gives a
                            # sibling profile's own log write and next cycle time to
                            # claim it first via other_profile_owned_coins. A genuinely
                            # orphaned position (manual trade, dead process) just waits
                            # one extra grace window before being protected -- a real
                            # cost, but a bounded and small one against mislabeling a
                            # live signal-backed position as thesis-less forever.


def adopt_unprotected_positions(broker, plan_by_coin_meanrevert, plan_by_coin_momentum,
                                 open_positions=None, open_orders=None, live=True, profile="main",
                                 hands_off_coins=()):
    """
    hands_off_coins (2026-11-03): manual positions with a user-placed SL/TP
    (manual_trade_guard) -- never given a bot SL/TP or re-protected; an
    untracked one is only adopted into the log, nothing placed.

    live=False (2026-07-29): same contract as the other reconcile/manage
    functions -- the SL/TP placement below is skipped and previewed instead
    when False, so a run without --live never places a real protective
    order either (position sizing/strategy-attribution logic above this
    still runs normally, so the preview reflects real intended levels).

    Self-healing counterpart to manage_open_positions(): that function only
    manages positions with an existing tracked LIVE log row -- it has
    nothing to act on when a position is open on Hyperliquid but was never
    entered into the log at all (opened or resized outside this bot: a
    manual trade, or a manual leverage/margin change that effectively
    creates fresh untracked exposure). That's exactly the gap ADA fell into
    on 2026-07-17: a real live SHORT with nothing but a single dead 0-size
    resting order -- no actual stop-loss -- found only because it was asked
    about directly, not because anything here noticed.

    2026-07-29: the SAME failure mode recurred on AAVE -- a position this
    bot HAD placed and WAS tracking (with a real sl_oid on file) ended up
    with zero live resting orders, after a manual leverage change on
    Hyperliquid, and this function's original `if coin in tracked_coins:
    continue` skipped it every single cycle because it only ever checked
    for completely untracked positions. manage_open_positions() doesn't
    re-verify that a tracked row's sl_oid is still actually resting either
    -- it manages ratchet/invalidation assuming the protection it already
    knows about is still live. So a tracked position that loses its stop
    out-of-band (manual edit, or any other cause) had NOTHING in this
    suite that would ever notice. Fixed by re-checking `existing` orders
    for tracked coins too, not just untracked ones -- a tracked position
    with no live orders now falls into the exact same re-protection path
    as a genuinely untracked one, just updating its existing row instead
    of appending a new one.

    Runs every cycle, before manage_open_positions() (so a freshly-adopted
    row is already trackable within the same cycle): for every open
    position with no un-closed tracked row, OR a tracked row whose position
    now has NO live resting order at all (2026-07-29 -- see below),
      - if it already has at least one live (non-zero) resting order for
        that coin, assumes it's protected (manually placed, or a leftover
        from before the sl_oid-capture bug was fixed) and just adopts it
        into the log for future tracking -- never stacks a SECOND
        protective order on top of one that might already be there.
      - otherwise, ATTRIBUTES the position to a strategy and sizes fresh
        SL/TP accordingly -- this is the merge's first new decision point:
          * meanrevert has a fresh (non-"NO TRADE") plan, momentum doesn't ->
            "meanrevert" attribution, today's proportional-distance-from-plan
            fallback (or the ATR-based NO-TRADE fallback if meanrevert's OWN
            plan happens to be flat -- see the isinstance check below).
          * momentum has a fresh plan, meanrevert doesn't -> "momentum"
            attribution, same proportional-distance approach applied to
            momentum's plan (its sl1/tp1 are already squeeze-calibrated
            absolute prices from generate_momentum_signals()).
          * BOTH have a fresh plan on this coin (no precedent in either
            standalone script) -> defaults to "meanrevert" attribution so the
            position gets SOME correctly-shaped protection immediately, but
            unconditionally alerts and records the ambiguity in `detail` for
            manual review -- never silently picks one without a trace.
          * NEITHER has a fresh plan (delisted, data load failure, restricted
            --tickers, or a momentum-only small-cap the screener didn't flag
            this cycle) -> fetch a fresh 15m cv directly and size via
            compute_squeeze_trade_levels() (momentum's own untracked-position
            fallback, ported from 48_momentum_executor.py's
            adopt_untracked_positions()) if that succeeds; otherwise leave
            alone and retry next cycle, exactly as before this merge.
      - a coin with existing resting orders is adopted as "strategy": None
        (unknown) -- there's no signal to attribute it to yet, and none
        needed since it's already protected either way.
    """
    log_df = _load_log()
    if not log_df.empty:
        if "closed" not in log_df.columns:
            log_df["closed"] = False
        log_df["closed"] = log_df["closed"].fillna(False).astype(bool)
        tracked_mask = ((log_df["mode"] == "LIVE")
                         & log_df["status"].isin(["PLACED", "SL_ONLY", "TP_FAILED"])
                         & (~log_df["closed"]))
        # Latest tracked row per coin (mirrors manage_open_positions()'s own
        # groupby("coin").tail(1) convention for the same "multiple historical
        # rows, one current position" ambiguity -- e.g. AAVE has two separate
        # tracked momentum entries tonight) -- this is the row a re-protection
        # update below targets.
        tracked_rows_by_coin = {}
        for idx in log_df[tracked_mask].sort_values("timestamp").index:
            tracked_rows_by_coin[log_df.loc[idx, "coin"]] = idx
        tracked_coins = set(tracked_rows_by_coin)
    else:
        tracked_coins = set()
        tracked_rows_by_coin = {}

    if open_positions is None:
        open_positions = broker.get_open_positions()
    if open_orders is None:
        try:
            open_orders = broker.get_open_orders()
        except Exception:
            open_orders = []

    try:
        stop_orders = [o for o in broker.get_frontend_open_orders()
                       if "Stop" in str(o.get("orderType", ""))]
    except Exception:
        stop_orders = None   # fall back to reduce-only orders from open_orders below

    # Alt-strategy packages (alt_executor.py, 2026-10-20) get the same
    # hands-off treatment as Scout: their legs carry their own stops/exits.
    scout_owned_coins = _load_scout_owned_coins(profile) | alt_executor.owned_coins(profile)
    other_profile_owned_coins = _load_other_profile_owned_coins(broker, profile)
    adoption_candidates = _load_adoption_candidates_state()
    # 2026-09-16: was datetime.now() -- naive LOCAL time; this file already has
    # _utc_now_naive() established for exactly this reason. One-time transition
    # cost: any coin already mid-adoption-tracking gets an ~7h-off elapsed_min
    # on its next check right after this fix ships, self-corrects from there.
    now_dt = _utc_now_naive()

    adopted = []
    new_rows = []
    updated_any = False
    for coin, pos in open_positions.items():
        if coin in scout_owned_coins:
            continue   # Scout's own position, Scout's own trailing-stop management -- not ours to touch
        if coin in other_profile_owned_coins:
            continue   # a sibling profile sharing this account already owns/tracks this coin
        already_tracked = coin in tracked_coins
        # Only a real STOP counts as protection (2026-10-06, live kBONK short):
        # this used to count ANY resting order on the coin -- kBONK's resting
        # tranche-2 entry SELL (not reduce-only, and an ADD, not a stop) made a
        # stop-less position look protected, so it was never re-protected. A
        # reduce-only take-profit isn't a stop either.
        if stop_orders is not None:
            # isPositionTpsl: the UI's position-panel stop rests with sz 0 but
            # closes the whole position (2026-11-06, BTC re-protected over it).
            existing = [o for o in stop_orders if o.get("coin") == coin
                        and (float(o.get("sz", 0) or 0) > 0 or o.get("isPositionTpsl"))]
        else:
            existing = [o for o in open_orders if o.get("coin") == coin
                        and o.get("reduceOnly") and float(o.get("sz", 0) or 0) > 0]
        if already_tracked and existing:
            continue   # normal case: tracked, and still has a live protective order
        if already_tracked and coin in hands_off_coins:
            continue   # manual trade with the user's own TP left -- leave as is

        if not already_tracked:
            # Grace period (2026-08-05, see ADOPTION_GRACE_PERIOD_MINUTES) --
            # don't adopt a coin the FIRST cycle it's seen untracked; a
            # sibling profile that just opened it may not have its own log
            # write visible yet. Only adopt once it's been seen continuously
            # across at least this many real minutes.
            first_seen = adoption_candidates.get(coin)
            if first_seen is None:
                adoption_candidates[coin] = now_dt.isoformat()
                print(f"  {coin}: untracked position seen for the first time -- "
                      f"waiting {ADOPTION_GRACE_PERIOD_MINUTES:.0f}min grace period "
                      f"before adopting (gives a sibling profile sharing this "
                      f"account time to claim it first).")
                continue
            try:
                elapsed_min = (now_dt - pd.Timestamp(first_seen).to_pydatetime()).total_seconds() / 60
            except Exception:
                elapsed_min = ADOPTION_GRACE_PERIOD_MINUTES   # corrupt timestamp -- don't get stuck forever
            if elapsed_min < ADOPTION_GRACE_PERIOD_MINUTES:
                continue   # still within grace period, re-check next cycle

        is_buy = pos["side"] == "LONG"
        entry_px = pos["entry_px"]
        sz = abs(pos["szi"])
        leverage = (round(pos["position_value"] / pos["margin_used"], 2)
                    if pos.get("margin_used") else None)

        if existing or coin in hands_off_coins:
            # Reached only when NOT already_tracked (the already_tracked+existing
            # case continued above) -- genuinely untracked position, existing
            # protection assumed sufficient (or the user's own TP, hands-off),
            # just adopt into tracking.
            sl_oid = existing[0].get("oid") if existing else None
            existing = existing or ["user TP"]
            print(f"  {coin}: untracked open position adopted into tracking "
                  f"({len(existing)} existing live order(s) found -- not adding a duplicate).")
            send_alert(f"{coin}: found an untracked open position (opened/resized outside "
                       f"the bot) with {len(existing)} existing live order(s) -- adopted into "
                       f"tracking, assumed already protected. Worth double-checking manually.")
            new_rows.append({
                "timestamp": _utc_now_naive().isoformat(), "mode": "LIVE", "ticker": coin,
                "coin": coin, "direction": pos["side"], "leverage": leverage,
                "entry_price": entry_px, "size": sz, "sl1": None, "tp1": None, "tp2": None,
                "status": "SL_ONLY", "closed": False, "sl_oid": sl_oid, "strategy": None,
                "origin": "adopted",
                "detail": f"adopted: {len(existing)} existing live order(s) assumed protective, none added",
            })
            adopted.append({"ticker": coin, "coin": coin, "action": "adopted-existing"})
            continue

        if already_tracked:
            print(f"  !! {coin}: TRACKED position has NO live protective order -- "
                  f"re-protecting now (was likely manually modified -- see this "
                  f"function's own 2026-07-29 docstring note).")
            send_alert(f"URGENT: {coin} is a TRACKED position with NO live stop-loss "
                       f"found this cycle -- placing a fresh protective SL now.")

        # Direction-match check (2026-08-07, confirmed real live bug): a
        # fresh plan for this coin existing THIS cycle says nothing about
        # which way it points relative to the ACTUAL position being
        # adopted -- an adopted position can be open from any point in the
        # past (manual, or the live signal has since flipped), so mr_plan/
        # mom_plan's own direction and pos["side"] are two independent
        # things. The SL/TP math below reuses the PLAN's raw entry/sl1/tp1
        # %-distances and applies them unchanged to the position's own
        # entry -- if the plan's direction is LONG-shaped (SL below entry,
        # TP above) while the actual adopted position is a SHORT, the
        # resulting "SL" lands BELOW entry (inside the short's PROFIT zone)
        # and the "TP" lands ABOVE (inside its LOSS zone) -- backwards.
        # Confirmed live: a LIT SHORT adopted 2026-08-06 got exactly this
        # (sl1=2.1788 < entry=2.3889 < tp1=2.6433) because that cycle's
        # meanrevert plan for LIT was pointing LONG. The profit ratchet
        # happened to retighten the stop before this particular case did
        # any damage, but a wrong-side SL is a live landmine on the next
        # one -- it doesn't protect against a real adverse move on that
        # side at all. Only trust the plan when its direction matches the
        # real position; otherwise treat it exactly like no plan being
        # available at all (the `else` fallback below already sizes
        # correctly off the position's OWN actual side).
        mr_plan = plan_by_coin_meanrevert.get(coin)
        has_mr = (mr_plan is not None and mr_plan.get("direction") != "NO TRADE"
                  and mr_plan.get("direction") == pos["side"])
        mom_plan = plan_by_coin_momentum.get(coin)
        has_mom = mom_plan is not None and mom_plan.get("direction") == pos["side"]

        strategy, ticker, ambiguous_note = None, coin, ""
        sl_px = tp1_px = tp2_px = None
        if has_mr and has_mom:
            # New edge case, no precedent in either standalone script -- default
            # to meanrevert (the wallet's base strategy) but make the ambiguity
            # loud and auditable rather than silently picking one.
            strategy, ticker = "meanrevert", mr_plan["ticker"]
            ambiguous_note = " -- BOTH strategies signaled this coin this cycle, defaulted to meanrevert, verify manually"
        elif has_mr:
            strategy, ticker = "meanrevert", mr_plan["ticker"]
        elif has_mom:
            strategy, ticker = "momentum", mom_plan["ticker"]

        if strategy == "meanrevert":
            plan = mr_plan
            if isinstance(plan.get("entry"), str):
                # Flat/NO TRADE signal this cycle (17_trade_planner.py's early-return
                # placeholder, "entry": "-" etc.) -- there's no fresh directional plan
                # to protect off, but an untracked position still needs protecting
                # regardless of whether there's an active edge right now. Fall back to
                # generate_plan()'s own ATR-based distances (atr_mult_sl1=1.5,
                # atr_mult_tp1/tp2 at conviction=0) computed off the position's own
                # entry instead of crashing on the placeholder strings.
                cv = plan["vol"]["current_vol"]
                sign = 1 if not is_buy else -1
                sl_dist = sign * 1.5 * cv
                tp1_dist = -sign * 1.5 * cv
                tp2_dist = -sign * 3.0 * cv
            else:
                sl_dist = (plan["sl1"] - plan["entry"]) / plan["entry"]
                tp1_dist = (plan["tp1"] - plan["entry"]) / plan["entry"]
                tp2_dist = (plan["tp2"] - plan["entry"]) / plan["entry"]
            sl_px = broker.round_price(coin, entry_px * (1 + sl_dist))
            tp1_px = broker.round_price(coin, entry_px * (1 + tp1_dist))
            tp2_px = broker.round_price(coin, entry_px * (1 + tp2_dist))
        elif strategy == "momentum":
            plan = mom_plan
            sl_dist = (plan["sl1"] - plan["entry"]) / plan["entry"]
            tp1_dist = (plan["tp1"] - plan["entry"]) / plan["entry"]
            sl_px = broker.round_price(coin, entry_px * (1 + sl_dist))
            tp1_px = broker.round_price(coin, entry_px * (1 + tp1_dist))
        else:
            # Neither strategy has a fresh plan for this coin this cycle --
            # momentum's own fallback (ported from 48_momentum_executor.py):
            # fetch cv directly rather than leave it fully unprotected, since
            # this is exactly how a momentum-only small-cap outside
            # meanrevert's tracked universe at all would otherwise never get
            # picked up.
            try:
                df = fetch_intraday(f"{coin}/USDC:USDC", interval="15m", limit=60)
                cv = float(df["close"].pct_change().rolling(20).std().iloc[-1])
                if not np.isfinite(cv) or cv <= 0:
                    raise ValueError(f"non-finite/non-positive cv: {cv}")
            except Exception as e:
                print(f"  {coin}: {'tracked but unprotected' if already_tracked else 'untracked'} "
                      f"position, no fresh plan from either strategy this cycle and couldn't "
                      f"compute a fallback cv ({e}) -- can't safely size protection yet, "
                      f"retrying next cycle.")
                continue
            strategy = "momentum"
            direction = "LONG" if is_buy else "SHORT"
            sl_px, tp1_px = compute_squeeze_trade_levels(entry_px, cv, direction)
            sl_px = broker.round_price(coin, sl_px)
            tp1_px = broker.round_price(coin, tp1_px)

        # Re-protection must never WIDEN a tracked trade's risk (2026-10-05,
        # live GRASS short): the fresh plan's %-distance re-applied to entry
        # put the new SL at 0.77623 vs the row's own sl1 0.7474 -- ~50% more
        # risk than the trade was sized for, and it then stopped out there
        # (-$3.95 vs ~-$2.59 planned). The row's own sl1 (possibly already
        # ratcheted) is the stop this position was sized against -- keep
        # whichever of the two is TIGHTER. If the row's sl1 is already
        # breached the stop fires immediately, i.e. exits at the planned
        # risk instead of extending it.
        if already_tracked:
            trow = log_df.loc[tracked_rows_by_coin[coin]]
            try:
                row_sl = float(trow.get("sl1"))
            except (TypeError, ValueError):
                row_sl = float("nan")
            if (trow.get("direction") == pos["side"] and np.isfinite(row_sl) and row_sl > 0
                    and (row_sl > sl_px if is_buy else row_sl < sl_px)):
                print(f"  {coin}: re-protecting at the row's own recorded SL ${row_sl:,.4g} "
                      f"(tighter than this cycle's plan-derived ${sl_px:,.4g}).")
                sl_px = broker.round_price(coin, row_sl)

        if ambiguous_note:
            send_alert(f"{coin}: BOTH meanrevert and momentum signaled this coin the same "
                       f"cycle an untracked position was found -- defaulted to meanrevert "
                       f"attribution, worth verifying manually.")

        if not live:
            print(f"  [DRY RUN] {coin}: {'tracked' if already_tracked else 'untracked'} position "
                  f"has NO live protection -- would place fresh SL ${sl_px:,.4g} / TP ${tp1_px:,.4g} "
                  f"[{strategy}]{ambiguous_note} now, no order sent.")
            adopted.append({"ticker": ticker, "coin": coin, "action": "dry-run-preview"})
            continue

        # Re-check the position LIVE right before placing (2026-10-06, live SUPER):
        # the cycle's positions snapshot can predate a stop fill (e.g. laptop sleep
        # between the positions and orders fetches) -- SUPER closed at 12:43 and
        # was "re-protected" at 14:05 with an orphan stop. If the position is gone
        # or flipped side, skip; if the fetch fails, proceed (fail toward protection).
        try:
            fresh = broker.get_open_positions().get(coin)
            if fresh is None or fresh.get("side") != pos["side"]:
                print(f"  {coin}: position no longer open on a fresh check -- skipping re-protection.")
                continue
        except Exception:
            pass

        try:
            sl_resp = _retry(lambda: broker.stop_loss(coin, not is_buy, sz, sl_px))
            sl_errors = _order_errors(sl_resp)
            if sl_errors:
                raise RuntimeError("; ".join(sl_errors))
        except Exception as e:
            print(f"  {coin}: {'tracked' if already_tracked else 'untracked'} position has NO "
                  f"live protection -- SL placement FAILED: {e}. Still unprotected, will retry "
                  f"next cycle.")
            send_alert(f"URGENT: {coin} has an open position with NO live stop-loss, and "
                       f"an automatic SL placement attempt just FAILED: {e}. Still "
                       f"unprotected -- check Hyperliquid directly.")
            adopted.append({"ticker": ticker, "coin": coin, "action": "sl-failed"})
            continue
        sl_oids = _order_oids(sl_resp)
        sl_oid = sl_oids[0] if sl_oids else None

        if strategy == "meanrevert":
            tp1_sz = broker.round_size(coin, sz / 2)
            tp2_sz = round(sz - tp1_sz, 10)
        else:
            tp1_sz, tp2_sz = sz, 0.0   # momentum: single TP leg, full size
        tp_note, tp1_oid, tp2_oid = "", None, None
        try:
            tp1_resp = _retry(lambda: broker.take_profit(coin, not is_buy, tp1_sz, tp1_px))
            tp1_oids = _order_oids(tp1_resp)
            tp1_oid = tp1_oids[0] if tp1_oids else None
            if strategy == "meanrevert":
                tp2_resp = _retry(lambda: broker.take_profit(coin, not is_buy, tp2_sz, tp2_px))
                tp2_oids = _order_oids(tp2_resp)
                tp2_oid = tp2_oids[0] if tp2_oids else None
        except Exception as e:
            tp_note = f" (TP attach failed, SL is still live: {e})"

        row_status = "TP_FAILED" if tp_note else "PLACED"
        if (already_tracked and log_df.loc[tracked_rows_by_coin[coin]].get("status") == "SL_ONLY"
                and log_df.loc[tracked_rows_by_coin[coin]].get("tranche2_status") == "RESTING"):
            # Keep SL_ONLY while a tranche-2 add is still resting (2026-10-06, live kBONK):
            # reconcile_tranches() only manages SL_ONLY rows -- flipping to PLACED orphaned
            # the add, which outlived the position as a naked, non-reduce-only SELL.
            row_status = "SL_ONLY"
        if already_tracked:
            print(f"  {coin}: TRACKED position had NO live protection -- re-protected with "
                  f"fresh SL ${sl_px:,.4g}{tp_note} [{strategy}]{ambiguous_note}.")
            send_alert(f"{coin} (a position this bot was already tracking) had NO live "
                       f"stop-loss -- placed a fresh protective SL at ${sl_px:,.4g}{tp_note} "
                       f"[{strategy}]{ambiguous_note}.")
            idx = tracked_rows_by_coin[coin]
            log_df.loc[idx, ["sl1", "tp1", "tp2", "tp1_sz", "tp2_sz", "sl_oid", "tp1_oid", "tp2_oid",
                              "status", "detail"]] = [
                sl_px, tp1_px, tp2_px if strategy == "meanrevert" else None,
                tp1_sz, tp2_sz if strategy == "meanrevert" else None,
                sl_oid, tp1_oid, tp2_oid if strategy == "meanrevert" else None,
                row_status, f"re-protected: had lost live protection, fresh SL+TP placed{tp_note}{ambiguous_note}",
            ]
            updated_any = True
            adopted.append({"ticker": ticker, "coin": coin, "action": "re-protected"})
        else:
            print(f"  {coin}: untracked position had NO live protection -- placed fresh "
                  f"SL ${sl_px:,.4g}{tp_note} [{strategy}]{ambiguous_note}.")
            send_alert(f"{coin} was found with NO live stop-loss (opened/resized outside "
                       f"the bot) -- placed a fresh protective SL at ${sl_px:,.4g}{tp_note} "
                       f"[{strategy}]{ambiguous_note}.")
            new_rows.append({
                "timestamp": _utc_now_naive().isoformat(), "mode": "LIVE", "ticker": ticker,
                "coin": coin, "direction": pos["side"], "leverage": leverage,
                "entry_price": entry_px, "size": sz, "sl1": sl_px,
                "tp1": tp1_px, "tp2": tp2_px if strategy == "meanrevert" else None,
                "tp1_sz": tp1_sz, "tp2_sz": tp2_sz if strategy == "meanrevert" else None,
                "status": row_status, "closed": False, "sl_oid": sl_oid,
                "tp1_oid": tp1_oid, "tp2_oid": tp2_oid if strategy == "meanrevert" else None,
                "strategy": strategy, "origin": "adopted",
                "detail": f"adopted: had no live protection, fresh SL+TP placed{tp_note}{ambiguous_note}",
            })
            adopted.append({"ticker": ticker, "coin": coin, "action": "protected"})

    # Prune the grace-period memory: drop anything no longer an open position
    # (closed) or now claimed by a sibling -- a coin actually adopted
    # this cycle is harmless to leave in here too, since already_tracked will
    # be True for it from now on and the grace-period branch above is only
    # ever reached when NOT already_tracked.
    adoption_candidates = {c: ts for c, ts in adoption_candidates.items()
                            if c in open_positions and c not in scout_owned_coins
                            and c not in other_profile_owned_coins}
    _save_adoption_candidates_state(adoption_candidates)

    # Save order matters: updates must land BEFORE _append_log's own fresh
    # _load_log() call below, or they'd be silently overwritten by a stale
    # on-disk read.
    if updated_any:
        _save_log(log_df)
    if new_rows:
        _append_log(new_rows)
    return adopted


STOP_COVERAGE_ALERT_TOLERANCE_PCT = 0.02   # a gap this small (or a repeat gap that hasn't grown
                            # by more than this) doesn't alert -- absorbs lot-size rounding noise
                            # (broker.round_size floors to the coin's own lot size, so a resting
                            # order can be a fraction of a lot short of the exact live position
                            # size for entirely benign reasons) without needing an exact match.


# Manual-trading tilt alerts (2026-10-23, user chose "alerts only" after the
# ZEC 10/21 replay: -$310 in one day from manual shorts into a rally -- re-
# shorted 47s after a stop, scaled to $6.9k, flipped long $8.2k at the top).
# Alerts only: never places, cancels, resizes or closes anything (manual/
# adopted positions are never force-closed -- see MEMORY).
TILT_REENTRY_MINUTES = 30          # manual open on a coin this soon after its stop fired
TILT_MAX_GROSS_X = 3.0             # account gross notional / equity (the bot's own cap is 3x,
                                   # so only manual size can push past it)
TILT_DAILY_LOSS_PCTS = (0.05, 0.10)   # realized (closedPnl - fees) since 00:00 UTC, % of equity
TILT_ORDER_CACHE_S = 300
_tilt_seen = set()
_tilt_order_cache = {"ts": 0.0, "kinds": {}}


def _order_kinds(broker):
    """oid -> orderType/tif from historicalOrders, cached TILT_ORDER_CACHE_S.
    userFills carries no order type; this is how a fill is told apart as
    the user's web-UI market order ("Market"/"FrontendMarket") or a stop."""
    if time.time() - _tilt_order_cache["ts"] > TILT_ORDER_CACHE_S:
        hist = broker.info.historical_orders(broker.account_address)
        _tilt_order_cache["kinds"] = {h["order"]["oid"]: (str(h["order"].get("orderType")), str(h["order"].get("tif")))
                                      for h in hist}
        _tilt_order_cache["ts"] = time.time()
    return _tilt_order_cache["kinds"]


# 2026-10-23: LLM advisor revived SHADOW-ONLY. It never had a grading period
# (it sized trades x0.6-1.3 from day one), and its key had silently died ~9/15.
# The verdict is logged (lt_llm_mult = what it WOULD have applied, plus
# llm_advisor_usage_log.csv); size is untouched until it's graded. Flip to
# False only after a review shows its verdicts separate winners from losers.
LLM_ADVISOR_SHADOW = True


def _llm_size_mult(llm_result, ticker, coin, base_row):
    """Size multiplier to actually apply from the advisor's combined verdict:
    1.0 in shadow mode, the advisor's own multiplier otherwise."""
    mult = llm_result["conviction_mult"]
    base_row["lt_llm_mult"] = mult
    base_row["lt_llm_applied"] = not LLM_ADVISOR_SHADOW
    if llm_result["active"]:
        tag = "[shadow-llm] WOULD apply" if LLM_ADVISOR_SHADOW else "LLM advisor"
        print(f"  {ticker} ({coin}): {tag} x{mult:.2f} -- {llm_result['reasoning']}"
              + (" (logged only, size unchanged)" if LLM_ADVISOR_SHADOW else ""))
    return 1.0 if LLM_ADVISOR_SHADOW else mult


def check_manual_tilt(broker, open_positions, live=True, now_ms=None):
    """Prints (and Telegrams when live) once per event: a manual re-entry
    within TILT_REENTRY_MINUTES of that coin's stop firing, account gross
    above TILT_MAX_GROSS_X x equity, and each TILT_DAILY_LOSS_PCTS step of
    realized loss since 00:00 UTC. Never raises."""
    def say(key, msg):
        if key in _tilt_seen:
            return
        _tilt_seen.add(key)
        print(f"  [tilt] {msg}")
        if live:
            send_alert(f"[tilt] {msg}")

    try:
        now_ms = now_ms or int(time.time() * 1000)
        equity = broker.get_equity()
        if not equity or equity <= 0:
            return
        gross = sum(abs(p.get("position_value") or 0.0) for p in open_positions.values())
        if gross > TILT_MAX_GROSS_X * equity:
            top = sorted(open_positions.items(), key=lambda kv: -abs(kv[1].get("position_value") or 0.0))[:3]
            say(("gross", now_ms // 3_600_000),
                f"open size ${gross:,.0f} = {gross / equity:.1f}x equity (${equity:,.0f}); bot's own cap is "
                f"{TILT_MAX_GROSS_X:.0f}x. Largest: " + ", ".join(f"{c} ${abs(p['position_value']):,.0f}" for c, p in top))

        day_start = now_ms - now_ms % 86_400_000
        start = min(day_start, now_ms - (TILT_REENTRY_MINUTES + 5) * 60_000)
        fills = broker.info.user_fills_by_time(broker.account_address, start, now_ms) or []
        kinds = _order_kinds(broker)

        realized = sum(float(f.get("closedPnl") or 0) - float(f.get("fee") or 0)
                       for f in fills if f["time"] >= day_start)
        for pct in TILT_DAILY_LOSS_PCTS:
            if realized <= -pct * equity:
                say(("daily", day_start, pct),
                    f"realized ${realized:,.2f} today (UTC) = {realized / equity:.1%} of equity -- past the "
                    f"{pct:.0%} line. Consider stopping manual trades for the day.")

        window = TILT_REENTRY_MINUTES * 60_000
        stops = [f for f in fills if f["dir"].startswith("Close")
                 and "Stop" in kinds.get(f["oid"], ("", ""))[0]]
        for s in stops:
            later = [f for f in fills if f["coin"] == s["coin"] and f["dir"].startswith("Open")
                     and s["time"] < f["time"] <= s["time"] + window
                     and kinds.get(f["oid"]) == ("Market", "FrontendMarket")]
            if not later:
                continue
            first = min(later, key=lambda f: f["time"])
            notional = sum(float(f["sz"]) * float(f["px"]) for f in later)
            secs = (first["time"] - s["time"]) / 1000
            when = f"{secs:.0f}s" if secs < 120 else f"{secs / 60:.0f} min"
            say(("reentry", s["coin"], first["oid"]),   # one stop often fills in pieces -- key on the re-entry
                f"{s['coin']}: manual re-entry {when} after its stop fired at {float(s['px']):,.6g} "
                f"(${notional:,.0f} so far). On 10/21 this pattern cost -$310 on ZEC.")
    except Exception as e:
        print(f"  [tilt] check skipped (non-fatal, nothing touched): {e}")


def check_stop_coverage_gaps(open_positions, open_orders, live=True, broker=None, hands_off_coins=()):
    """
    hands_off_coins (2026-11-03): manual positions with a user-placed SL/TP
    (manual_trade_guard) are skipped entirely -- no auto-cover, no alert.

    Alerts (send_alert -> Telegram, if configured) the moment a live
    position's resting protective orders don't cover its full size.

    2026-09-22, direct response to two real, confirmed same-day losses:
    BCH (-$20.87) and XRP (-$10.11), both the identical shape -- a manual
    market add grew a bot-tracked position well past what its own stop was
    ever sized for. Neither was caught by adopt_unprotected_positions()'s
    own existing check (`if already_tracked and existing: continue`,
    where `existing` is just "at least one resting order of any size on
    this coin") -- that check only ever verified a protective order
    EXISTS, never that its SIZE still covers the CURRENT position. Both
    trades had a real, live stop resting the entire time (for the bot's
    own original tranche), so `existing` was always truthy and neither
    ever tripped adopt_unprotected_positions()'s "NO live stop-loss"
    alert -- the uncovered portion (BCH: 0.934 of 1.384; XRP: 170 of 190)
    rode with zero protection until something else closed it, worse,
    later. This is deliberately a SEPARATE, narrower check rather than a
    change to `existing`'s own definition there: that function's job is
    "make sure SOME protection exists and attribute/size it," or auto-
    escalate to placing a hard-fought first SL. Silently WIDENING an
    order that's already resting is a different, riskier call this
    function does not make for you (which strategy's distances apply to
    the extra size? at what price?) -- it only makes the gap loud and
    immediate, exactly what was asked for; a human (or a follow-up,
    separately reviewed change) decides what to do about it.

    Checked against every OPEN POSITION on the account directly from
    Hyperliquid's own state, not the log -- deliberately: this same
    session already found the log's own bookkeeping unreliable once a
    manual fill is involved (see live_orders_log.csv's ETH double-count
    bug, fixed 2026-09-21). `open_orders` is expected fresh (this cycle's,
    post-management) -- a stale snapshot from earlier in the cycle could
    still show an order that's since been cancelled/replaced.

    Rate-limited via STOP_COVERAGE_ALERT_STATE_PATH: alerts once per coin
    when a gap first appears or grows by more than STOP_COVERAGE_ALERT_
    TOLERANCE_PCT since the last alert -- not every single cycle for an
    unchanged, already-known gap (this runs every ~6min; nobody wants a
    Telegram message that often for the same fact) -- and clears once the
    gap resolves, so a LATER recurrence alerts fresh rather than staying
    silently suppressed by a stale state entry forever.
    """
    state = _load_stop_coverage_alert_state()
    changed = False
    seen_coins = set()
    for coin, pos in open_positions.items():
        sz = abs(pos.get("szi", 0))
        if sz <= 0:
            continue
        seen_coins.add(coin)
        if coin in hands_off_coins:
            continue   # manual trade with the user's own SL/TP -- leave as is
        coin_orders = [o for o in open_orders if o.get("coin") == coin and o.get("reduceOnly")]
        # A position stop (UI position panel, isPositionTpsl) rests with sz 0 but
        # closes the whole position -- counts as full cover (2026-11-06, BTC:
        # read as 0, so auto-cover stacked a bot stop on the user's own).
        stop_sz = sum(sz if o.get("isPositionTpsl") else float(o.get("sz", 0) or 0)
                      for o in coin_orders if "Stop" in o.get("orderType", ""))
        key = f"{coin}:stop"

        # Retire our own auto-cover patches once the other stops cover the
        # full position on their own (2026-10-29, live USELESS/PENDLE/HYPE: a
        # tranche-2 fill was patched at tranche 1's trigger, then
        # reconcile_tranches() placed the full-size re-centered stop and
        # cancelled only sl_oid -- the patch stayed resting, TIGHTER than the
        # real stop, set to close half the position early). Only oids this
        # function placed are ever touched, never a manual stop.
        patch_key = f"{coin}:autocover"
        patch_oids = {int(o) for o in state.get(patch_key, [])}
        if patch_oids:
            live_patches = [o for o in coin_orders if "Stop" in o.get("orderType", "")
                            and int(o.get("oid", -1)) in patch_oids]
            patch_sz = sum(float(o.get("sz", 0) or 0) for o in live_patches)
            if live_patches and live and broker is not None \
                    and sz - (stop_sz - patch_sz) <= sz * STOP_COVERAGE_ALERT_TOLERANCE_PCT:
                # A failed cancel keeps its oid tracked (retried next cycle) --
                # _cancel_superseded_order() never raises, so forgetting the oid
                # on failure would leave the tighter patch resting, untracked.
                # One that's really gone drops out of coin_orders next cycle.
                cancelled = []
                for o in live_patches:
                    try:
                        broker.cancel_order(coin, int(o["oid"]))
                        cancelled.append(o)
                    except Exception as e:
                        print(f"  !! {coin}: cancel of auto-cover patch stop {o['oid']} failed ({e}) -- "
                              f"still tracked, retrying next cycle.")
                if cancelled:
                    print(f"  {coin}: full-size stop now resting -- removed {len(cancelled)} auto-cover "
                          f"patch stop(s).")
                stop_sz -= sum(float(o.get("sz", 0) or 0) for o in cancelled)
                live_patches = [o for o in live_patches if o not in cancelled]
            remaining = sorted(int(o["oid"]) for o in live_patches)
            if set(remaining) != patch_oids:
                if remaining:
                    state[patch_key] = remaining
                else:
                    state.pop(patch_key, None)
                changed = True

        uncovered = sz - stop_sz
        if uncovered <= sz * STOP_COVERAGE_ALERT_TOLERANCE_PCT:
            if key in state:
                del state[key]
                changed = True
            continue
        # AUTO-COVER (2026-10-07, explicit user request after a manual 407 XLM
        # add rode with no stop): when the position HAS a stop but it's too
        # small, add a SECOND reduce-only stop for the uncovered size at the
        # existing stop's trigger (the most protective one if several) --
        # adding, never cancel/replace, so protection never dips. A position
        # with NO stop at all is left to adopt_unprotected_positions().
        stops = [o for o in coin_orders if "Stop" in o.get("orderType", "") and o.get("triggerPx")]
        if live and broker is not None and stops:
            is_long = pos.get("szi", 0) > 0
            trig = (max if is_long else min)(float(o["triggerPx"]) for o in stops)
            try:
                add_sz = broker.round_size(coin, uncovered)
                if add_sz > 0:
                    resp = _retry(lambda: broker.stop_loss(coin, not is_long, add_sz, trig))   # closing a long = sell
                    errors = _order_errors(resp)
                    if errors:
                        raise RuntimeError("; ".join(errors))
                    msg = (f"{coin}: stop covered only {stop_sz:g} of {sz:g} -- added a stop for the "
                           f"uncovered {add_sz:g} at the existing trigger ${trig:,.6g}.")
                    print(f"  !! {msg}")
                    send_alert(msg)
                    new_oids = _order_oids(resp)
                    if new_oids:
                        state[patch_key] = sorted({int(o) for o in state.get(patch_key, [])} | {int(o) for o in new_oids})
                        changed = True
                    if key in state:
                        del state[key]
                        changed = True
                    continue
            except Exception as e:
                print(f"  !! {coin}: auto-cover of the {uncovered:g} uncovered FAILED ({e}) -- alerting instead.")
        last = state.get(key)
        if last is not None and uncovered <= last * (1 + STOP_COVERAGE_ALERT_TOLERANCE_PCT):
            continue   # already alerted for a gap this size -- nothing materially new
        msg = (f"URGENT: {coin} position size {sz:g} but resting stop(s) only cover "
               f"{stop_sz:g} -- {uncovered:g} ({uncovered / sz:.0%} of the position) has NO "
               f"stop-loss. Check Hyperliquid directly.")
        print(f"  !! {msg}")
        if live:
            send_alert(msg)
        state[key] = uncovered
        changed = True

    for key in list(state):
        if key.split(":", 1)[0] not in seen_coins:
            del state[key]
            changed = True
    if changed:
        _save_stop_coverage_alert_state(state)


def _retry(fn, attempts=3, delay=2):
    """A transient API hiccup shouldn't be the difference between a
    protected and an unprotected live position -- retry a few times
    before giving up."""
    last_exc = None
    for attempt in range(1, attempts + 1):
        try:
            return fn()
        except Exception as e:
            last_exc = e
            if attempt < attempts:
                time.sleep(delay)
    raise last_exc


def _order_errors(response):
    """Hyperliquid can reject a request two different ways, and BOTH must be
    caught or a rejected order gets logged as a success:
      1. Top-level 'status': 'err' with a plain string message (e.g. 'User
         or API Wallet 0x... does not exist' -- an unauthorized/unregistered
         signing key). This shape has no ["data"]["statuses"] at all --
         response["response"] is a STRING, not a dict, so indexing into it
         raises TypeError. A previous version of this function treated that
         TypeError as "unexpected shape, assume no errors," which silently
         logged a completely unplaced order as PENDING (caught for real: an
         agent-wallet authorization failure did exactly this before this
         check existed).
      2. Top-level 'status': 'ok' while still rejecting individual orders
         within it (e.g. 'Order must have minimum value of $10') -- not a
         Python exception either.
    Returns a list of error strings (empty if the request and every order
    within it actually succeeded)."""
    if isinstance(response, dict) and response.get("status") == "err":
        return [str(response.get("response", "unknown top-level rejection"))]
    try:
        statuses = response["response"]["data"]["statuses"]
    except (KeyError, TypeError):
        return []   # unexpected shape -- can't confirm errors, let the caller's own checks (e.g. position/order lookup) be the real source of truth
    return [s["error"] for s in statuses if isinstance(s, dict) and "error" in s]


def _order_oids(response) -> list:
    """Extracts the oid from every order status in a response ('resting'
    for a still-open order, 'filled' for one that matched immediately) --
    used to recover the SL leg's oid from a bracket_entry response (so it
    can later be cancelled and replaced) and tranche 2's oid from a
    limit_entry response (so it can be cancelled if the original SL fires
    first). Returns [] on an unexpected shape rather than raising --
    losing an oid means a later cancel attempt fails loudly instead of
    silently, which is preferable to guessing a wrong oid."""
    try:
        statuses = response["response"]["data"]["statuses"]
    except (KeyError, TypeError):
        return []
    oids = []
    for s in statuses:
        if not isinstance(s, dict):
            continue
        for key in ("resting", "filled"):
            if key in s and "oid" in s[key]:
                oids.append(s[key]["oid"])
    return oids


def resolve_coin(ticker, dl, broker):
    symbol = dl.SYMBOLS.get(ticker) or dl.COMMON_SYMBOLS.get(ticker)
    if not symbol:
        return None
    naive_coin = symbol.split("/")[0]   # "BTC/USDC:USDC" -> "BTC"
    try:
        # ccxt's unified symbol and Hyperliquid's own native coin name can
        # differ in case (e.g. ccxt's "KBONK" vs Hyperliquid's "kBONK") --
        # resolve against Hyperliquid's real asset map so every downstream
        # call (leverage, entry, SL, TP) uses a name that actually exists.
        return broker.resolve_native_coin(naive_coin)
    except KeyError:
        return None




MIN_ENTRY_24H_VOLUME_USD = 3_000_000    # 2026-10-20: lowered from $10M. In a quiet tape only ~20
                            # of 234 perps cleared $10M (DOGE/LINK/AVAX/LTC all under), and
                            # entries fell to 1/day then 0 -- every candidate skipped. The $10M
                            # case was mostly GRIFFAIN: ex-GRIFFAIN, the <$10M bucket was ~79
                            # trips / -$11 (-$0.14/trade), no worse than the bigger buckets.
                            # $3M still excludes GRIFFAIN-class coins.
                            # Original 2026-10-09 rationale: no NEW entries on coins trading less than
                            # this per day (every strategy). Bot-only round trips since 9/16 by
                            # the coin's 24h volume: <$10M 83 trips -$93.81 (-$1.13/trade);
                            # $10-30M 33 trips -$14.68; >$30M 14 trips -$12.23. GRIFFAIN ($1.3M/day)
                            # alone cost -$83 over 4 trips 10/6-10/9. (Volume bucket uses current
                            # volume as a proxy for volume at entry.) Existing positions unaffected.
_VOLUME_CACHE = {"ts": 0.0, "vol": {}}


def _liquidity_skip_reason(broker, coin):
    """Reason string if `coin`'s 24h notional volume is below
    MIN_ENTRY_24H_VOLUME_USD, else None. One metaAndAssetCtxs call, cached
    5 min. Fails OPEN (None) if volume can't be fetched -- never blocks over a
    data hiccup."""
    try:
        if time.time() - _VOLUME_CACHE["ts"] > 300:
            meta, ctxs = broker.info.meta_and_asset_ctxs()
            _VOLUME_CACHE["vol"] = {u["name"]: float(c.get("dayNtlVlm") or 0)
                                    for u, c in zip(meta["universe"], ctxs)}
            _VOLUME_CACHE["ts"] = time.time()
        vol = _VOLUME_CACHE["vol"].get(coin)
    except Exception:
        return None
    if vol is not None and vol < MIN_ENTRY_24H_VOLUME_USD:
        return (f"24h volume ${vol / 1e6:.1f}M below the ${MIN_ENTRY_24H_VOLUME_USD / 1e6:.0f}M "
                f"liquidity floor")
    return None


# Meanrevert 4h trend filter (2026-11-12, user OK'd after replay): no meanrevert
# LONG while price is below the 4h EMA50, no SHORT while above. Replay of 115
# meanrevert setups 10/9-11/12 (23 executed + 92 skipped episodes, 15m bars,
# live trailing stop): with-trend +0.11R/trade (n=23), against-trend -0.18R
# (n=92, 90% CI -0.31..-0.06); held for executed and skipped, and both halves.
# The same split on the 1h EMA50 showed nothing (slightly the wrong way).
# Re-checked 2026-11-13 on post-reset setups only (since CLEAN_DATA_START, 53
# setups): with-trend +0.34R/trade (n=11, 90% CI +0.26..+0.41), against-trend
# -0.05R (n=42). The direction is the same but the sample is small, so re-check
# once ~30 live trades have gone through the filter.
MEANREVERT_TREND_FILTER = True
MEANREVERT_TREND_EMA = 50
_TREND_CACHE = {}   # symbol -> (fetched_at, side)


def _trend_side_4h(symbol):
    """+1 if the latest price is above the 4h EMA50, -1 if below, None if
    unknown. 1h bars resampled to 4h (the last 4h bucket is the one in
    progress, as in the replay). Cached 10 min per symbol."""
    hit = _TREND_CACHE.get(symbol)
    if hit and time.time() - hit[0] < 600:
        return hit[1]
    side = None
    try:
        df = fetch_intraday(symbol, interval="1h", limit=1000)
        if df is not None and len(df):
            c = df["close"].resample("4h").last().dropna()
            if len(c) >= 2 * MEANREVERT_TREND_EMA:
                ema = c.ewm(span=MEANREVERT_TREND_EMA, adjust=False).mean()
                side = 1 if c.iloc[-1] > ema.iloc[-1] else -1
    except Exception:
        side = None
    _TREND_CACHE[symbol] = (time.time(), side)
    return side


def _trend_skip_reason(symbol, direction):
    """Reason string if a meanrevert `direction` trade would go against the 4h
    trend, else None. Fails OPEN (None) when the trend can't be computed."""
    if not MEANREVERT_TREND_FILTER or not symbol or direction not in ("LONG", "SHORT"):
        return None
    side = _trend_side_4h(symbol)
    if side is None:
        return None
    if direction == "LONG" and side < 0:
        return f"trend filter: LONG against the 4h downtrend (price below 4h EMA{MEANREVERT_TREND_EMA})"
    if direction == "SHORT" and side > 0:
        return f"trend filter: SHORT against the 4h uptrend (price above 4h EMA{MEANREVERT_TREND_EMA})"
    return None


def _meanrevert_symbol(ticker, dl, coin):
    if not MEANREVERT_TREND_FILTER:
        return None
    return ((getattr(dl, "SYMBOLS", None) or {}).get(ticker)
            or (getattr(dl, "COMMON_SYMBOLS", None) or {}).get(ticker)
            or (f"{coin}/USDC:USDC" if coin else None))


def _process_ticker(plan, broker, dl, mode, args, open_positions, resting_coins, live_mids=None):
    """One ticker's full order-placement flow, from coin resolution
    through logging. Returns the log row dict for this ticker. Any
    unhandled exception propagates to the caller, which isolates it to
    this ticker only -- see the try/except around this call in
    run_once().

    live_mids: {coin: float} from broker.get_live_mids(), fetched ONCE per
    cycle by the caller (not once per ticker) -- see MAX_ANCHOR_DIVERGENCE_PCT.
    Defaults to None/{} so this function still works standalone (e.g. tests)
    exactly as before this feature, just without the freshness upgrade."""
    ticker = plan["ticker"]
    coin = resolve_coin(ticker, dl, broker)
    if coin is not None and isinstance(plan.get("sl1"), (int, float)):
        try:
            nudged = broker.nudge_stop_away_from_round_number(coin, plan["sl1"], plan["direction"] == "LONG")
            nudged = _clamp_nudged_stop_to_strategy_cap(plan["entry"], nudged, plan["direction"] == "LONG",
                                                         "meanrevert", plan.get("signal_type"))
            if nudged != plan["sl1"]:
                print(f"  {ticker} ({coin}): stop nudged ${plan['sl1']:,.6g} -> ${nudged:,.6g} "
                      f"(too close to a round-number level -- avoiding a common stop-hunt target).")
                plan["sl1"] = nudged
        except Exception:
            pass   # never let this cosmetic safety nudge break a real entry
    ml = plan.get("ml")
    bd = plan.get("bayes_detect")
    base_row = {"timestamp": _utc_now_naive().isoformat(), "mode": mode, "ticker": ticker,
                 "coin": coin, "direction": plan["direction"], "leverage": plan["leverage"],
                 "entry_price": plan["entry"], "sl1": plan["sl1"],
                 "tp1": plan["tp1"], "tp2": plan["tp2"], "strategy": "meanrevert", "origin": "bot_entry",
                 "regime": plan.get("regime"), "conviction": plan.get("conviction"),
                 "fc_source": plan.get("fc_source"), "fc_total": plan.get("fc_total"),
                 "fc_v2": plan.get("fc_v2"),
                 "ml_signal": ml["signal"] if ml else None,
                 "ml_confidence": ml["confidence"] if ml else None,
                 "bayes_signal": bd["signal"] if bd else None,
                 "bayes_confidence": bd["confidence"] if bd else None,
                 # Directional string (LONG/SHORT), not the raw boolean plan["quantile_signal"] --
                 # matches ml_signal/bayes_signal's convention so 29_live_accuracy_check.py's
                 # existing grade_pending() comparison pattern (row["X_signal"] == "LONG") works unchanged.
                 "quantile_signal": plan["direction"] if plan.get("quantile_signal") else None,
                 **_layer_trace_cols(plan)}

    if coin is None:
        print(f"  {ticker}: no Hyperliquid symbol mapping — skipping.")
        return {**base_row, "size": 0, "status": "SKIPPED", "detail": "no coin mapping"}

    if coin in open_positions:
        print(f"  {ticker} ({coin}): position already open on Hyperliquid — skipping (no duplicate entry).")
        return {**base_row, "size": 0, "status": "SKIPPED", "detail": "position already open"}
    liq_reason = _liquidity_skip_reason(broker, coin)
    if liq_reason:
        print(f"  {ticker} ({coin}): {liq_reason} -- skipping.")
        return {**base_row, "size": 0, "status": "SKIPPED", "detail": liq_reason}

    if coin in resting_coins:
        print(f"  {ticker} ({coin}): already has a resting entry bracket — skipping (no duplicate order).")
        return {**base_row, "size": 0, "status": "SKIPPED", "detail": "bracket entry already resting"}

    # Loaded ONCE and passed to all three risk_guards.py calls below (2026-
    # 09-11, side effect of that extraction) -- each guard used to
    # independently re-read live_orders_log.csv from disk when called
    # without an explicit log_df, three reads per ticker instead of one.
    guard_log_df = _load_log()

    cooldown_blocked, cooldown_reason = _check_cooldown_guard(coin, "meanrevert", guard_log_df)
    if cooldown_blocked:
        print(f"  {ticker} ({coin}): cooldown active -- {cooldown_reason} -- skipping.")
        return {**base_row, "size": 0, "status": "SKIPPED", "detail": f"cooldown: {cooldown_reason}"}

    guard_blocked, guard_reason = _check_loss_streak_guard(coin, "meanrevert", guard_log_df)
    if guard_blocked:
        print(f"  {ticker} ({coin}): loss-streak guard active -- {guard_reason} -- skipping.")
        return {**base_row, "size": 0, "status": "SKIPPED", "detail": f"loss-streak guard: {guard_reason}"}

    # 2026-11-21 guards (see entry_guards.py). One-per-signal (2026-11-26) also covers
    # meanrevert: its signals are now judged on yesterday's CLOSED bar, so they stay on
    # all day like daily_breakout's; the replay takes one entry per signal.
    for _gname, (_blocked, _why) in (
            ("one-per-signal", entry_guards.check_daily_signal_once(
                coin, plan["direction"], None, guard_log_df, strategy="meanrevert",
                include_shadow=bool(getattr(args, "shadow", False)))),
            ("squeeze", entry_guards.check_spike_squeeze(coin, plan["direction"])),
            ("chop", entry_guards.check_chop_er(coin, plan["direction"]))):
        if _blocked:
            print(f"  {ticker} ({coin}): {_gname} guard -- {_why} -- skipping.")
            return {**base_row, "size": 0, "status": "SKIPPED", "detail": f"{_gname} guard: {_why}"}

    trend_reason = _trend_skip_reason(_meanrevert_symbol(ticker, dl, coin), plan["direction"])
    if trend_reason:
        print(f"  {ticker} ({coin}): {trend_reason} -- skipping.")
        return {**base_row, "size": 0, "status": "SKIPPED", "detail": trend_reason}

    is_buy = plan["direction"] == "LONG"
    kelly_mult = _kelly_size_multiplier(coin, "meanrevert", guard_log_df)
    base_row["lt_kelly_mult"] = kelly_mult
    if kelly_mult != 1.0:
        print(f"  {ticker} ({coin}): fractional-Kelly sizing x{kelly_mult:.2f} "
              f"(historical bot-only edge on this coin/strategy).")

    llm_ctx = {"strategy": "meanrevert", "conviction_score": plan.get("conviction"),
               "regime": plan.get("regime"), "forecast_total": plan.get("fc_total"),
               "entry": plan.get("entry"), "stop_loss": plan.get("sl1"), "take_profit": plan.get("tp1")}
    llm_ctx.update(llm_advisor.quantile_levels_context(coin, plan.get("entry")))   # context only, {} if stale
    news_sig = news_feed.get_position_news_signal(ticker, plan["direction"])
    if news_sig.get("adverse"):
        # Entry/exit consistency (2026-10-07): manage_open_positions() force-closes
        # a position on adverse news, so entering INTO adverse news just buys a
        # forced close on the next pass (PENDLE was entered and force-closed 3x,
        # ~2h apart = the cooldown, on 10/7). Skip instead.
        print(f"  {ticker} ({coin}): adverse news for a {plan['direction']} -- {news_sig['reason']} "
              f"-- skipping (would be force-closed on the next management pass).")
        return {**base_row, "size": 0, "status": "SKIPPED",
                "detail": f"adverse news: {news_sig['reason']}"}
    if news_sig.get("reason"):
        llm_ctx["live_news_or_whale_signal"] = news_sig["reason"]
    llm_conviction = llm_advisor.get_llm_conviction_adjustment(ticker, plan["direction"], llm_ctx)
    llm_bear_case = llm_advisor.get_llm_bear_case_check(ticker, plan["direction"], llm_ctx)
    llm_mult = _llm_size_mult(llm_advisor.combine_lenses(llm_conviction, llm_bear_case), ticker, coin, base_row)

    sz = broker.round_size(coin, plan["shares"] * kelly_mult * llm_mult)
    if sz <= 0:
        print(f"  {ticker} ({coin}): computed size rounds to 0 — skipping.")
        return {**base_row, "size": 0, "status": "SKIPPED", "detail": "size rounds to 0"}

    # plan["entry"] can be up to 12h stale (data_loader's daily-bar cache) --
    # use the live mid as the anchor when we have one, falling back to
    # plan["entry"] unchanged if the bulk fetch missed this coin. A big
    # enough drift means Script 17's SL/TP model (built off the SAME stale
    # anchor) is likely stale too -- skip rather than trade a mismatched
    # risk profile, instead of quietly widening the tolerance band around it.
    live_px = (live_mids or {}).get(coin)
    if live_px and abs(live_px - plan["entry"]) / plan["entry"] > MAX_ANCHOR_DIVERGENCE_PCT:
        divergence = abs(live_px - plan["entry"]) / plan["entry"]
        print(f"  {ticker} ({coin}): live price diverged {divergence:.1%} from plan anchor "
              f"(${plan['entry']:,.4g} -> ${live_px:,.4g}) — SL/TP model likely stale, skipping.")
        return {**base_row, "size": 0, "status": "SKIPPED",
                "detail": f"live price diverged {divergence:.1%} from plan anchor -- SL/TP model likely stale"}
    anchor_px = live_px if live_px else plan["entry"]

    # Willing to rest at up to ENTRY_PRICE_TOLERANCE worse than the
    # anchor (buy higher / sell lower), not just at-or-better against a
    # reference price that's already stale by execution time. Computed
    # before the notional check below, not just before submission -- this,
    # not plan["entry"], is the price actually sent to Hyperliquid. A
    # SHORT's tolerant price is LOWER than the anchor, so checking notional
    # against plan["entry"] alone can pass a trade whose real submitted
    # notional still falls under Hyperliquid's $10 minimum -- the exchange
    # then rejects it every single cycle (ERROR, not SKIPPED), since the
    # same stale-price check keeps passing identically each time.
    tolerant_entry_px = anchor_px * (1 + ENTRY_PRICE_TOLERANCE if is_buy
                                      else 1 - ENTRY_PRICE_TOLERANCE)

    # Tighten toward the real book when it's better than the worst-case
    # tolerance above -- never widens it, so fill probability never drops
    # versus before this. A failed/empty book (get_best_bid_ask returns
    # (None, None) on any error) silently falls back to the line above,
    # unchanged from today's behavior.
    bp = broker.get_book_pressure(coin)
    _log_book_pressure(ticker, coin, plan["direction"], bp, anchor_px)
    best_bid, best_ask = (bp["best_bid"], bp["best_ask"]) if bp else (None, None)
    if bp and bp["spread_pct"] > MAX_SPREAD_PCT:
        spread_pct = bp["spread_pct"]
        print(f"  {ticker} ({coin}): spread {spread_pct:.2%} exceeds {MAX_SPREAD_PCT:.1%} cap "
              f"(bid ${best_bid:,.6g} / ask ${best_ask:,.6g}) -- skipping, would eat the edge.")
        return {**base_row, "size": 0, "status": "SKIPPED",
                "detail": f"spread {spread_pct:.2%} exceeds {MAX_SPREAD_PCT:.1%} cap"}
    if is_buy and best_ask:
        tolerant_entry_px = min(tolerant_entry_px, best_ask * (1 + BOOK_PRICE_BUFFER))
    elif not is_buy and best_bid:
        tolerant_entry_px = max(tolerant_entry_px, best_bid * (1 - BOOK_PRICE_BUFFER))
    # LIVE 2026-09-30 (was logging-only): tighten further toward the size-
    # weighted micro-price -- see get_book_pressure()'s own docstring for
    # the formula/rationale. Bounded by construction: micro_price is
    # always BETWEEN best_bid and best_ask (a weighted average of the
    # two), so this can only bring tolerant_entry_px closer to whichever
    # side already bounds it just above, same "only ever tightens" shape,
    # never a worse price than that step already allows. Safe for a GTC
    # resting order (not an IOC needing to cross immediately) -- a
    # slightly better resting price just means it may take a bit longer
    # to fill, not that it can't.
    if bp and bp.get("micro_price"):
        if is_buy:
            tolerant_entry_px = min(tolerant_entry_px, bp["micro_price"])
        else:
            tolerant_entry_px = max(tolerant_entry_px, bp["micro_price"])
    stale_stop = _stale_stop_reason(is_buy, tolerant_entry_px, plan["entry"], plan.get("sl1"))
    if stale_stop:
        print(f"  {ticker} ({coin}): {stale_stop} -- skipping.")
        return {**base_row, "size": 0, "status": "SKIPPED", "detail": stale_stop}

    ob_mult = _orderbook_imbalance_size_multiplier(ticker, coin, plan["direction"], broker)
    base_row["lt_ob_mult"] = ob_mult
    if ob_mult < 1.0:
        sz = broker.round_size(coin, sz * ob_mult)
        print(f"  {ticker} ({coin}): order book leaning against this {plan['direction']} -- "
              f"size scaled x{ob_mult:.2f}.")
        if sz <= 0:
            return {**base_row, "size": 0, "status": "SKIPPED",
                    "detail": "size rounds to 0 after order book imbalance scaling"}

    notional = sz * tolerant_entry_px
    if notional < MIN_TRADE_NOTIONAL_FLOOR:
        print(f"  {ticker} ({coin}): notional ${notional:.2f} (at tolerant entry price) below "
              f"the ${MIN_TRADE_NOTIONAL_FLOOR:.0f} worth-doing floor — skipping.")
        return {**base_row, "size": 0, "status": "SKIPPED",
                "detail": f"notional ${notional:.2f} below ${MIN_TRADE_NOTIONAL_FLOOR:.0f} floor"}

    margin = notional / plan["leverage"]
    if margin < MIN_TRADE_MARGIN_FLOOR:
        rescued = _rescue_leverage_for_margin_floor(notional, plan["leverage"])
        if rescued is None:
            print(f"  {ticker} ({coin}): margin ${margin:.2f} (notional/leverage) below "
                  f"the ${MIN_TRADE_MARGIN_FLOOR:.0f} floor — skipping.")
            return {**base_row, "size": 0, "status": "SKIPPED",
                    "detail": f"margin ${margin:.2f} below ${MIN_TRADE_MARGIN_FLOOR:.0f} floor"}
        print(f"  {ticker} ({coin}): margin ${margin:.2f} below ${MIN_TRADE_MARGIN_FLOOR:.0f} floor -- "
              f"reducing leverage {plan['leverage']:.1f}x -> {rescued:.1f}x to clear it "
              f"(same risk -- stop distance/dollars-at-risk is unchanged, just less margin efficiency).")
        plan["leverage"] = rescued
        margin = notional / plan["leverage"]

    # Claim this coin in the SHARED resting_coins set the moment we commit to
    # entering it (2026-07-28 fix) -- open_positions/resting_coins are fetched
    # ONCE per cycle and reused unrefreshed across both this meanrevert loop
    # and the momentum loop that runs after it (run_once()). Without this,
    # a coin actionable in both strategies the same cycle could get a real
    # bracket entry placed twice (or once each direction), since neither loop
    # would have seen the other's in-flight entry. resting_coins is a set
    # object shared by reference with the caller, so this claim is visible to
    # every ticker processed after this one for the rest of the cycle.
    resting_coins.add(coin)

    # Cross-PROCESS mutex (2026-08-02) -- resting_coins above only protects
    # against a race WITHIN this one process; main/aggressive sharing one
    # real account are separate processes it can't see at all. Acquire the
    # lock, then re-check against a FRESH broker read (not the possibly-
    # minutes-stale open_positions/open_orders this cycle started with) --
    # closes the actual race window, where the other process placed and
    # filled an entry after this cycle's own snapshot was taken but before
    # this line. See _acquire_entry_lock()'s own docstring for the
    # confirmed real incident (ADA, $203 realized loss) this fixes.
    if args.live:
        if not _acquire_entry_lock(coin):
            print(f"  {ticker} ({coin}): another process is currently entering this coin — skipping this cycle.")
            return {**base_row, "size": 0, "status": "SKIPPED", "detail": "entry lock held by another process"}
        try:
            fresh_positions = broker.get_open_positions()
            fresh_orders = broker.get_open_orders()
        except Exception:
            fresh_positions, fresh_orders = open_positions, []   # can't refresh -- fall back to the cycle's own snapshot rather than block a legitimate entry
        if coin in fresh_positions or any(o.get("coin") == coin for o in fresh_orders):
            _release_entry_lock(coin)
            print(f"  {ticker} ({coin}): another process opened this coin moments ago — skipping.")
            return {**base_row, "size": 0, "status": "SKIPPED", "detail": "position opened by another process (race caught)"}

        # Hard per-coin concentration backstop (2026-08-02) -- see
        # _check_coin_concentration_cap()'s own docstring. Independent of
        # every check above; queries real broker state, not this file's
        # bookkeeping.
        try:
            real_equity = broker.get_equity()
        except Exception:
            real_equity = None
        cap_reason = _hard_exposure_cap_reason(broker, coin, notional, fresh_positions, real_equity, args.profile)
        if cap_reason:
            _release_entry_lock(coin)
            print(f"  {ticker} ({coin}): {cap_reason} — skipping.")
            return {**base_row, "size": 0, "status": "SKIPPED", "detail": cap_reason}

    try:
        return _place_ticker_entry(base_row, ticker, coin, plan, broker, args, is_buy, sz,
                                    tolerant_entry_px)
    finally:
        if args.live:
            _release_entry_lock(coin)


LAYER_TRACE_KEYS = ("conv_base", "ml_ran", "ml_weight", "ml_factor", "bayes_weight", "bayes_factor",
                    "control_weight", "control_factor", "macro_factor", "conv_final",
                    "hit_probability", "hit_prob_factor", "risk_scale")


def _layer_trace_cols(plan):
    """Flatten generate_plan()'s layer_trace into lt_* log columns
    (2026-10-05, architecture review #1). Logging only. Executor-side
    multipliers (lt_kelly_mult / lt_llm_mult / lt_ob_mult) are added to
    the same row by the caller as each one is computed, so a SKIPPED row
    records exactly the layers that had acted before it was rejected."""
    trace = plan.get("layer_trace") or {}
    return {f"lt_{k}": trace.get(k) for k in LAYER_TRACE_KEYS}


def _place_ticker_entry(base_row, ticker, coin, plan, broker, args, is_buy, sz, tolerant_entry_px):
    """The actual order-placement tail of _process_ticker(), factored out
    so the cross-process lock in the caller wraps it in a plain
    try/finally regardless of which of its several exit paths is taken.

    Bounded 2-tranche averaging: splits the SAME already risk-budgeted
    `sz` into two equal halves rather than committing it all at the
    original entry. Tranche 1 is submitted exactly as a normal single-
    entry trade (bracket_entry, protected by the ORIGINAL sl1 the instant
    it fills -- if tranche 2 never fills, tranche 1 alone is still fully
    protected). Tranche 2 is a separate, plain resting limit order at a
    worse, contingent price -- see reconcile_tranches() for what happens
    once its fate (filled / cancelled / never resting) is known. Falls
    back to today's exact single-entry behavior if the flag is off or the
    split would round to 0."""
    use_tranches = RISK_PROFILES[args.profile]["enable_tranche_averaging"]
    entry_sz = broker.round_size(coin, sz / 2) if use_tranches else sz
    if use_tranches and entry_sz <= 0:
        use_tranches = False
        entry_sz = sz

    tranche2_trigger_px = None
    if use_tranches:
        # Quantile-based (2026-09-14, live -- see _quantile_tranche2_target's
        # own comment). Falls back to the old halfway-to-stop formula on any
        # data problem, never blocks the entry.
        # From the real entry limit, not plan["entry"] (2026-10-30, TRX: the
        # plan's anchor was an hour-stale 0.3422 while the market was 0.3332,
        # so the "pullback" add sat ABOVE the market and filled 6s after
        # tranche 1 -- double size at once instead of an add on a dip).
        tranche2_trigger_px = _quantile_tranche2_target(ticker, plan["direction"], tolerant_entry_px, plan["sl1"])
        if tranche2_trigger_px is None:
            print(f"  {ticker}: no {QUANTILE_TRANCHE_LIVE_STEP:.0%} quantile level available -- skipping "
                  f"the tranche-2 add (never a halfway-to-stop add), tranche 1 stays half size.")
            use_tranches = False
        elif _tranche2_too_close_to_stop(tolerant_entry_px, plan["sl1"], tranche2_trigger_px):
            print(f"  {ticker}: tranche-2 add ${tranche2_trigger_px:,.4g} sits on top of sl1 "
                  f"${plan['sl1']:,.4g} -- skipping the add, tranche 1 stays half size.")
            use_tranches, tranche2_trigger_px = False, None

    tp1_sz = broker.round_size(coin, entry_sz / 2)
    tp2_sz = round(entry_sz - tp1_sz, 10)   # remainder, so the two legs never exceed entry size

    if use_tranches:
        print(f"\n  {ticker} ({coin})  {plan['direction']}  {plan['leverage']}x  "
              f"tranche1={entry_sz} @ ~${plan['entry']:,.4g}  sl1=${plan['sl1']:,.4g}  "
              f"tranche2={entry_sz} @ ${tranche2_trigger_px:,.4g} (contingent add, "
              f"cancelled if sl1 fires first)")
    else:
        print(f"\n  {ticker} ({coin})  {plan['direction']}  {plan['leverage']}x  "
              f"size={entry_sz}  entry~${plan['entry']:,.2f}  sl1=${plan['sl1']:,.2f}  "
              f"tp1=${plan['tp1']:,.2f} ({tp1_sz})  tp2=${plan['tp2']:,.2f} ({tp2_sz})")

    status, detail = "DRY_RUN", "no order sent"
    sl_oid, tranche2_oid, tranche2_status = None, None, None
    if getattr(args, "shadow", False):
        status, detail = "SHADOW", SHADOW_ENTRY_DETAIL
        print("  -> [SHADOW] entry NOT sent -- recorded in the shadow book.")
        _log_entry_overlays(ticker, coin, plan, "meanrevert")
    elif args.live:
        try:
            broker.set_leverage(coin, plan["leverage"])
            # GTC entry + reduce-only SL submitted atomically (Hyperliquid's
            # "normalTpsl" order grouping) -- the stop is tied to the
            # position the instant it fills, even between --loop cycles
            # while nothing is polling. TP1/TP2 can't go in the same
            # atomic call (this SDK version's grouping only supports one
            # TP leg, and reduce-only orders need existing size to split
            # against) -- reconcile_pending_entries()/reconcile_tranches()
            # attach them once a later cycle sees the bracket has filled
            # (and, with tranches, once tranche 2's fate is also known).
            entry_resp = _retry(lambda: broker.bracket_entry(coin, is_buy, entry_sz, tolerant_entry_px, plan["sl1"]))
            # Hyperliquid can return 'status': 'ok' at the top level while
            # still rejecting individual orders inside it (e.g. below its
            # $10 minimum notional) -- that's not a Python exception, so
            # without this check a rejected order gets logged as PENDING
            # (success) when nothing was actually placed. Not worth
            # retrying: a rejection like "too small" fails identically
            # every time, it's not transient.
            errors = _order_errors(entry_resp)
            if errors:
                raise RuntimeError("; ".join(errors))
            # Hyperliquid's grouped "normalTpsl" response only ever echoes
            # the FIRST order's (the entry's) own status -- confirmed
            # empirically (live_orders_log.csv had sl_oid == NaN on every
            # single trade ever placed until this fix). The SL leg's oid is
            # never returned here, so it has to be recovered the only other
            # way available: this coin had zero resting orders before this
            # call (_process_ticker() already checked `coin not in
            # resting_coins` above), so whatever's resting for this coin
            # immediately after submission that ISN'T the entry's own oid
            # must be the SL trigger. Without this, later code that needs to
            # cancel/replace the live SL (reconcile_tranches()'s finalize
            # step, manage_open_positions()'s profit ratchet) silently has
            # nothing to act on.
            entry_oids = _order_oids(entry_resp)
            entry_oid = entry_oids[0] if entry_oids else None
            try:
                fresh_orders = broker.get_open_orders()
            except Exception:
                fresh_orders = []
            sl_oid = next((o.get("oid") for o in fresh_orders
                           if o.get("coin") == coin and o.get("oid") != entry_oid), None)
        except Exception as e:
            status, detail = "ERROR", f"entry+SL bracket failed: {e}"
            print(f"  -> ERROR placing entry+SL bracket: {e}")
            send_alert(f"{ticker} ({coin}): entry+SL bracket FAILED to place: {e}")
        else:
            status, detail = "PENDING", str(entry_resp)
            print("  -> GTC entry+SL bracket submitted — resting until filled or cancelled "
                  "(SL already active the instant it fills).")
            send_alert(f"{ticker} ({coin}): {plan['direction']} opened, {plan['leverage']}x, "
                       f"entry~${plan['entry']:,.6g}, sl=${plan['sl1']:,.6g}")
            # BUG FIXED 2026-09-14 (found doing a same-day dead-code audit,
            # explicit user request): this call was originally wired into
            # momentum's entry path only, but _quantile_tranche2_target
            # (the live tranche-2 formula both this function and momentum's
            # now share) applies to meanrevert too -- without this, the
            # ongoing monitoring log would have silently tracked only half
            # of the real fills actually using the live formula.
            _log_entry_overlays(ticker, coin, plan, "meanrevert")
            if use_tranches:
                try:
                    t2_resp = _retry(lambda: broker.limit_entry(coin, is_buy, entry_sz, tranche2_trigger_px))
                    t2_errors = _order_errors(t2_resp)
                    if t2_errors:
                        raise RuntimeError("; ".join(t2_errors))
                    t2_oids = _order_oids(t2_resp)
                    tranche2_oid = t2_oids[0] if t2_oids else None
                    tranche2_status = "RESTING" if tranche2_oid is not None else "FAILED"
                except Exception as e:
                    # Tranche 1's entry+SL is already live and fully protected
                    # either way -- losing tranche 2 only forfeits the
                    # averaging opportunity, it never leaves the position
                    # unprotected. Not worth failing the whole ticket over.
                    tranche2_status = "FAILED"
                    print(f"  -> tranche 2 (add) FAILED to place (tranche 1 still safe): {e}")
                else:
                    print(f"  -> tranche 2 (add) GTC limit submitted at ${tranche2_trigger_px:,.4g}.")

    return {**base_row, "size": entry_sz, "tp1_sz": tp1_sz, "tp2_sz": tp2_sz,
            "status": status, "detail": detail, "sl_oid": sl_oid,
            "tranche2_oid": tranche2_oid, "tranche2_trigger_px": tranche2_trigger_px,
            "tranche2_status": tranche2_status}


QUANTILE_TRANCHE_SHADOW_STEPS = [0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90]   # adverse-direction
                                # quantile steps tested. Finer than DEFAULT_QUANTILE_LEVELS'
                                # own 0.75/0.90 pair on purpose -- the whole point of this
                                # shadow test (see 2026-09-14 chat) is finding out whether a
                                # smaller step actually gets touched more often than jumping
                                # straight from 0.75 to 0.90 does. Real ETH example that
                                # motivated this: q=0.75 was $2586 (touched), q=0.90 was $2622
                                # (price only reached $2615, missed by $7, then reversed) --
                                # a step around 0.80-0.85 would have caught that exact move.


def _log_shadow_quantile_tranche(ticker, coin, direction, strategy, entry, sl1, tp1):
    """Logging ONLY -- never places, cancels, or influences any real order.
    Originally shadow-mode (2026-09-14, "do a shadow mode for today"); ROLE
    CHANGED the same day once q70 was promoted to the live tranche-2
    formula (see _quantile_tranche2_target/QUANTILE_TRANCHE_LIVE_STEP) --
    this is now an ONGOING MONITORING log, not a pre-decision one: it keeps
    recording every step (QUANTILE_TRANCHE_SHADOW_STEPS, q60-q90) alongside
    both the old fixed-fraction target AND whatever's now actually live, so
    "is q70 still the best choice" stays answerable as real fills
    accumulate, instead of the comparison going dark the moment one step
    went live. Never raises -- a failure here must never touch the real
    order that already succeeded by the time this is called."""
    try:
        import data_loader as dl   # local import, same pattern this file uses elsewhere
                                     # (see _process_ticker's own comment) -- not imported
                                     # at module level, cheap here since it's already
                                     # loaded in sys.modules by the time any entry fires.
        symbol = dl.SYMBOLS.get(ticker) or dl.COMMON_SYMBOLS.get(ticker)
        if not symbol:
            return
        df = dl.drop_forming_bar(dl.fetch_ohlcv(symbol, period_days=90))   # same bars as the live add
        if df is None or len(df) < 30:
            return
        returns = df["log_return"].dropna()
        if len(returns) < 30:
            return
        is_short = direction == "SHORT"
        # BUG FIXED while writing this function's own tests (2026-09-14):
        # requesting only QUANTILE_TRANCHE_SHADOW_STEPS (the SHORT-side
        # 0.60-0.90 steps) left every LONG row's columns NaN -- a LONG
        # reads the COMPLEMENTARY lower quantile (round(1.0 - step, 2)),
        # which was never in the requested set at all. Request both sides
        # up front so either direction's lookup always lands on a real key.
        requested_quantiles = sorted(set(QUANTILE_TRANCHE_SHADOW_STEPS)
                                      | {round(1.0 - s, 2) for s in QUANTILE_TRANCHE_SHADOW_STEPS})
        levels = _r17.quantile_levels(returns, entry, lookback=min(60, len(returns)),
                                      quantiles=requested_quantiles)
        old_target = entry + TRANCHE_ADD_FRACTION * (sl1 - entry)

        row = {"timestamp": _utc_now_naive().isoformat(), "ticker": ticker, "coin": coin,
               "direction": direction, "strategy": strategy, "entry": entry, "sl1": sl1, "tp1": tp1,
               "old_target": old_target}
        for step in QUANTILE_TRANCHE_SHADOW_STEPS:
            # SHORT reads the ladder as computed (adverse = up = higher quantile);
            # LONG mirrors it (adverse = down = the complementary lower quantile) --
            # same convention 0.75-for-SHORT/0.25-for-LONG used in this chat's own
            # analysis, generalized to every step in the finer grid.
            q = step if is_short else round(1.0 - step, 2)
            row[f"q{int(round(step * 100))}"] = levels.get(q)

        is_new = not os.path.exists(QUANTILE_TRANCHE_SHADOW_LOG_PATH)
        pd.DataFrame([row]).to_csv(QUANTILE_TRANCHE_SHADOW_LOG_PATH, mode="a", header=is_new, index=False)
    except Exception as e:
        print(f"  [shadow-quantile-tranche] logging failed for {ticker} (non-fatal, no order affected): {e}")


# (interval, n) pairs logged per entry. 1h/10 is the one the 2026-10-05
# replay flagged; the rest are logged so the forward test isn't locked into
# that single (possibly overfit) choice.
ER_SHADOW_WINDOWS = [("15m", 20), ("1h", 10), ("1h", 20), ("4h", 10)]


def _er_label(er):
    if er is None:
        return None
    return "low" if er < ER_SHADOW_LOW else ("high" if er > ER_SHADOW_HIGH else "mid")


def _log_shadow_efficiency_ratio(ticker, coin, direction, strategy, entry, conviction):
    """Logging ONLY -- never places, cancels, or influences any real order.
    Records the Kaufman efficiency ratio (factor_library.efficiency_ratio)
    at entry for several timeframes, plus whether the prior move ran WITH
    the trade (aligned = +1) or against it (-1), and `would_block` = the
    1h/10 ER fell in the low/chop bucket.

    Why shadow, not a veto (2026-10-05): a replay of 290 bot-only round
    trips since 9/16 found low 1h ER entries lost -$1.27/trade vs -$0.03
    for the rest, consistent across both halves of the sample, but driven
    by a few large losers (median -$0.04 vs +$0.06) and picked from ~15
    timeframe/threshold combos -- not significant after multiple-testing
    correction. Join this log to exchange fills (coin + timestamp) after
    a week or two of entries before promoting it to anything live.
    Never raises."""
    try:
        row = {"timestamp": _utc_now_naive().isoformat(), "ticker": ticker, "coin": coin,
               "direction": direction, "strategy": strategy, "entry": entry,
               "conviction": conviction}
        sign = 1 if direction == "LONG" else -1
        for interval, n in ER_SHADOW_WINDOWS:
            key = f"er_{interval}_{n}"
            row[key] = row[f"aligned_{interval}_{n}"] = None
            try:
                # Uncached: fetch_intraday's cache is valid for 1h, too stale for a
                # 15m/1h ER. >=20 bars or fetch_intraday returns None outright.
                df = fetch_intraday(f"{coin}/USDC:USDC", interval=interval,
                                    limit=max(n + 5, 40), use_cache=False)
                closes = df["close"].iloc[:-1]   # drop the still-forming bar
                row[key] = factor_library.efficiency_ratio(closes, n)
                if row[key] is not None:
                    net = float(closes.iloc[-1] - closes.iloc[-1 - n])
                    row[f"aligned_{interval}_{n}"] = int(np.sign(net) * sign)
            except Exception:
                pass   # one timeframe failing must not drop the others
        row["er_label_1h_10"] = _er_label(row["er_1h_10"])
        row["would_block"] = row["er_label_1h_10"] == "low"
        is_new = not os.path.exists(EFFICIENCY_RATIO_SHADOW_LOG_PATH)
        pd.DataFrame([row]).to_csv(EFFICIENCY_RATIO_SHADOW_LOG_PATH, mode="a", header=is_new, index=False)
        if row["would_block"]:
            print(f"  [shadow-ER] {ticker}: 1h ER {row['er_1h_10']:.2f} < {ER_SHADOW_LOW} (chop) -- "
                  f"WOULD have blocked this entry; logged only, order unaffected.")
    except Exception as e:
        print(f"  [shadow-ER] logging failed for {ticker} (non-fatal, no order affected): {e}")


def _log_shadow_token_unlock(ticker, coin, direction, strategy, entry, conviction):
    """Logging ONLY -- never places, cancels, or influences any real order.
    Records the largest upcoming cliff unlock for `coin` within
    TOKEN_UNLOCK_SHADOW_DAYS (token_unlocks.upcoming_unlock) and flags
    would_dampen for a LONG into a >= TOKEN_UNLOCK_SHADOW_MIN_PCT cliff.
    Shorts into the same cliff are logged as would_favor so both sides of
    the effect get graded. Join to exchange fills (coin + timestamp) before
    promoting it to anything live. Also kicks the calendar's weekly
    background refresh. Never raises."""
    try:
        token_unlocks.refresh_in_background_if_stale()
        ev = token_unlocks.upcoming_unlock(coin, horizon_days=TOKEN_UNLOCK_SHADOW_DAYS)
        big = ev is not None and ev["pct_supply"] >= TOKEN_UNLOCK_SHADOW_MIN_PCT
        row = {"timestamp": _utc_now_naive().isoformat(), "ticker": ticker, "coin": coin,
               "direction": direction, "strategy": strategy, "entry": entry,
               "conviction": conviction,
               "unlock_date": ev and ev["date"], "days_until": ev and ev["days_until"],
               "pct_supply": ev and ev["pct_supply"], "usd_est": ev and ev["usd_est"],
               "calendar_age_days": token_unlocks.calendar_age_days(),
               "would_dampen": big and direction == "LONG",
               "would_favor": big and direction == "SHORT"}
        is_new = not os.path.exists(TOKEN_UNLOCK_SHADOW_LOG_PATH)
        pd.DataFrame([row]).to_csv(TOKEN_UNLOCK_SHADOW_LOG_PATH, mode="a", header=is_new, index=False)
        if row["would_dampen"]:
            print(f"  [shadow-unlock] {ticker}: {ev['pct_supply']:.1f}% of supply unlocks {ev['date']} "
                  f"({ev['days_until']}d) -- WOULD have dampened this LONG; logged only, order unaffected.")
    except Exception as e:
        print(f"  [shadow-unlock] logging failed for {ticker} (non-fatal, no order affected): {e}")


def _btc_vol_ratio():
    """BTC 1h GARCH(1,1)-t one-step vol forecast / the median of its last 30
    days of conditional vol. Cached per UTC hour (one fit per hour, not per
    entry). GARCH rather than GJR: GJR forecast worse out of sample on 31/39
    coins (2026-11-04, crypto's leverage term is negative). Raises on failure."""
    hour = _utc_now_naive().replace(minute=0, second=0, microsecond=0)
    if hour not in _btc_vol_ratio_cache:
        from arch import arch_model
        df = fetch_intraday("BTC/USDC:USDC", interval="1h", limit=1500, use_cache=False)
        closes = df["close"].iloc[:-1]   # drop the still-forming bar
        r = (100 * np.log(closes.astype(float)).diff().dropna()).clip(-25, 25)
        res = arch_model(r, mean="Zero", vol="GARCH", p=1, q=1, dist="t").fit(disp="off")
        if res.convergence_flag != 0:   # 2026-11-27: don't log a ratio from a failed fit
            raise ValueError(f"BTC GARCH fit did not converge (flag {res.convergence_flag})")
        now = float(np.sqrt(res.forecast(horizon=1).variance.values[-1, 0]))
        base = float(np.median(res.conditional_volatility.iloc[-720:]))
        _btc_vol_ratio_cache.clear()
        _btc_vol_ratio_cache[hour] = now / base
    return _btc_vol_ratio_cache[hour]


def _log_entry_overlays(ticker, coin, plan, strategy):
    """Logging ONLY: the seven per-entry overlay logs (quantile tranche,
    efficiency ratio, token unlock, BTC vol, weekly RSI, key levels, trade
    context). Called on every real entry AND every shadow-book entry.

    BUG FIXED 2026-11-26: these were called only after a real order was
    accepted, so once the wallet was emptied (Nov 21) and the bot moved to
    --shadow, all seven logs stopped getting rows while the shadow book kept
    taking trades. In --shadow mode main() points them at separate
    *_shadowbook_* files so paper rows never mix with real-fill rows.
    Each logger already never raises."""
    d, e, c = plan["direction"], plan["entry"], plan.get("conviction")
    _log_shadow_quantile_tranche(ticker, coin, d, strategy, e, plan["sl1"], plan["tp1"])
    _log_shadow_efficiency_ratio(ticker, coin, d, strategy, e, c)
    _log_shadow_token_unlock(ticker, coin, d, strategy, e, c)
    _log_shadow_btc_vol(ticker, coin, d, strategy, e, c)
    _log_shadow_weekly_rsi(ticker, coin, d, strategy, e, c)
    _log_shadow_key_levels(ticker, coin, d, strategy, e, c)
    _log_shadow_trade_context(ticker, coin, d, strategy, plan)


def _log_shadow_btc_vol(ticker, coin, direction, strategy, entry, conviction):
    """Logging ONLY -- never places, cancels, or influences any real order.
    Records the BTC vol ratio (_btc_vol_ratio) at entry and the size
    multiplier market-wide vol targeting would have applied.

    Why shadow (2026-11-04): on 116 replayed trades (executed + blocked
    meanrevert/momentum since 10/9), scaling by 1/ratio capped 0.5-2x added
    +0.05R/trade (permutation p=.04 one-sided) but was -0.03R in the first
    half vs +0.13R in the second. Grade with btc_vol_shadow_report.py after
    ~50 more entries. Never raises."""
    try:
        ratio = _btc_vol_ratio()
        lo, hi = BTC_VOL_SHADOW_CAP
        row = {"timestamp": _utc_now_naive().isoformat(), "ticker": ticker, "coin": coin,
               "direction": direction, "strategy": strategy, "entry": entry,
               "conviction": conviction, "btc_vol_ratio": ratio,
               "would_size_mult": float(np.clip(1.0 / ratio, lo, hi))}
        is_new = not os.path.exists(BTC_VOL_SHADOW_LOG_PATH)
        pd.DataFrame([row]).to_csv(BTC_VOL_SHADOW_LOG_PATH, mode="a", header=is_new, index=False)
    except Exception as e:
        print(f"  [shadow-btc-vol] logging failed for {ticker} (non-fatal, no order affected): {e}")


def _weekly_rsi(coin):
    """(RSI now, RSI one week earlier): Wilder RSI(14) on completed weeks
    (Sunday-close UTC) built from daily bars. Cached per coin per UTC day.
    Raises on failure."""
    day = _utc_now_naive().date()
    key = (coin, day)
    if key not in _weekly_rsi_cache:
        df = fetch_intraday(f"{coin}/USDC:USDC", interval="1d", limit=300)
        closes = df["close"].astype(float)
        closes = closes[closes.index.normalize() < pd.Timestamp(day)]   # drop today's forming bar
        weekly = closes.resample("W-SUN").last()[closes.resample("W-SUN").count() == 7]
        d = weekly.diff()
        up = d.clip(lower=0).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
        dn = (-d.clip(upper=0)).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
        rsi = (100 - 100 / (1 + up / dn)).dropna()
        if len(rsi) < 2:
            raise ValueError(f"only {len(rsi)} weekly RSI values")
        _weekly_rsi_cache[key] = (float(rsi.iloc[-1]), float(rsi.iloc[-2]))
    return _weekly_rsi_cache[key]


def _log_shadow_weekly_rsi(ticker, coin, direction, strategy, entry, conviction):
    """Logging ONLY -- never places, cancels, or influences any real order.
    Records the coin's weekly RSI(14) at entry; would_block = a LONG while
    weekly RSI < WEEKLY_RSI_SHADOW_LEVEL, would_favor = a SHORT in the same
    state.

    Why shadow (2026-11-04, weekly_rsi_study.py): on 44 perps since 2020, a
    weekly RSI cross below 50 followed by a short beat same-stop random
    entries by +0.15R (both halves positive, 305 events) but its 95% CI
    touched zero and it was one of 4 rules tested. Join to exchange fills
    (coin + timestamp) after a few weeks before promoting it. Never raises."""
    try:
        now, prev = _weekly_rsi(coin)
        below = now < WEEKLY_RSI_SHADOW_LEVEL
        row = {"timestamp": _utc_now_naive().isoformat(), "ticker": ticker, "coin": coin,
               "direction": direction, "strategy": strategy, "entry": entry,
               "conviction": conviction, "weekly_rsi": now, "weekly_rsi_prev": prev,
               "crossed_below_50": prev >= WEEKLY_RSI_SHADOW_LEVEL > now,
               "would_block": below and direction == "LONG",
               "would_favor": below and direction == "SHORT"}
        is_new = not os.path.exists(WEEKLY_RSI_SHADOW_LOG_PATH)
        pd.DataFrame([row]).to_csv(WEEKLY_RSI_SHADOW_LOG_PATH, mode="a", header=is_new, index=False)
        if row["would_block"]:
            print(f"  [shadow-weekly-rsi] {ticker}: weekly RSI {now:.1f} < {WEEKLY_RSI_SHADOW_LEVEL:.0f} -- "
                  f"WOULD have blocked this LONG; logged only, order unaffected.")
    except Exception as e:
        print(f"  [shadow-weekly-rsi] logging failed for {ticker} (non-fatal, no order affected): {e}")


def _log_shadow_key_levels(ticker, coin, direction, strategy, entry, conviction):
    """Logging ONLY -- never places, cancels, or influences any real order.
    would_caution = a LONG with a weekly key resistance within
    key_levels.ENTRY_CAUTION_PCT above entry, or a SHORT with a key support
    that close below (2026-11-08, user: weekly research should make the bot
    cautious near key levels). Grade against exchange fills before it ever
    blocks or resizes anything. Never raises."""
    try:
        chk = key_levels.entry_check(coin, direction, entry)
        if chk is None:
            return
        row = {"timestamp": _utc_now_naive().isoformat(), "ticker": ticker, "coin": coin,
               "direction": direction, "strategy": strategy, "entry": entry,
               "conviction": conviction, **chk}
        is_new = not os.path.exists(KEY_LEVELS_SHADOW_LOG_PATH)
        pd.DataFrame([row]).to_csv(KEY_LEVELS_SHADOW_LOG_PATH, mode="a", header=is_new, index=False)
        if chk["would_caution"]:
            lvl = chk["r1"] if direction == "LONG" else chk["s1"]
            print(f"  [shadow-key-levels] {ticker}: {direction} at {entry:.6g} runs into key "
                  f"{'resistance' if direction == 'LONG' else 'support'} {lvl:.6g} -- WOULD caution; "
                  f"logged only, order unaffected.")
    except Exception as e:
        print(f"  [shadow-key-levels] logging failed for {ticker} (non-fatal, no order affected): {e}")


def _log_shadow_trade_context(ticker, coin, direction, strategy, plan):
    """Logging ONLY -- never places, cancels, or influences any real order.
    Where this entry's stop and TP1 sit against support/resistance (365d
    pivots, 90d density zones, key_levels.json) and the 1d/1w quantile bands
    -- see trade_context.py (2026-11-14, user: the S/R + quantile findings
    matter for the main bot). Graded by trade_context_report.py against the
    trade ledger before it ever gates anything. Never raises."""
    try:
        row = trade_context.entry_context(coin, direction, plan.get("entry"), plan.get("sl1"),
                                          plan.get("tp1"), plan.get("tp2"))
        if row is None:
            return
        row = {"timestamp": _utc_now_naive().isoformat(), "ticker": ticker, "strategy": strategy,
               "signal_type": plan.get("signal_type") or "", "conviction": plan.get("conviction"), **row}
        is_new = not os.path.exists(TRADE_CONTEXT_SHADOW_LOG_PATH)
        pd.DataFrame([row]).to_csv(TRADE_CONTEXT_SHADOW_LOG_PATH, mode="a", header=is_new, index=False)
        if row["would_caution"]:
            print(f"  [shadow-trade-context] {ticker}: {direction} WOULD caution -- {row['flags']}; "
                  f"logged only, order unaffected.")
    except Exception as e:
        print(f"  [shadow-trade-context] logging failed for {ticker} (non-fatal, no order affected): {e}")


def _check_key_levels(broker, open_positions):
    """Per-cycle key-level watch (alerts + key_levels_log.csv) and the
    Sunday research refresh trigger. Alert/log only; never raises."""
    try:
        mids = broker.get_live_mids()
        held = {c: (p.get("side") or "").upper() or None for c, p in (open_positions or {}).items()}
        key_levels.check_cycle(mids, alert=_alert_and_print, held={c: s for c, s in held.items() if s})
    except Exception as e:
        print(f"  [key-levels] check failed (non-fatal): {e}")


def _log_orderbook_imbalance(ticker, coin, direction, ob, vetoed):
    """Ongoing monitoring log for _orderbook_imbalance_size_multiplier()
    below -- every real check gets a row (`vetoed` now means "size was
    scaled down," not "blocked entirely" -- see that function's own
    2026-09-15 redesign comment), so ORDERBOOK_IMBALANCE_VETO_THRESHOLD
    (an initial guess -- see that constant's own comment,
    there's no historical book data to backtest it against) can be
    recalibrated from real data later. Logging-only, same contract as
    _log_shadow_quantile_tranche() just above: never raises, never
    touches the order that already succeeded/failed by the time this
    runs."""
    try:
        row = {"timestamp": _utc_now_naive().isoformat(), "ticker": ticker, "coin": coin,
               "direction": direction,
               "imbalance": ob["imbalance"] if ob else None,
               "bid_volume": ob["bid_volume"] if ob else None,
               "ask_volume": ob["ask_volume"] if ob else None,
               "levels_used": ob["levels_used"] if ob else None,
               "vetoed": vetoed}
        is_new = not os.path.exists(ORDERBOOK_IMBALANCE_LOG_PATH)
        pd.DataFrame([row]).to_csv(ORDERBOOK_IMBALANCE_LOG_PATH, mode="a", header=is_new, index=False)
    except Exception as e:
        print(f"  [orderbook-imbalance] logging failed for {ticker} (non-fatal, no order affected): {e}")

    # Separate write to a SEPARATE file (see ORDERBOOK_IMBALANCE_WEIGHTED_LOG_PATH's own
    # comment for why) -- 2026-09-30. Went LIVE the same day: _orderbook_imbalance_size_
    # multiplier() now acts on imbalance_weighted, not raw imbalance (see that function's
    # own comment) -- this file is the record of both side by side, so any gap between what
    # the live sizing decision actually did and what raw imbalance alone would have done
    # stays visible. Own try/except: a failure here must never take down the
    # (already-succeeded) write to the original log just above.
    try:
        weighted_row = {"timestamp": _utc_now_naive().isoformat(), "ticker": ticker, "coin": coin,
                        "direction": direction,
                        "imbalance": ob["imbalance"] if ob else None,
                        "imbalance_weighted": ob["imbalance_weighted"] if ob else None,
                        "bid_volume": ob["bid_volume"] if ob else None,
                        "ask_volume": ob["ask_volume"] if ob else None,
                        "bid_volume_weighted": ob["bid_volume_weighted"] if ob else None,
                        "ask_volume_weighted": ob["ask_volume_weighted"] if ob else None,
                        "levels_used": ob["levels_used"] if ob else None,
                        "vetoed": vetoed}
        is_new_w = not os.path.exists(ORDERBOOK_IMBALANCE_WEIGHTED_LOG_PATH)
        pd.DataFrame([weighted_row]).to_csv(ORDERBOOK_IMBALANCE_WEIGHTED_LOG_PATH, mode="a",
                                             header=is_new_w, index=False)
    except Exception as e:
        print(f"  [orderbook-imbalance-weighted] logging failed for {ticker} (non-fatal, no order affected): {e}")


def _log_oi_snapshot(broker, now=None):
    """Open-interest history for the short-squeeze study (2026-10-27):
    Hyperliquid's public API only exposes CURRENT OI, so the only way to
    test "OI rising while shorts are crowded" later is to record it now.
    One metaAndAssetCtxs call covers every perp; throttled to one snapshot
    per OI_SNAPSHOT_INTERVAL_MINUTES. Logging-only: never raises."""
    try:
        now = now or _utc_now_naive()
        if os.path.exists(OI_SNAPSHOT_LOG_PATH):
            age_min = (time.time() - os.path.getmtime(OI_SNAPSHOT_LOG_PATH)) / 60
            if age_min < OI_SNAPSHOT_INTERVAL_MINUTES:
                return
        meta, ctxs = broker.info.meta_and_asset_ctxs()
        rows = []
        for asset, ctx in zip(meta["universe"], ctxs):
            if asset.get("isDelisted"):
                continue
            rows.append({"timestamp": now.isoformat(), "coin": asset["name"],
                         "open_interest": ctx.get("openInterest"), "funding": ctx.get("funding"),
                         "mark_px": ctx.get("markPx"), "day_ntl_vlm": ctx.get("dayNtlVlm")})
        if rows:
            pd.DataFrame(rows).to_csv(OI_SNAPSHOT_LOG_PATH, mode="a", index=False,
                                      header=not os.path.exists(OI_SNAPSHOT_LOG_PATH))
    except Exception as e:
        print(f"  (OI snapshot log failed: {e} -- logging only, cycle unaffected)")


def _log_book_pressure(ticker, coin, direction, bp, anchor_px):
    """Ongoing monitoring log for broker.get_book_pressure() -- 2026-09-29.
    micro_price went LIVE 2026-09-30 (tightens tolerant_entry_px at all
    three entry paths -- see get_book_pressure()'s own docstring), so this
    is no longer just an observational log: it's now the record of what
    the live entry-tightening step actually saw and did each time. Records
    micro_price's divergence from BOTH the plain L1 mid and this cycle's
    actual anchor_px (live_mids-or-stale-plan price the entry is really
    priced off) so "did micro-price actually help" stays answerable from
    this file alone, without needing to re-derive it from raw book
    snapshots after the fact.

    Logging-only itself, same contract as _log_orderbook_imbalance():
    never raises, never touches the order that already succeeded/failed
    by the time this runs."""
    try:
        row = {"timestamp": _utc_now_naive().isoformat(), "ticker": ticker, "coin": coin,
               "direction": direction,
               "best_bid": bp["best_bid"] if bp else None,
               "best_ask": bp["best_ask"] if bp else None,
               "bid_sz": bp["bid_sz"] if bp else None,
               "ask_sz": bp["ask_sz"] if bp else None,
               "spread_pct": bp["spread_pct"] if bp else None,
               "mid": bp["mid"] if bp else None,
               "micro_price": bp["micro_price"] if bp else None,
               "micro_vs_mid_pct": ((bp["micro_price"] - bp["mid"]) / bp["mid"]
                                     if bp and bp["mid"] else None),
               "micro_vs_anchor_pct": ((bp["micro_price"] - anchor_px) / anchor_px
                                        if bp and anchor_px else None)}
        is_new = not os.path.exists(BOOK_PRESSURE_LOG_PATH)
        pd.DataFrame([row]).to_csv(BOOK_PRESSURE_LOG_PATH, mode="a", header=is_new, index=False)
    except Exception as e:
        print(f"  [book-pressure] logging failed for {ticker} (non-fatal, no order affected): {e}")


def _orderbook_imbalance_size_multiplier(ticker, coin, direction, broker):
    """Continuous size scaler on an ALREADY-GENERATED entry signal --
    2026-09-14, explicit user request: "if we see a big sell in our order
    book, more sellers than buyers, it's obvious we'll see a major
    downfall, and vice versa... we should know that at that moment it is
    not a good time to enter." Never picks a direction on its own, only
    shrinks size when the book sits against the signal's own direction --
    same "checked right before firing" shape as _weekly_fade_confirmed()
    above, except this one needs a live broker connection (order-book
    depth has no historical record anywhere in this suite -- see
    get_order_book_imbalance()'s own docstring), so unlike that gate it's
    called directly from 30_live_executor.py's own entry-placing
    functions, never threaded into generate_plan().

    REDESIGNED 2026-09-15 (explicit user request, "make our gates less
    strict... whichever one is mathematically sound") from a hard veto
    (return True/False, block entirely past ORDERBOOK_IMBALANCE_VETO_
    THRESHOLD) into a continuous multiplier -- see ORDERBOOK_IMBALANCE_
    MIN_MULT's own comment for why a single-cliff step function was the
    weaker model here. Below the threshold: 1.0 (no penalty -- ordinary
    book noise). At/above it: tapers LINEARLY from 1.0 down to
    ORDERBOOK_IMBALANCE_MIN_MULT as |imbalance| runs from the threshold
    to its theoretical max of 1.0 (a fully one-sided book). Deliberately
    never reaches exactly 0 -- unlike _weekly_fade_confirmed (kept as a
    hard gate by explicit user choice), this signal was flagged as
    unvalidated and easily spoofed from the day it was built, so a
    graduated size cut is the right amount of trust, not a permanent
    block.

    A favorable or neutral book (imbalance not against the trade
    direction at all) returns 1.0 -- this never sizes a trade UP, only
    tapers it down.

    Fail-open (returns 1.0, i.e. no adjustment) on any missing/failed
    book data, exactly like every other confirmation layer in this file
    -- a data problem must never itself shrink a trade the rest of the
    pipeline already decided to take."""
    # `result` is computed once, inside the try block, and `finally` only
    # ever READS it (never re-derives anything from `ob` a second time) --
    # an earlier version of this function (when it was a hard veto)
    # recomputed the condition directly in `finally`, which meant a
    # malformed/partial ob dict (a KeyError caught cleanly by `except
    # Exception` below) blew up a SECOND time in `finally`, escaping the
    # try/except entirely and breaking the fail-open guarantee this
    # function exists to make. Caught by
    # test_confirms_never_raises_on_malformed_ob_dict -- same risk, same
    # fix, preserved through this redesign.
    ob = None
    result = 1.0
    try:
        ob = broker.get_order_book_imbalance(coin, depth_levels=ORDERBOOK_IMBALANCE_DEPTH_LEVELS)
        if ob is None:
            return 1.0
        # LIVE 2026-09-30 (was raw `imbalance`): prefers the order-count-
        # weighted version -- see get_order_book_imbalance()'s own
        # docstring for the spoofed-single-order-wall case this closes.
        # Falls back to raw `imbalance` if a caller's broker/fake doesn't
        # provide the weighted field (defensive, not expected from the
        # real broker) -- never a KeyError-turned-silent-no-op here.
        imbalance = ob.get("imbalance_weighted", ob["imbalance"])
        # `adverse`: positive = book sits against this trade's direction,
        # magnitude = how far. A SHORT is hurt by a positive (buy-heavy)
        # imbalance; a LONG is hurt by a negative (sell-heavy) one.
        adverse = imbalance if direction == "SHORT" else -imbalance
        if adverse > ORDERBOOK_IMBALANCE_VETO_THRESHOLD:
            span = 1.0 - ORDERBOOK_IMBALANCE_VETO_THRESHOLD
            frac = min((adverse - ORDERBOOK_IMBALANCE_VETO_THRESHOLD) / span, 1.0)
            result = 1.0 - frac * (1.0 - ORDERBOOK_IMBALANCE_MIN_MULT)
        return float(np.clip(result, ORDERBOOK_IMBALANCE_MIN_MULT, 1.0))
    except Exception:
        ob = None   # don't trust/log a partially-fetched or malformed dict
        return 1.0
    finally:
        _log_orderbook_imbalance(ticker, coin, direction, ob, vetoed=result < 1.0)


def _process_momentum_ticker(plan, broker, mode, args, open_positions, resting_coins, live_mids=None):
    """
    Momentum's entry placement, adapted from 48_momentum_executor.py's
    _process_ticker(). Differs from this file's own _process_ticker() (used
    for the meanrevert strategy) in two remaining ways: (1) resolves the
    coin via broker.resolve_native_coin() directly, not this file's
    resolve_coin(dl, ...) -- momentum's ticker is already Script 27's raw
    base symbol, not a data_loader.SYMBOLS key, so meanrevert's resolver
    would wrongly fail on any momentum-only coin outside meanrevert's
    tracked universe; (2) row dict sets "strategy": "momentum" plus
    swing_score/day_score for manage_open_positions()'s per-strategy
    invalidation to key off later. Tranche-averaging (2026-09-14) is now
    shared in spirit with meanrevert's own -- see this function's own
    tranche block further down for why it isn't literally the same code
    path, and what had to be bridged (momentum's single-leg TP vs.
    meanrevert's two-leg tp1/tp2 shape reconcile_tranches() expects).

    MOMENTUM_LIVE_ENABLED gates whether this actually places a live order
    even when args.live is set -- see that constant's own comment for why.
    """
    ticker = plan["ticker"]
    try:
        coin = broker.resolve_native_coin(ticker)
    except KeyError:
        coin = None
    if coin is not None and isinstance(plan.get("sl1"), (int, float)):
        try:
            nudged = broker.nudge_stop_away_from_round_number(coin, plan["sl1"], plan["direction"] == "LONG")
            nudged = _clamp_nudged_stop_to_strategy_cap(plan["entry"], nudged, plan["direction"] == "LONG",
                                                         "momentum", plan.get("signal_type"))
            if nudged != plan["sl1"]:
                print(f"  {ticker} ({coin}): stop nudged ${plan['sl1']:,.6g} -> ${nudged:,.6g} "
                      f"(too close to a round-number level -- avoiding a common stop-hunt target).")
                plan["sl1"] = nudged
        except Exception:
            pass   # never let this cosmetic safety nudge break a real entry
    base_row = {"timestamp": _utc_now_naive().isoformat(), "mode": mode, "ticker": ticker, "coin": coin,
                "direction": plan["direction"], "entry_price": plan["entry"], "sl1": plan["sl1"],
                "conviction": plan["conviction"], "swing_score": plan["swing_score"],
                "day_score": plan["day_score"], "strategy": "momentum", "origin": "bot_entry",
                "structure_level": plan.get("structure_level"), "signal_type": plan.get("signal_type"),
                "regime": plan.get("regime")}

    if coin is None:
        return {**base_row, "size": 0, "status": "SKIPPED", "detail": "no coin mapping"}
    if coin in open_positions:
        return {**base_row, "size": 0, "status": "SKIPPED", "detail": "position already open"}
    if coin in resting_coins:
        return {**base_row, "size": 0, "status": "SKIPPED", "detail": "already has a resting entry"}
    liq_reason = _liquidity_skip_reason(broker, coin)
    if liq_reason:
        print(f"  {ticker} ({coin}): {liq_reason} -- skipping.")
        return {**base_row, "size": 0, "status": "SKIPPED", "detail": liq_reason}

    # Loaded ONCE and passed to all three risk_guards.py calls below (2026-
    # 09-11, side effect of that extraction) -- see the matching comment
    # in _process_ticker() above.
    guard_log_df = _load_log()

    cooldown_blocked, cooldown_reason = _check_cooldown_guard(coin, "momentum", guard_log_df)
    if cooldown_blocked:
        return {**base_row, "size": 0, "status": "SKIPPED", "detail": f"cooldown: {cooldown_reason}"}

    guard_blocked, guard_reason = _check_loss_streak_guard(coin, "momentum", guard_log_df)
    if guard_blocked:
        print(f"  {ticker} ({coin}): loss-streak guard active -- {guard_reason} -- skipping.")
        return {**base_row, "size": 0, "status": "SKIPPED", "detail": f"loss-streak guard: {guard_reason}"}

    # 2026-11-21 guards (see entry_guards.py's docstring for the evidence behind each).
    for _gname, (_blocked, _why) in (
            ("one-per-signal", entry_guards.check_daily_signal_once(
                coin, plan["direction"], plan.get("signal_type"), guard_log_df,
                include_shadow=bool(getattr(args, "shadow", False)))),
            ("squeeze", entry_guards.check_spike_squeeze(coin, plan["direction"])),
            ("chop", entry_guards.check_chop_er(coin, plan["direction"]))):
        if _blocked:
            print(f"  {ticker} ({coin}): {_gname} guard -- {_why} -- skipping.")
            return {**base_row, "size": 0, "status": "SKIPPED", "detail": f"{_gname} guard: {_why}"}

    is_buy = plan["direction"] == "LONG"
    # Prefer leverage/shares already computed (and possibly gross-exposure-
    # scaled by apply_portfolio_risk_adjustments -- see run_once(), which
    # sets these on every momentum_actionable plan before that call) over
    # recomputing from scratch here, which would silently throw away any
    # scale-down applied for shared-book concentration risk. Falls back to
    # computing fresh only if this function is ever called with a plan that
    # didn't go through that step (defensive, not the normal path).
    if "leverage" in plan and "shares" in plan:
        leverage = plan["leverage"]
        shares = plan["shares"]
    else:
        equity = broker.get_equity()
        leverage = round(MOMENTUM_MIN_LEVERAGE + plan["conviction"] * (MOMENTUM_MAX_LEVERAGE - MOMENTUM_MIN_LEVERAGE), 1)
        stop_pct = abs(plan["entry"] - plan["sl1"]) / plan["entry"]
        shares, _ = calc_position_size(equity, plan["entry"], stop_pct, leverage,
                                        max_risk_pct=MOMENTUM_MAX_RISK_PCT, max_position_pct=MOMENTUM_MAX_POSITION_PCT)
    kelly_mult = _kelly_size_multiplier(coin, "momentum", guard_log_df)
    base_row["lt_kelly_mult"] = kelly_mult
    if kelly_mult != 1.0:
        print(f"  {ticker} ({coin}): fractional-Kelly sizing x{kelly_mult:.2f} "
              f"(historical bot-only edge on this coin/strategy).")

    llm_ctx = {"strategy": "momentum", "conviction_score": plan.get("conviction"),
               "swing_score": plan.get("swing_score"), "day_score": plan.get("day_score"),
               "entry": plan.get("entry"), "stop_loss": plan.get("sl1")}
    llm_ctx.update(llm_advisor.quantile_levels_context(coin, plan.get("entry")))   # context only, {} if stale
    news_sig = news_feed.get_position_news_signal(ticker, plan["direction"])
    if news_sig.get("adverse"):
        # Entry/exit consistency (2026-10-07): manage_open_positions() force-closes
        # a position on adverse news, so entering INTO adverse news just buys a
        # forced close on the next pass (PENDLE was entered and force-closed 3x,
        # ~2h apart = the cooldown, on 10/7). Skip instead.
        print(f"  {ticker} ({coin}): adverse news for a {plan['direction']} -- {news_sig['reason']} "
              f"-- skipping (would be force-closed on the next management pass).")
        return {**base_row, "size": 0, "status": "SKIPPED",
                "detail": f"adverse news: {news_sig['reason']}"}
    if news_sig.get("reason"):
        llm_ctx["live_news_or_whale_signal"] = news_sig["reason"]
    llm_conviction = llm_advisor.get_llm_conviction_adjustment(ticker, plan["direction"], llm_ctx)
    llm_bear_case = llm_advisor.get_llm_bear_case_check(ticker, plan["direction"], llm_ctx)
    llm_mult = _llm_size_mult(llm_advisor.combine_lenses(llm_conviction, llm_bear_case), ticker, coin, base_row)

    sz = broker.round_size(coin, shares * kelly_mult * llm_mult)
    if sz <= 0:
        return {**base_row, "size": 0, "status": "SKIPPED", "detail": "size rounds to 0"}

    live_px = (live_mids or {}).get(coin)
    if live_px and abs(live_px - plan["entry"]) / plan["entry"] > MAX_ANCHOR_DIVERGENCE_PCT:
        divergence = abs(live_px - plan["entry"]) / plan["entry"]
        return {**base_row, "size": 0, "status": "SKIPPED",
                "detail": f"live price diverged {divergence:.1%} from plan anchor -- SL/TP model likely stale"}
    anchor_px = live_px if live_px else plan["entry"]

    tolerant_entry_px = anchor_px * (1 + MOMENTUM_ENTRY_PRICE_TOLERANCE if is_buy
                                      else 1 - MOMENTUM_ENTRY_PRICE_TOLERANCE)

    bp = broker.get_book_pressure(coin)
    _log_book_pressure(ticker, coin, plan["direction"], bp, anchor_px)
    best_bid, best_ask = (bp["best_bid"], bp["best_ask"]) if bp else (None, None)
    if bp and bp["spread_pct"] > MAX_SPREAD_PCT:
        return {**base_row, "size": 0, "status": "SKIPPED",
                "detail": f"spread {bp['spread_pct']:.2%} exceeds {MAX_SPREAD_PCT:.1%} cap"}
    if is_buy and best_ask:
        tolerant_entry_px = min(tolerant_entry_px, best_ask * (1 + BOOK_PRICE_BUFFER))
    elif not is_buy and best_bid:
        tolerant_entry_px = max(tolerant_entry_px, best_bid * (1 - BOOK_PRICE_BUFFER))
    # LIVE 2026-09-30 (was logging-only): tighten further toward the size-
    # weighted micro-price -- see get_book_pressure()'s own docstring for
    # the formula/rationale. Bounded by construction: micro_price is
    # always BETWEEN best_bid and best_ask (a weighted average of the
    # two), so this can only bring tolerant_entry_px closer to whichever
    # side already bounds it just above, same "only ever tightens" shape,
    # never a worse price than that step already allows. Safe for a GTC
    # resting order (not an IOC needing to cross immediately) -- a
    # slightly better resting price just means it may take a bit longer
    # to fill, not that it can't.
    if bp and bp.get("micro_price"):
        if is_buy:
            tolerant_entry_px = min(tolerant_entry_px, bp["micro_price"])
        else:
            tolerant_entry_px = max(tolerant_entry_px, bp["micro_price"])
    stale_stop = _stale_stop_reason(is_buy, tolerant_entry_px, plan["entry"], plan.get("sl1"))
    if stale_stop:
        print(f"  {ticker} ({coin}): {stale_stop} -- skipping.")
        return {**base_row, "size": 0, "status": "SKIPPED", "detail": stale_stop}

    ob_mult = _orderbook_imbalance_size_multiplier(ticker, coin, plan["direction"], broker)
    base_row["lt_ob_mult"] = ob_mult
    if ob_mult < 1.0:
        sz = broker.round_size(coin, sz * ob_mult)
        print(f"  {ticker} ({coin}): order book leaning against this {plan['direction']} -- "
              f"size scaled x{ob_mult:.2f}.")
        if sz <= 0:
            return {**base_row, "size": 0, "status": "SKIPPED",
                    "detail": "size rounds to 0 after order book imbalance scaling"}

    notional = sz * tolerant_entry_px
    if notional < MIN_TRADE_NOTIONAL_FLOOR:
        return {**base_row, "size": 0, "status": "SKIPPED",
                "detail": f"notional ${notional:.2f} below ${MIN_TRADE_NOTIONAL_FLOOR:.0f} floor"}
    margin = notional / leverage
    if margin < MIN_TRADE_MARGIN_FLOOR:
        rescued = _rescue_leverage_for_margin_floor(notional, leverage)
        if rescued is None:
            return {**base_row, "size": 0, "status": "SKIPPED",
                    "detail": f"margin ${margin:.2f} below ${MIN_TRADE_MARGIN_FLOOR:.0f} floor"}
        print(f"  {ticker} ({coin}): margin ${margin:.2f} below ${MIN_TRADE_MARGIN_FLOOR:.0f} floor -- "
              f"reducing leverage {leverage:.1f}x -> {rescued:.1f}x to clear it "
              f"(same risk -- stop distance/dollars-at-risk is unchanged, just less margin efficiency).")
        leverage = rescued
        margin = notional / leverage

    # See the matching comment in _process_ticker() -- claims this coin in
    # the shared resting_coins set the moment we commit to entering it, so
    # any ticker processed after this one in the same cycle sees it as taken.
    resting_coins.add(coin)

    # Cross-process mutex -- see _process_ticker()'s matching block and
    # _acquire_entry_lock()'s own docstring for why this exists (main and
    # aggressive are separate processes sharing one real account) and the
    # confirmed real incident (ADA) it fixes.
    if args.live and MOMENTUM_LIVE_ENABLED:
        if not _acquire_entry_lock(coin):
            return {**base_row, "size": 0, "status": "SKIPPED",
                    "detail": "entry lock held by another process"}
        try:
            fresh_positions = broker.get_open_positions()
            fresh_orders_check = broker.get_open_orders()
        except Exception:
            fresh_positions, fresh_orders_check = open_positions, []
        if coin in fresh_positions or any(o.get("coin") == coin for o in fresh_orders_check):
            _release_entry_lock(coin)
            return {**base_row, "size": 0, "status": "SKIPPED",
                    "detail": "position opened by another process (race caught)"}

        # Hard per-coin concentration backstop -- see _process_ticker()'s
        # matching block and _check_coin_concentration_cap()'s own docstring.
        try:
            real_equity = broker.get_equity()
        except Exception:
            real_equity = None
        cap_reason = _hard_exposure_cap_reason(broker, coin, notional, fresh_positions, real_equity, args.profile)
        if cap_reason:
            _release_entry_lock(coin)
            return {**base_row, "size": 0, "status": "SKIPPED", "detail": cap_reason}

    # Tranche-averaging (2026-09-14, explicit user request after manually
    # DCA-ing into ETH themselves mid-cycle to fix an entry that turned out
    # to be a bull trap -- "use a mathematical formula to do that
    # automatically instead"). Momentum never had this before now (see this
    # function's own docstring, point 2 -- now stale, updated below); it was
    # meanrevert-only, built into _place_ticker_entry() above. Reused
    # verbatim here rather than refactored into one shared helper -- same
    # "duplicate a few lines rather than thread a shared helper through a
    # live, working entry path" precedent this file already follows
    # elsewhere (see _acquire_entry_lock's own docstring). SAME formula,
    # SAME TRANCHE_ADD_FRACTION constant, SAME downstream machinery
    # (reconcile_pending_entries()/reconcile_tranches(), both already
    # strategy-agnostic -- neither one branches on `strategy` anywhere,
    # only on tranche2_status/status, confirmed reading both before this
    # was written) -- so wiring momentum in needed zero changes there.
    #
    # One real structural gap had to be bridged: reconcile_tranches()'s
    # finalize math needs BOTH row["tp1"] and row["tp2"] (a two-leg TP
    # split, meanrevert's own shape) -- momentum's plan only ever has ONE
    # TP level (plan["tp2"] is explicitly None for every non-meanrevert
    # strategy, see generate_plan()'s own tp2 assignment). Tranche rows
    # below set tp2 = tp1 (same price, split into two equal-size legs at
    # that identical price) so the SAME finalize arithmetic
    # (new_tpN = avg_price + (tpN_orig - entry_orig)) stays correct with
    # tp1_orig == tp2_orig, rather than needing a second, momentum-only
    # finalize branch duplicated from the existing one.
    use_tranches = RISK_PROFILES[args.profile]["enable_tranche_averaging"]
    entry_sz = broker.round_size(coin, sz / 2) if use_tranches else sz
    if use_tranches and entry_sz <= 0:
        use_tranches = False
        entry_sz = sz

    tranche2_trigger_px = None
    if use_tranches:
        # Quantile-based (2026-09-14, live -- see _quantile_tranche2_target's
        # own comment). Falls back to the old halfway-to-stop formula on any
        # data problem, never blocks the entry.
        # From the real entry limit, not plan["entry"] (2026-10-30, TRX: the
        # plan's anchor was an hour-stale 0.3422 while the market was 0.3332,
        # so the "pullback" add sat ABOVE the market and filled 6s after
        # tranche 1 -- double size at once instead of an add on a dip).
        tranche2_trigger_px = _quantile_tranche2_target(ticker, plan["direction"], tolerant_entry_px, plan["sl1"])
        if tranche2_trigger_px is None:
            print(f"  {ticker}: no {QUANTILE_TRANCHE_LIVE_STEP:.0%} quantile level available -- skipping "
                  f"the tranche-2 add (never a halfway-to-stop add), tranche 1 stays half size.")
            use_tranches = False
        elif _tranche2_too_close_to_stop(tolerant_entry_px, plan["sl1"], tranche2_trigger_px):
            print(f"  {ticker}: tranche-2 add ${tranche2_trigger_px:,.6g} sits on top of sl1 "
                  f"${plan['sl1']:,.6g} -- skipping the add, tranche 1 stays half size.")
            use_tranches, tranche2_trigger_px = False, None

    # Two-leg TP ladder (2026-10-06) -- see MOMENTUM_TP_QUANTILES. Applied to
    # every momentum entry except signal types with their own exit design.
    if plan.get("signal_type") not in MOMENTUM_TP_SIGNAL_TYPES_EXCLUDED:
        plan["tp1"], plan["tp2"] = _momentum_quantile_tp_ladder(coin, plan["direction"], plan["entry"], plan["sl1"])
    else:
        plan["tp2"] = plan["tp1"]
    tp1_sz = broker.round_size(coin, entry_sz / 2)
    tp2_sz = round(entry_sz - tp1_sz, 10)
    if tp1_sz <= 0 or tp2_sz <= 0:   # too small to split -- one full-size leg at tp1
        tp1_sz, tp2_sz, plan["tp2"] = entry_sz, 0.0, plan["tp1"]

    try:
        if use_tranches:
            print(f"\n  {ticker} ({coin})  {plan['direction']}  {leverage}x  "
                  f"tranche1={entry_sz} @ ~${plan['entry']:,.6g}  sl1=${plan['sl1']:,.6g}  "
                  f"tranche2={entry_sz} @ ${tranche2_trigger_px:,.6g} (contingent add, "
                  f"cancelled if sl1 fires first)  conviction={plan['conviction']:.2f}  [momentum]")
        else:
            # majors_breakout plans (daily breakout, cascade) carry swing/day_score
            # None -- formatting them with :.0f crashed every such entry whose
            # tranche-2 add was skipped (ETH cascade short, 2026-11-08).
            _sc = lambda v: "n/a" if v is None or pd.isna(v) else f"{float(v):.0f}"
            print(f"\n  {ticker} ({coin})  {plan['direction']}  {leverage}x  size={entry_sz}  "
                  f"entry~${plan['entry']:,.6g}  sl1=${plan['sl1']:,.6g}  tp1=${plan['tp1']:,.6g}  "
                  f"conviction={plan['conviction']:.2f} (swing={_sc(plan.get('swing_score'))} "
                  f"day={_sc(plan.get('day_score'))})  [momentum]")

        status, detail, sl_oid = "DRY_RUN", "no order sent", None
        tranche2_oid, tranche2_status = None, None
        if getattr(args, "shadow", False) and MOMENTUM_LIVE_ENABLED:
            status, detail = "SHADOW", SHADOW_ENTRY_DETAIL
            print("  -> [SHADOW] momentum entry NOT sent -- recorded in the shadow book.")
            _log_entry_overlays(ticker, coin, plan, "momentum")
        elif args.live and MOMENTUM_LIVE_ENABLED:
            try:
                broker.set_leverage(coin, leverage)
                entry_resp = _retry(lambda: broker.bracket_entry(coin, is_buy, entry_sz, tolerant_entry_px, plan["sl1"]))
                errors = _order_errors(entry_resp)
                if errors:
                    raise RuntimeError("; ".join(errors))
                entry_oids = _order_oids(entry_resp)
                entry_oid = entry_oids[0] if entry_oids else None
                try:
                    fresh_orders = broker.get_open_orders()
                except Exception:
                    fresh_orders = []
                sl_oid = next((o.get("oid") for o in fresh_orders
                               if o.get("coin") == coin and o.get("oid") != entry_oid), None)
            except Exception as e:
                status, detail = "ERROR", f"entry+SL bracket failed: {e}"
                print(f"  -> ERROR placing entry+SL bracket: {e}")
                send_alert(f"{ticker} ({coin}) [momentum]: entry+SL bracket FAILED to place: {e}")
            else:
                status, detail = "PENDING", str(entry_resp)
                print(f"  -> GTC entry+SL bracket submitted (cancelled if unfilled after "
                      f"{MOMENTUM_STALE_ENTRY_MINUTES}min).")
                send_alert(f"{ticker} ({coin}) [momentum]: {plan['direction']} opened, {leverage}x, "
                           f"entry~${plan['entry']:,.6g}, sl=${plan['sl1']:,.6g}")
                # Shadow-only (2026-09-14, see _log_shadow_quantile_tranche's own
                # docstring) -- logged for EVERY real momentum entry, tranche-
                # enabled or not, so today's real trades start building the
                # comparison data regardless of which profile/config placed them.
                # Never affects this or any other order.
                _log_entry_overlays(ticker, coin, plan, "momentum")
                if use_tranches:
                    try:
                        t2_resp = _retry(lambda: broker.limit_entry(coin, is_buy, entry_sz, tranche2_trigger_px))
                        t2_errors = _order_errors(t2_resp)
                        if t2_errors:
                            raise RuntimeError("; ".join(t2_errors))
                        t2_oids = _order_oids(t2_resp)
                        tranche2_oid = t2_oids[0] if t2_oids else None
                        tranche2_status = "RESTING" if tranche2_oid is not None else "FAILED"
                    except Exception as e:
                        # Tranche 1's entry+SL is already live and fully protected
                        # either way -- losing tranche 2 only forfeits the
                        # averaging opportunity, never leaves the position bare.
                        tranche2_status = "FAILED"
                        print(f"  -> tranche 2 (add) FAILED to place (tranche 1 still safe): {e}")
                    else:
                        print(f"  -> tranche 2 (add) GTC limit submitted at ${tranche2_trigger_px:,.6g}.")
        elif args.live and not MOMENTUM_LIVE_ENABLED:
            status, detail = "DRY_RUN", "MOMENTUM_LIVE_ENABLED is False -- pipeline proving out live, not yet placing real momentum orders"

        if use_tranches:
            return {**base_row, "size": entry_sz, "leverage": leverage, "tp1": plan["tp1"],
                    "tp2": plan["tp2"], "tp1_sz": tp1_sz, "tp2_sz": tp2_sz,
                    "status": status, "detail": detail, "sl_oid": sl_oid,
                    "tranche2_oid": tranche2_oid, "tranche2_trigger_px": tranche2_trigger_px,
                    "tranche2_status": tranche2_status}
        # entry_sz, not sz: when the tranche-2 add is skipped (too close to the
        # stop) only the half-size tranche 1 is placed (2026-11-06 audit).
        return {**base_row, "size": entry_sz, "leverage": leverage, "tp1": plan["tp1"],
                "tp2": plan["tp2"], "tp1_sz": tp1_sz, "tp2_sz": tp2_sz,
                "status": status, "detail": detail, "sl_oid": sl_oid}
    finally:
        if args.live and MOMENTUM_LIVE_ENABLED:
            _release_entry_lock(coin)


def _process_news_ticker(plan, broker, mode, args, open_positions, resting_coins, live_mids=None):
    """
    News entry placement -- adapted from _process_momentum_ticker() above
    (same shape: guards, LLM advisor, spread/divergence checks, entry
    lock, race re-check, concentration cap, entry+SL bracket, TP attached
    later by the generic reconcile_pending_entries() once filled) with
    news-specific pieces swapped in: NEWS_* risk/leverage constants,
    "strategy": "news", and whale_actor/headline_title/source metadata in
    place of swing_score/day_score. See _process_momentum_ticker()'s own
    docstring for why coin resolution goes through
    broker.resolve_native_coin() directly (this ticker is already a raw
    base symbol from news_feed.py, not a data_loader.SYMBOLS key) -- same
    reasoning applies here.

    NEWS_LIVE_ENABLED gates whether this actually places a live order even
    when args.live is set -- see that constant's own comment for why.
    """
    ticker = plan["ticker"]
    try:
        coin = broker.resolve_native_coin(ticker)
    except KeyError:
        coin = None
    if coin is not None and isinstance(plan.get("sl1"), (int, float)):
        try:
            nudged = broker.nudge_stop_away_from_round_number(coin, plan["sl1"], plan["direction"] == "LONG")
            if nudged != plan["sl1"]:
                print(f"  {ticker} ({coin}): stop nudged ${plan['sl1']:,.6g} -> ${nudged:,.6g} "
                      f"(too close to a round-number level -- avoiding a common stop-hunt target).")
                plan["sl1"] = nudged
        except Exception:
            pass   # never let this cosmetic safety nudge break a real entry
    base_row = {"timestamp": _utc_now_naive().isoformat(), "mode": mode, "ticker": ticker, "coin": coin,
                "direction": plan["direction"], "entry_price": plan["entry"], "sl1": plan["sl1"],
                "conviction": plan["conviction"], "whale_actor": plan.get("whale_actor"),
                "headline_title": plan.get("headline_title"), "strategy": "news", "origin": "bot_entry",
                "structure_level": None, "signal_type": plan.get("signal_type", "news_entry"),
                "regime": None}

    if coin is None:
        return {**base_row, "size": 0, "status": "SKIPPED", "detail": "no coin mapping"}
    if coin in open_positions:
        return {**base_row, "size": 0, "status": "SKIPPED", "detail": "position already open"}
    if coin in resting_coins:
        return {**base_row, "size": 0, "status": "SKIPPED", "detail": "already has a resting entry"}
    liq_reason = _liquidity_skip_reason(broker, coin)
    if liq_reason:
        print(f"  {ticker} ({coin}): {liq_reason} -- skipping.")
        return {**base_row, "size": 0, "status": "SKIPPED", "detail": liq_reason}

    guard_log_df = _load_log()

    cooldown_blocked, cooldown_reason = _check_cooldown_guard(coin, "news", guard_log_df)
    if cooldown_blocked:
        return {**base_row, "size": 0, "status": "SKIPPED", "detail": f"cooldown: {cooldown_reason}"}

    guard_blocked, guard_reason = _check_loss_streak_guard(coin, "news", guard_log_df)
    if guard_blocked:
        print(f"  {ticker} ({coin}): loss-streak guard active -- {guard_reason} -- skipping.")
        return {**base_row, "size": 0, "status": "SKIPPED", "detail": f"loss-streak guard: {guard_reason}"}

    is_buy = plan["direction"] == "LONG"
    # Same "prefer already-allocated shares/leverage" precedence as momentum's
    # own copy -- run_once() sets these on every news_actionable plan before
    # the joint portfolio-allocator call; only recomputed fresh if this is
    # ever called standalone (defensive, not the normal path).
    if "leverage" in plan and "shares" in plan:
        leverage = plan["leverage"]
        shares = plan["shares"]
    else:
        equity = broker.get_equity()
        leverage = round(NEWS_MIN_LEVERAGE + plan["conviction"] * (NEWS_MAX_LEVERAGE - NEWS_MIN_LEVERAGE), 1)
        stop_pct = abs(plan["entry"] - plan["sl1"]) / plan["entry"]
        shares, _ = calc_position_size(equity, plan["entry"], stop_pct, leverage,
                                        max_risk_pct=NEWS_MAX_RISK_PCT, max_position_pct=NEWS_MAX_POSITION_PCT)
    kelly_mult = _kelly_size_multiplier(coin, "news", guard_log_df)
    base_row["lt_kelly_mult"] = kelly_mult
    if kelly_mult != 1.0:
        print(f"  {ticker} ({coin}): fractional-Kelly sizing x{kelly_mult:.2f} "
              f"(historical bot-only edge on this coin/strategy).")

    llm_ctx = {"strategy": "news", "conviction_score": plan.get("conviction"),
               "whale_actor": plan.get("whale_actor"), "headline_title": plan.get("headline_title"),
               "entry": plan.get("entry"), "stop_loss": plan.get("sl1")}
    llm_ctx.update(llm_advisor.quantile_levels_context(coin, plan.get("entry")))   # context only, {} if stale
    news_sig = news_feed.get_position_news_signal(ticker, plan["direction"])
    if news_sig.get("adverse"):
        # Entry/exit consistency (2026-10-07): manage_open_positions() force-closes
        # a position on adverse news, so entering INTO adverse news just buys a
        # forced close on the next pass (PENDLE was entered and force-closed 3x,
        # ~2h apart = the cooldown, on 10/7). Skip instead.
        print(f"  {ticker} ({coin}): adverse news for a {plan['direction']} -- {news_sig['reason']} "
              f"-- skipping (would be force-closed on the next management pass).")
        return {**base_row, "size": 0, "status": "SKIPPED",
                "detail": f"adverse news: {news_sig['reason']}"}
    if news_sig.get("reason"):
        llm_ctx["live_news_or_whale_signal"] = news_sig["reason"]
    llm_conviction = llm_advisor.get_llm_conviction_adjustment(ticker, plan["direction"], llm_ctx)
    llm_bear_case = llm_advisor.get_llm_bear_case_check(ticker, plan["direction"], llm_ctx)
    llm_mult = _llm_size_mult(llm_advisor.combine_lenses(llm_conviction, llm_bear_case), ticker, coin, base_row)

    sz = broker.round_size(coin, shares * kelly_mult * llm_mult)
    if sz <= 0:
        return {**base_row, "size": 0, "status": "SKIPPED", "detail": "size rounds to 0"}

    live_px = (live_mids or {}).get(coin)
    if live_px and abs(live_px - plan["entry"]) / plan["entry"] > MAX_ANCHOR_DIVERGENCE_PCT:
        divergence = abs(live_px - plan["entry"]) / plan["entry"]
        return {**base_row, "size": 0, "status": "SKIPPED",
                "detail": f"live price diverged {divergence:.1%} from plan anchor -- SL/TP model likely stale"}
    anchor_px = live_px if live_px else plan["entry"]

    tolerant_entry_px = anchor_px * (1 + NEWS_ENTRY_PRICE_TOLERANCE if is_buy
                                      else 1 - NEWS_ENTRY_PRICE_TOLERANCE)

    bp = broker.get_book_pressure(coin)
    _log_book_pressure(ticker, coin, plan["direction"], bp, anchor_px)
    best_bid, best_ask = (bp["best_bid"], bp["best_ask"]) if bp else (None, None)
    if bp and bp["spread_pct"] > MAX_SPREAD_PCT:
        return {**base_row, "size": 0, "status": "SKIPPED",
                "detail": f"spread {bp['spread_pct']:.2%} exceeds {MAX_SPREAD_PCT:.1%} cap"}
    if is_buy and best_ask:
        tolerant_entry_px = min(tolerant_entry_px, best_ask * (1 + BOOK_PRICE_BUFFER))
    elif not is_buy and best_bid:
        tolerant_entry_px = max(tolerant_entry_px, best_bid * (1 - BOOK_PRICE_BUFFER))
    # LIVE 2026-09-30 (was logging-only): tighten further toward the size-
    # weighted micro-price -- see get_book_pressure()'s own docstring for
    # the formula/rationale. Bounded by construction: micro_price is
    # always BETWEEN best_bid and best_ask (a weighted average of the
    # two), so this can only bring tolerant_entry_px closer to whichever
    # side already bounds it just above, same "only ever tightens" shape,
    # never a worse price than that step already allows. Safe for a GTC
    # resting order (not an IOC needing to cross immediately) -- a
    # slightly better resting price just means it may take a bit longer
    # to fill, not that it can't.
    if bp and bp.get("micro_price"):
        if is_buy:
            tolerant_entry_px = min(tolerant_entry_px, bp["micro_price"])
        else:
            tolerant_entry_px = max(tolerant_entry_px, bp["micro_price"])
    stale_stop = _stale_stop_reason(is_buy, tolerant_entry_px, plan["entry"], plan.get("sl1"))
    if stale_stop:
        print(f"  {ticker} ({coin}): {stale_stop} -- skipping.")
        return {**base_row, "size": 0, "status": "SKIPPED", "detail": stale_stop}

    ob_mult = _orderbook_imbalance_size_multiplier(ticker, coin, plan["direction"], broker)
    base_row["lt_ob_mult"] = ob_mult
    if ob_mult < 1.0:
        sz = broker.round_size(coin, sz * ob_mult)
        print(f"  {ticker} ({coin}): order book leaning against this {plan['direction']} -- "
              f"size scaled x{ob_mult:.2f}.")
        if sz <= 0:
            return {**base_row, "size": 0, "status": "SKIPPED",
                    "detail": "size rounds to 0 after order book imbalance scaling"}

    notional = sz * tolerant_entry_px
    if notional < MIN_TRADE_NOTIONAL_FLOOR:
        return {**base_row, "size": 0, "status": "SKIPPED",
                "detail": f"notional ${notional:.2f} below ${MIN_TRADE_NOTIONAL_FLOOR:.0f} floor"}
    margin = notional / leverage
    if margin < MIN_TRADE_MARGIN_FLOOR:
        rescued = _rescue_leverage_for_margin_floor(notional, leverage)
        if rescued is None:
            return {**base_row, "size": 0, "status": "SKIPPED",
                    "detail": f"margin ${margin:.2f} below ${MIN_TRADE_MARGIN_FLOOR:.0f} floor"}
        print(f"  {ticker} ({coin}): margin ${margin:.2f} below ${MIN_TRADE_MARGIN_FLOOR:.0f} floor -- "
              f"reducing leverage {leverage:.1f}x -> {rescued:.1f}x to clear it "
              f"(same risk -- stop distance/dollars-at-risk is unchanged, just less margin efficiency).")
        leverage = rescued
        margin = notional / leverage

    resting_coins.add(coin)

    if args.live and NEWS_LIVE_ENABLED:
        if not _acquire_entry_lock(coin):
            return {**base_row, "size": 0, "status": "SKIPPED",
                    "detail": "entry lock held by another process"}
        try:
            fresh_positions = broker.get_open_positions()
            fresh_orders_check = broker.get_open_orders()
        except Exception:
            fresh_positions, fresh_orders_check = open_positions, []
        if coin in fresh_positions or any(o.get("coin") == coin for o in fresh_orders_check):
            _release_entry_lock(coin)
            return {**base_row, "size": 0, "status": "SKIPPED",
                    "detail": "position opened by another process (race caught)"}

        try:
            real_equity = broker.get_equity()
        except Exception:
            real_equity = None
        cap_reason = _hard_exposure_cap_reason(broker, coin, notional, fresh_positions, real_equity, args.profile)
        if cap_reason:
            _release_entry_lock(coin)
            return {**base_row, "size": 0, "status": "SKIPPED", "detail": cap_reason}

    try:
        print(f"\n  {ticker} ({coin})  {plan['direction']}  {leverage}x  size={sz}  "
              f"entry~${plan['entry']:,.6g}  sl1=${plan['sl1']:,.6g}  tp1=${plan['tp1']:,.6g}  "
              f"conviction={plan['conviction']:.2f} (whale={plan.get('whale_actor')!r})  [news]")

        status, detail, sl_oid = "DRY_RUN", "no order sent", None
        if getattr(args, "shadow", False) and NEWS_LIVE_ENABLED:
            status, detail = "SHADOW", SHADOW_ENTRY_DETAIL
            print("  -> [SHADOW] news entry NOT sent -- recorded in the shadow book.")
        elif args.live and NEWS_LIVE_ENABLED:
            try:
                broker.set_leverage(coin, leverage)
                entry_resp = _retry(lambda: broker.bracket_entry(coin, is_buy, sz, tolerant_entry_px, plan["sl1"]))
                errors = _order_errors(entry_resp)
                if errors:
                    raise RuntimeError("; ".join(errors))
                entry_oids = _order_oids(entry_resp)
                entry_oid = entry_oids[0] if entry_oids else None
                try:
                    fresh_orders = broker.get_open_orders()
                except Exception:
                    fresh_orders = []
                sl_oid = next((o.get("oid") for o in fresh_orders
                               if o.get("coin") == coin and o.get("oid") != entry_oid), None)
            except Exception as e:
                status, detail = "ERROR", f"entry+SL bracket failed: {e}"
                print(f"  -> ERROR placing entry+SL bracket: {e}")
                send_alert(f"{ticker} ({coin}) [news]: entry+SL bracket FAILED to place: {e}")
            else:
                status, detail = "PENDING", str(entry_resp)
                print(f"  -> GTC entry+SL bracket submitted (cancelled if unfilled after "
                      f"{NEWS_STALE_ENTRY_MINUTES}min).")
                send_alert(f"{ticker} ({coin}) [news]: {plan['direction']} opened, {leverage}x, "
                           f"entry~${plan['entry']:,.6g}, sl=${plan['sl1']:,.6g} "
                           f"-- whale={plan.get('whale_actor')}: \"{plan.get('headline_title')}\"")
        elif args.live and not NEWS_LIVE_ENABLED:
            status, detail = "DRY_RUN", "NEWS_LIVE_ENABLED is False -- pipeline proving out live, not yet placing real news orders"

        return {**base_row, "size": sz, "leverage": leverage, "tp1": plan["tp1"],
                "status": status, "detail": detail, "sl_oid": sl_oid}
    finally:
        if args.live and NEWS_LIVE_ENABLED:
            _release_entry_lock(coin)


# Cadence-decoupling cache: when --enable-momentum runs momentum on a
# tighter cadence than meanrevert's own --interval (see main()'s loop),
# run_once() is called with do_meanrevert=False on off-ticks -- it reuses
# whatever meanrevert last computed here instead of leaving it empty, so
# manage_open_positions()/adopt_unprotected_positions() still have a real
# (if up-to-`--interval`-minutes-stale) meanrevert signal to check tracked
# meanrevert positions against every single tick, not just on refresh ticks.
# Mirrors momentum's own side, symmetrically, for the reverse case.
_cached_plans_meanrevert = []
_cached_plan_by_coin_meanrevert = {}
_cached_plan_direction_by_coin_meanrevert = {}
_cached_plan_by_coin_momentum = {}
_cached_plan_direction_by_coin_momentum = {}
# Squeeze-risk cache (2026-09-11) -- see manage_open_positions()'s
# squeeze_pctile_by_coin param for why this exists: the crowded-short
# funding percentile is already computed fresh every momentum scan (see
# generate_momentum_signals()) for the WHOLE scanned universe, not just
# actionable candidates -- this just carries that same real data forward
# to off-tick cycles the same way the other momentum caches above do,
# instead of paying for a second full-universe scan.
_cached_squeeze_pctile_by_coin = {}
# Per-coin momentum scores from the last scan (generate_momentum_signals()
# fills the ticker-keyed one; run_once() resolves it to coins and caches it
# for off-tick cycles) -- feeds _apply_meanrevert_counter_breakout_veto().
_last_momentum_strength_by_ticker = {}
_cached_momentum_strength_by_coin = {}


def compute_track_record_breakdown(log_df):
    """Combined + per-origin win-rate/P&L breakdown of every real, closed
    LIVE trade in `log_df`. Returns None if there's nothing to report.

    `closed=True` alone isn't sufficient evidence of a real, P&L-bearing
    trade -- 2026-07-31: rows corrected to closed=True for a bookkeeping
    reason (e.g. "this coin actually belongs to a sibling profile, stop
    tracking it here") have no realized_pnl at all, and NaN > 0 silently
    counted them as losing trades, inflating the denominator. Requires a
    real realized_pnl value too.

    Origin split (2026-07-23, extended 2026-07-31) -- a blended figure
    hides how the AUTOMATED decision-making is actually doing whenever a
    manually-opened ("adopted") position's own P&L gets folded in.
      bot_entry        -- THIS profile's own signal chose to open this.
      adopted_sibling   -- a SIBLING profile sharing this account (see
                           RISK_PROFILES/_load_other_profile_owned_coins)
                           opened it -- still 100% automated, just not by
                           this profile's own decision-making, so it's
                           reported separately rather than folded into
                           either "this bot's own record" or "genuinely
                           manual."
      adopted           -- neither of the above (you opened it yourself,
                           or an untracked process did) and the bot only
                           ever protected/managed it."""
    if log_df is None or log_df.empty:
        return None
    closed = log_df[(log_df["mode"] == "LIVE") & log_df["closed"] & log_df["realized_pnl"].notna()]
    if not len(closed):
        return None

    def _stats(df):
        pnl = net_pnl(df)   # net of fees where fees_paid is known (2026-10-28)
        wins = pnl > 0
        return {"n_trades": len(df), "n_wins": int(wins.sum()),
                "win_rate": float(wins.mean()), "total_pnl": float(pnl.sum())}

    origin = closed["origin"].fillna("bot_entry") if "origin" in closed.columns else pd.Series("bot_entry", index=closed.index)
    by_origin = {}
    for label, mask_val in [("automated (this bot)", "bot_entry"),
                             ("automated (sibling profile)", "adopted_sibling"),
                             ("manual/unknown", "adopted")]:
        subset = closed[origin == mask_val]
        if len(subset):
            by_origin[label] = _stats(subset)

    return {"combined": _stats(closed), "by_origin": by_origin}


_ALT_PNL_SUMMARY_CACHE = {}
_ALT_PNL_SUMMARY_CACHE_TTL_S = 15 * 60


def _cached_alt_pnl_summary(profile):
    cached = _ALT_PNL_SUMMARY_CACHE.get(profile)
    now = time.monotonic()
    if cached and now - cached[0] < _ALT_PNL_SUMMARY_CACHE_TTL_S:
        return cached[1]
    import alt_pnl_report
    summary = alt_pnl_report.closed_package_summary(profile)
    _ALT_PNL_SUMMARY_CACHE[profile] = (now, summary)
    return summary


def _all_bot_realized_summary(breakdown, alt_summary):
    """Combine this profile's own main-book results with its alt packages."""
    core = (breakdown or {}).get("by_origin", {}).get("automated (this bot)", {})
    return {
        "n_trades": int(core.get("n_trades", 0)) + int(alt_summary.get("n_trades", 0)),
        "n_wins": int(core.get("n_wins", 0)) + int(alt_summary.get("n_wins", 0)),
        "total_pnl": float(core.get("total_pnl", 0.0)) + float(alt_summary.get("total_pnl", 0.0)),
    }


def _execute_confirmed_news_flips(broker, tickers, live_mids, live):
    """
    The execution half of the news-flip mechanism (manage_open_positions()'s
    news-defense block writes the SUGGESTION when it closes a position on
    EXTREME/whale-driven adverse news with --allow-news-flip armed; this
    function is the only thing that ever actually opens the reversed
    position, and only when explicitly invoked via --confirm-news-flip).
    Deliberately a separate, later, human-triggered step -- explicit
    2026-09-10 user decision: reversing a position on a headline/whale-name
    heuristic needs a person in the loop even when the mechanism is armed.

    `tickers`: the list passed to --confirm-news-flip (empty list -- the
    flag given with no tickers -- means "confirm everything pending").
    Sizes the new position at the SAME margin+leverage the closed position
    had (not fresh full conviction sizing) and protects it with the same
    ATR-based SL/TP fallback adopt_unprotected_positions() uses for a bare
    position with no fresh strategy plan (compute_squeeze_trade_levels()).
    Logged with origin="news_flip" (NOT "adopted") -- this position was
    opened because of a bot-observed thesis (the news), so it's correctly
    subject to the normal profit ratchet / stale-thesis / signal-
    invalidation / news-defense machinery going forward, unlike a true
    manual/adopted position.
    """
    if not live:
        print("  --confirm-news-flip given without --live -- nothing to execute (dry run).")
        return
    flip_state = _load_pending_news_flips_state()
    if not flip_state:
        print("  --confirm-news-flip given but no pending news-flip suggestions on file.")
        return

    want_all = len(tickers) == 0
    # 2026-09-16: was datetime.now() -- naive LOCAL time; must match the
    # write side (created_iso above, _utc_now_naive()) for age_h to mean
    # what it says.
    now = _utc_now_naive()
    open_positions = broker.get_open_positions()
    new_rows = []
    consumed_coins = []

    for coin, rec in list(flip_state.items()):
        if not want_all and rec["ticker"] not in tickers and coin not in tickers:
            continue

        age_h = (now - datetime.fromisoformat(rec["created_iso"])).total_seconds() / 3600
        if age_h > PENDING_NEWS_FLIP_EXPIRY_HOURS:
            print(f"  {rec['ticker']}: pending news-flip is {age_h:.1f}h old (> "
                  f"{PENDING_NEWS_FLIP_EXPIRY_HOURS:.0f}h) -- expired, discarding.")
            consumed_coins.append(coin)
            continue
        if coin in open_positions:
            print(f"  {rec['ticker']}: still shows an open {coin} position -- the earlier close "
                  f"may not have gone through yet, skipping (will retry once actually flat).")
            continue   # keep pending -- worth trying again next cycle, not discarded

        entry_px = live_mids.get(coin)
        if not entry_px:
            print(f"  {rec['ticker']}: couldn't get a current price -- skipping this cycle.")
            continue

        is_buy = rec["to_direction"] == "LONG"
        try:
            df = fetch_intraday(f"{coin}/USDC:USDC", interval="15m", limit=60)
            cv = float(df["close"].pct_change().rolling(20).std().iloc[-1])
            if not np.isfinite(cv) or cv <= 0:
                raise ValueError(f"non-finite/non-positive cv: {cv}")
        except Exception as e:
            print(f"  {rec['ticker']}: couldn't compute a fallback SL/TP ({e}) -- skipping this cycle.")
            continue
        sl_px, tp1_px = compute_squeeze_trade_levels(entry_px, cv, rec["to_direction"])
        sl_px = broker.round_price(coin, sl_px)
        tp1_px = broker.round_price(coin, tp1_px)

        leverage = max(1, round(rec.get("leverage") or 1))
        notional = max(rec.get("margin_used", 0.0), 0.0) * leverage
        sz = broker.round_size(coin, notional / entry_px) if notional > 0 else 0.0
        if sz <= 0:
            print(f"  {rec['ticker']}: no usable margin/leverage on the pending record ("
                  f"margin=${rec.get('margin_used', 0.0):,.2f}, {leverage}x) -- skipping, discarding.")
            consumed_coins.append(coin)
            continue

        tolerant_px = entry_px * (1 + ENTRY_PRICE_TOLERANCE if is_buy else 1 - ENTRY_PRICE_TOLERANCE)
        best_bid, best_ask = broker.get_best_bid_ask(coin)
        if is_buy and best_ask:
            tolerant_px = min(tolerant_px, best_ask * (1 + BOOK_PRICE_BUFFER))
        elif not is_buy and best_bid:
            tolerant_px = max(tolerant_px, best_bid * (1 - BOOK_PRICE_BUFFER))

        ob_mult = _orderbook_imbalance_size_multiplier(rec["ticker"], coin, rec["to_direction"], broker)
        if ob_mult < 1.0:
            sz = broker.round_size(coin, sz * ob_mult)
            print(f"  {rec['ticker']}: order book leaning against this {rec['to_direction']} flip -- "
                  f"size scaled x{ob_mult:.2f}.")
            if sz <= 0:
                print(f"  {rec['ticker']}: size rounds to 0 after order book imbalance scaling -- "
                      f"skipping this cycle (will retry).")
                continue

        try:
            broker.set_leverage(coin, leverage)
            entry_resp = _retry(lambda: broker.bracket_entry(coin, is_buy, sz, tolerant_px, sl_px))
            errors = _order_errors(entry_resp)
            if errors:
                raise RuntimeError("; ".join(errors))
            entry_oids = _order_oids(entry_resp)
            entry_oid = entry_oids[0] if entry_oids else None
            try:
                fresh_orders = broker.get_open_orders()
            except Exception:
                fresh_orders = []
            sl_oid = next((o.get("oid") for o in fresh_orders
                           if o.get("coin") == coin and o.get("oid") != entry_oid), None)
        except Exception as e:
            print(f"  {rec['ticker']}: CONFIRMED FLIP to {rec['to_direction']} FAILED to place: {e}")
            send_alert(f"{rec['ticker']}: confirmed news-flip to {rec['to_direction']} FAILED: {e} "
                       f"-- still pending, will retry next --confirm-news-flip.")
            continue   # keep pending -- a failed placement should be retryable, not silently dropped

        print(f"  {rec['ticker']}: CONFIRMED FLIP {rec['from_side']} -> {rec['to_direction']} -- "
              f"{sz} @ ~${tolerant_px:,.6g}, sl=${sl_px:,.6g}, tp=${tp1_px:,.6g} ({leverage}x).")
        send_alert(f"{rec['ticker']}: news-flip CONFIRMED and executed -- now {rec['to_direction']} "
                   f"{sz} @ ~${tolerant_px:,.6g} (was {rec['from_side']}). Reason: {rec['reason']}")
        new_rows.append({
            "timestamp": now.isoformat(), "mode": "LIVE", "ticker": rec["ticker"], "coin": coin,
            "direction": rec["to_direction"], "leverage": leverage, "entry_price": tolerant_px,
            "size": sz, "sl1": sl_px, "tp1": tp1_px, "tp1_sz": sz, "status": "PENDING",
            "closed": False, "sl_oid": sl_oid, "strategy": rec.get("strategy") or "meanrevert",
            "origin": "news_flip",
            "detail": f"confirmed news flip from {rec['from_side']}: {rec['reason']}",
        })
        consumed_coins.append(coin)

    if new_rows:
        _append_log(new_rows)
    for coin in consumed_coins:
        flip_state.pop(coin, None)
    _save_pending_news_flips_state(flip_state)


def _apply_pre_allocator_conviction_filter(trades, unenterable=None):
    """Drops meanrevert candidates below MEANREVERT_PRE_ALLOCATOR_MIN_CONVICTION,
    then keeps only the top MEANREVERT_PRE_ALLOCATOR_MAX_CANDIDATES by
    conviction -- see those constants' own comments for the 2026-09-15
    real-data motivation (a $199 account's risk budget getting spread by
    _run_portfolio_allocator()'s concave objective across 15-25 simultaneous
    candidates, most conviction 0.09-0.30, most then zeroed by its own
    floor-enforcement re-solve anyway -- diluting capital away from
    genuinely good candidates before the solve even ran).

    Pure function (no broker/network) so this is unit-testable on its own,
    same reasoning as _dedupe_cross_strategy_same_ticker_candidates() just
    below -- returns a NEW list (sorted by conviction descending), does not
    mutate `trades` in place, unlike that function (this one changes which
    candidates exist, not just their sizing, so in-place mutation would be
    the wrong contract here).

    unenterable (2026-10-29): optional predicate -- candidates it flags
    (already open/resting, under the liquidity floor) are kept, so their
    SKIPPED rows still log, but don't use up one of the top-N slots. Live
    10/29: NEAR/FET (already open) and SUPER (illiquid) held 3 of 10 slots
    while ENA/AVAX/PUMP were cut, leaving nothing enterable."""
    weak = [pl for pl in trades if pl["conviction"] < MEANREVERT_PRE_ALLOCATOR_MIN_CONVICTION]
    if weak:
        print(f"  Pre-allocator conviction floor ({MEANREVERT_PRE_ALLOCATOR_MIN_CONVICTION}): "
              f"dropping {len(weak)} weak candidate(s) before they dilute the allocator: "
              f"{_format_candidates_for_log(weak)}")
    kept = sorted((pl for pl in trades if pl["conviction"] >= MEANREVERT_PRE_ALLOCATOR_MIN_CONVICTION),
                  key=lambda p: -p["conviction"])
    passthrough = [pl for pl in kept if unenterable and unenterable(pl)]
    contenders = [pl for pl in kept if not (unenterable and unenterable(pl))]
    if len(contenders) > MEANREVERT_PRE_ALLOCATOR_MAX_CANDIDATES:
        dropped = contenders[MEANREVERT_PRE_ALLOCATOR_MAX_CANDIDATES:]
        print(f"  Pre-allocator candidate cap ({MEANREVERT_PRE_ALLOCATOR_MAX_CANDIDATES}): "
              f"dropping {len(dropped)} more (lowest conviction of an unusually broad day): "
              f"{_format_candidates_for_log(dropped)}")
        contenders = contenders[:MEANREVERT_PRE_ALLOCATOR_MAX_CANDIDATES]
    return sorted(contenders + passthrough, key=lambda p: -p["conviction"])


def _apply_meanrevert_max_stop_veto(plans, max_stop_pct=MEANREVERT_MAX_STOP_PCT):
    """Drops any meanrevert candidate whose sl1 implies a stop distance
    wider than max_stop_pct -- see that constant's own comment for the
    real finding this backstops (67 of 137 closed meanrevert trades,
    -$79.73, concentrated almost entirely beyond this exact threshold).
    Same veto (not resize) philosophy as _apply_momentum_max_stop_veto(),
    just meanrevert's own data-supported breakpoint -- the two strategies
    use completely different SL formulas, so there's no reason to expect
    the same cutoff, and this is a SEPARATE constant/function rather than
    a shared one for exactly that reason.

    Returns a NEW list (never mutates `plans`), same convention as
    _exclude_already_positioned_from_allocator() -- called directly on
    `trades` in run_once(), right after the pre-allocator conviction
    filter and before the cross-strategy dedupe, so a vetoed candidate
    never reaches coin resolution, sizing, or the allocator at all."""
    kept = []
    for pl in plans:
        entry, sl1 = pl.get("entry"), pl.get("sl1")
        if not entry or sl1 is None:
            kept.append(pl)   # fail-open -- never block a candidate on malformed/missing data
            continue
        stop_pct = abs(entry - sl1) / entry
        if stop_pct > max_stop_pct + STOP_CAP_FLOAT_TOLERANCE:
            print(f"  {pl['ticker']}: meanrevert {pl.get('direction')} vetoed -- implied stop "
                  f"{stop_pct:.1%} exceeds the {max_stop_pct:.1%} cap (wide-stop meanrevert "
                  f"trades are this bot's second-biggest loss driver -- see MEANREVERT_MAX_STOP_PCT).")
            continue
        kept.append(pl)
    return kept


def _counter_breakout_reason(direction, strength):
    """Why a meanrevert entry in `direction` fights the momentum screener's
    read of this coin, or None if it doesn't. A SHORT fights a strong
    EXPLOSIVE breakout; a LONG fights a strong EXHAUSTION top. "Strong" =
    the 4h score alone clears MEANREVERT_COUNTER_BREAKOUT_SWING_MIN, or the
    15m score clears _DAY_MIN on a real volume surge (_VOLZ_MIN)."""
    key = {"SHORT": "explosion", "LONG": "exhaustion"}.get(direction)
    if key is None or not strength:
        return None
    sw = strength.get(f"sw_{key}")
    dy = strength.get(f"dy_{key}")
    vz = strength.get("dy_vol_z")
    label = "EXPLOSIVE breakout" if key == "explosion" else "EXHAUSTION top"
    if sw is not None and sw >= MEANREVERT_COUNTER_BREAKOUT_SWING_MIN:
        return f"4h {label} score {sw:.0f} >= {MEANREVERT_COUNTER_BREAKOUT_SWING_MIN:.0f}"
    if (dy is not None and vz is not None and dy >= MEANREVERT_COUNTER_BREAKOUT_DAY_MIN
            and vz >= MEANREVERT_COUNTER_BREAKOUT_VOLZ_MIN):
        return (f"15m {label} score {dy:.0f} on a {vz:+.1f}σ volume surge "
                f"(>= {MEANREVERT_COUNTER_BREAKOUT_DAY_MIN:.0f} / {MEANREVERT_COUNTER_BREAKOUT_VOLZ_MIN:.0f}σ)")
    return None


def _apply_meanrevert_counter_breakout_veto(plans, strength_by_coin, resolve_coin):
    """Drops meanrevert candidates that bet against a strong momentum read on
    the same coin (2026-10-27, kPEPE: meanrevert shorted at conviction 0.19
    while the screener ranked it a top EXPLOSIVE breakout -- 4h 87.0, 15m
    70.3 on a +3.5σ volume surge -- and it ran +4% into the stop). Returns a
    NEW list. Fails open when the momentum scan has no data for a coin
    (momentum disabled, scan failed, coin outside its universe)."""
    kept = []
    for pl in plans:
        try:
            coin = resolve_coin(pl["ticker"])
        except KeyError:
            coin = None
        reason = _counter_breakout_reason(pl.get("direction"), strength_by_coin.get(coin))
        if reason:
            print(f"  {pl['ticker']}: meanrevert {pl['direction']} vetoed -- fights the momentum "
                  f"screener's {reason} on this coin (kPEPE 2026-10-27 pattern).")
            continue
        kept.append(pl)
    return kept


def _clamp_nudged_stop_to_strategy_cap(entry, nudged_sl1, is_buy, strategy, signal_type=None):
    """nudge_stop_away_from_round_number() runs AFTER each strategy's own
    max-stop veto has already passed a candidate's ORIGINAL sl1 -- see
    _apply_momentum_max_stop_veto()/_apply_meanrevert_max_stop_veto(),
    both called upstream on `trades`/`momentum_plans`, well before
    _process_ticker()/_process_momentum_ticker() ever runs the nudge. The
    nudge ONLY ever widens the stop (its own docstring: "ONLY ever pushes
    the stop FURTHER from entry, never tighter"), so a candidate that
    cleared the veto by a hair can come out the other side of the nudge
    OVER the cap, with nothing downstream left to catch it.

    Real, confirmed finding 2026-10-02: CHIP's meanrevert LONG cleared
    _apply_meanrevert_max_stop_veto() at an un-nudged 9.99% (just under
    the 10% cap) three separate times, then nudge_stop_away_from_round_
    number() (its sl1 sat 0.29% from the 0.0375 round level, inside the
    nudge's own 0.3% trigger buffer) pushed it to 10.26% every time --
    a real stop wider than the cap was ever supposed to allow, submitted
    to the exchange as-is, three times, in a process already confirmed to
    be running the current (10%-cap) code the whole time. Same cap
    sources/cascade_continuation exemption as reconcile_tranches()'s own
    tranche-2 finalize clamp (a different call site hitting the same
    underlying problem: a post-veto adjustment widening a stop the veto
    already approved) -- clamps back to the cap rather than reverting the
    nudge outright, so the round-number stop-hunt protection this was
    built for is still honored up to the cap boundary."""
    if signal_type == "cascade_continuation":
        return nudged_sl1
    if strategy == "momentum":
        cap = MOMENTUM_STOP_CAP_BY_SIGNAL_TYPE.get(signal_type, MOMENTUM_MAX_STOP_PCT)
    elif strategy == "meanrevert":
        cap = MEANREVERT_MAX_STOP_PCT
    else:
        return nudged_sl1
    max_dist = entry * cap
    if abs(entry - nudged_sl1) <= max_dist:
        return nudged_sl1
    return entry - max_dist if is_buy else entry + max_dist


def _format_candidates_for_log(plans):
    return ", ".join(f"{p['ticker']}({p['conviction']:.2f})" for p in plans)


def _rescue_leverage_for_margin_floor(notional, leverage):
    """If a trade misses MIN_TRADE_MARGIN_FLOOR only because of HOW MUCH
    LEVERAGE was applied -- not because the notional itself is too small
    -- returns a reduced leverage that clears the floor instead of the
    trade being skipped outright.

    2026-09-16, real finding the same night RISK_PROFILES["main"]
    ["max_leverage"] was raised to 25x (explicit user request, "i want
    to trade with max leverage"): raising that ceiling pushed
    calc_leverage() to size several otherwise-healthy, well-allocated
    candidates (real example: DOGE, $56 notional -- comfortably clears
    MIN_TRADE_NOTIONAL_FLOOR -- but only $6.15 margin at the leverage
    calc_leverage() chose) at HIGHER leverage than before, which SHRINKS
    margin for the same notional (margin = notional/leverage -- the
    dollars at risk if the stop is hit is set by price levels and
    notional, NOT by leverage; leverage only changes how much of the
    account's margin/collateral backs the position). The leverage
    increase was making MORE trades miss the margin floor, not fewer --
    exactly backwards from the intended effect, and confirmed live: a
    string of DOGE/FARTCOIN/MORPHO cycles all skipped on margin despite
    real notional flowing to them post-pre-allocator-fix.

    Reducing leverage for a single trade changes NOTHING about that
    trade's risk (same stop price, same dollars lost if hit) -- it only
    uses more of the account's margin/buying power for this one
    position, leaving less free margin for others that cycle. Given the
    choice between that and skipping an otherwise-good, adequately-sized
    candidate entirely, using more margin is the better trade.

    Returns the rescued leverage (float, clamped to RESCUE_LEVERAGE_MIN)
    if the notional alone can support at least MIN_TRADE_MARGIN_FLOOR of
    margin at SOME leverage >= that floor, else None (genuinely too
    small -- no leverage adjustment can save it; the notional-floor
    check earlier would already have caught this case, this is a second
    line of defense in case it didn't)."""
    if notional < MIN_TRADE_MARGIN_FLOOR:
        return None   # not a leverage problem -- notional itself is too small even fully unlevered
    max_leverage_for_floor = notional / MIN_TRADE_MARGIN_FLOOR
    if max_leverage_for_floor >= leverage:
        return None   # margin shortfall isn't actually caused by leverage -- nothing to rescue
    return max(RESCUE_LEVERAGE_MIN, max_leverage_for_floor)


def _apply_hard_position_cap(plans):
    """Clamps every plan's position_pct to HARD_MAX_SINGLE_POSITION_PCT,
    shrinking shares proportionally when it fires -- see that constant's
    own comment for why this exists as a step SEPARATE from and always
    run AFTER _run_portfolio_allocator(), not merged into it (defense in
    depth against that optimizer failing or its fallback path leaving a
    candidate at an uncapped raw size).

    Pure function, no broker/network -- mutates `plans` in place (shares/
    position_pct), same contract as _run_portfolio_allocator()'s own
    write-back. Silently a no-op for any plan missing "position_pct" or
    "shares" (nothing to clamp -- e.g. a plan the allocator already
    zeroed to 0%)."""
    for pl in plans:
        pct = pl.get("position_pct")
        if pct is None or pct <= HARD_MAX_SINGLE_POSITION_PCT:
            continue
        shrink = HARD_MAX_SINGLE_POSITION_PCT / pct
        pl["shares"] = pl.get("shares", 0.0) * shrink
        pl["position_pct"] = HARD_MAX_SINGLE_POSITION_PCT
        print(f"  !! {pl.get('ticker')}: HARD per-position cap fired -- {pct:.1f}% of "
              f"equity clamped to {HARD_MAX_SINGLE_POSITION_PCT:.0f}% (insurance against "
              f"an optimizer failure/miscalibration -- not expected in normal operation, "
              f"worth investigating why the allocator allowed this).")


def _dedupe_cross_strategy_same_ticker_candidates(trades, momentum_actionable, news_actionable):
    """BUG FIXED 2026-09-14 (found auditing _run_portfolio_allocator() after a
    real-log review turned up FIL shorted by BOTH momentum and meanrevert
    ~6h apart on 2026-09-13, -$43.05 and -$44.51 -- a cross-CYCLE version of
    the same conceptual collision this fixes; auditing the allocator's own
    code for the SAME-cycle version turned up something worse). The
    meanrevert-vs-momentum conflict resolver upstream only fires when the
    two strategies want OPPOSITE directions on the same coin (mr_dir !=
    mo_dir) -- it never catches the case where they agree (both SHORT,
    say), and news is explicitly NOT folded into that matrix at all. So the
    SAME ticker could reach _run_portfolio_allocator() in more than one of
    trades/momentum_actionable/news_actionable at once -- and that function
    keys its candidates/scales/by_ticker dicts on plain ticker. A dict
    can't hold two values under one key: ONE strategy's plan object
    silently ate BOTH write-backs (scaled down TWICE, since the write-back
    loop always resolved the same key to the same object) while the OTHER
    kept its completely RAW, un-throttled shares and went on to actually
    enter -- bypassing every portfolio-level risk/margin constraint that
    function exists to enforce.

    Fixed HERE, before any candidate reaches the allocator, rather than
    inside it -- deduping post-hoc in there risks breaking the
    pair_tail_dep correlation lookups, which key on real tickers from
    18_copula_risk.py's own output and would need every candidate's "id"
    to stay a plain ticker to keep matching. Same tie-break precedent
    adopt_unprotected_positions() already uses for the analogous ADOPTED-
    position collision: meanrevert wins over momentum, momentum wins over
    news (established > newer/less-proven), loudly printed rather than
    silently dropped.

    Mutates all three lists IN PLACE via slice-assignment (not rebinding)
    so every downstream loop -- not just the allocator -- sees the same,
    single, correctly-sized candidate per ticker this cycle. Returns the
    set of tickers that had a collision (empty set means nothing dropped),
    mainly so a caller/test can assert on what happened without parsing
    print output."""
    seen_tickers = set()
    dropped = set()
    for strategy_name, plan_list in (("meanrevert", trades), ("momentum", momentum_actionable),
                                     ("news", news_actionable)):
        kept = []
        for pl in plan_list:
            t = pl.get("ticker")
            if t in seen_tickers:
                print(f"  !! {t}: another strategy already has a candidate for this ticker this "
                      f"cycle -- dropping {strategy_name}'s (first-listed strategy wins) rather "
                      f"than letting both reach the portfolio allocator under one shared key.")
                dropped.add(t)
                continue
            seen_tickers.add(t)
            kept.append(pl)
        plan_list[:] = kept
    return dropped


def _cap_same_direction_concentration(trades, momentum_actionable, news_actionable,
                                      max_per_direction=MAX_SAME_DIRECTION_NEW_ENTRIES_PER_CYCLE,
                                      cannot_enter=None):
    """Caps how many NEW candidates the SAME strategy can send in the SAME
    direction in one cycle, keeping the highest-conviction ones and
    dropping the rest -- see MAX_SAME_DIRECTION_NEW_ENTRIES_PER_CYCLE's own
    comment for the real incident (2026-09-24, -$40.95 from 4 simultaneous
    meanrevert SHORTs) this backstops.

    Deliberately separate from, and runs AFTER,
    _dedupe_cross_strategy_same_ticker_candidates(): that resolves same-
    TICKER collisions ACROSS strategies; this resolves same-DIRECTION
    volume WITHIN one strategy's own candidate list -- a different failure
    mode (independent tickers, not a shared one), same "before anything
    reaches the allocator" timing so a cut candidate never gets sized,
    never reaches _run_portfolio_allocator(), and never enters.

    Each of meanrevert/momentum/news is capped independently (a strategy
    with 3 simultaneous LONGs doesn't count against another strategy's
    SHORTs, or against its own LONGs vs SHORTs) -- concentration risk is
    about one screener repeating the same directional read across
    tickers, not raw candidate count.

    Mutates all three lists in place via slice-assignment, matching
    _dedupe_cross_strategy_same_ticker_candidates()'s convention (unlike
    _exclude_already_positioned_from_allocator()'s return-a-new-list
    convention) -- this cut IS final: a dropped candidate should never
    reach _process_ticker()/_process_momentum_ticker() at all, not just be
    hidden from the allocator's budget math.

    `cannot_enter(plan, is_meanrevert)` (optional): candidates it flags --
    coin already open/resting, or below the liquidity floor -- don't use up
    a slot and aren't cut here (their own SKIPPED row is logged at entry
    time as before). 2026-11-06, live: ETH (already open) held one of the 2
    SHORT slots alongside PAXG, so LTC's daily-breakout SHORT was dropped
    while ETH itself could never enter.

    Returns the set of tickers dropped, so a caller/test can assert on
    what happened without parsing print output."""
    dropped = set()
    for strategy_name, plan_list in (("meanrevert", trades), ("momentum", momentum_actionable),
                                     ("news", news_actionable)):
        cut_tickers = set()
        for direction in ("LONG", "SHORT"):
            group = [pl for pl in plan_list if pl.get("direction") == direction
                     and not (cannot_enter and cannot_enter(pl, strategy_name == "meanrevert"))]
            if len(group) <= max_per_direction:
                continue
            group.sort(key=lambda pl: pl.get("conviction", 0.0), reverse=True)
            for pl in group[max_per_direction:]:
                print(f"  !! {pl['ticker']}: concentration cap -- {strategy_name} already has "
                      f"{max_per_direction} higher-conviction {direction} candidate(s) this "
                      f"cycle (of {len(group)} total) -- dropping to avoid stacking correlated "
                      f"same-direction risk into one cycle.")
                cut_tickers.add(pl["ticker"])
        if cut_tickers:
            dropped |= cut_tickers
            plan_list[:] = [pl for pl in plan_list if pl["ticker"] not in cut_tickers]
    return dropped


def _exclude_already_positioned_from_allocator(plans, dl, broker, open_positions, resting_coins, is_meanrevert):
    """Returns a NEW list (never mutates `plans`) with any candidate whose
    coin already has an open position or a resting entry bracket removed
    -- 2026-09-30, real capital-efficiency gap found live: _run_portfolio_
    allocator() had no visibility into this at all, so a real cycle with
    10 candidates (3 of them -- SUI/JTO/XLM -- already open/already
    resting) still budgeted real notional for all 10 ($220.18 of $715.13,
    31%, going to the 3 that were always going to be skipped moments
    later at entry time) before the 7 genuinely actionable candidates
    split whatever was left over.

    Deliberately returns a NEW list rather than filtering `plans` in
    place (unlike _dedupe_cross_strategy_same_ticker_candidates() just
    above, which mutates on purpose): the caller still passes the FULL,
    unfiltered trades/momentum_actionable/news_actionable on to the entry
    loop afterward, so an excluded candidate's own "position already
    open"/"already has a resting entry bracket" SKIPPED row still gets
    logged exactly as it always has -- this only keeps that candidate's
    raw, unscaled size OUT of what the allocator budgets against, since
    _process_*_ticker()'s own check rejects it before that size is ever
    used for a real order regardless of what the allocator would have
    scaled it to.

    Coin resolution mirrors resolve_coin() (meanrevert) / broker.
    resolve_native_coin() (momentum/news) exactly -- same two paths
    _process_ticker()/_process_momentum_ticker() themselves use. Fail-
    open on any resolution error: a candidate is only ever excluded on
    POSITIVE confirmation it's a duplicate, never on uncertainty, so a
    resolution failure just falls back to today's pre-2026-09-30
    behavior for that one ticker (included, later skipped at entry
    time as before)."""
    kept = []
    for pl in plans:
        try:
            coin = (resolve_coin(pl["ticker"], dl, broker) if is_meanrevert
                    else broker.resolve_native_coin(pl["ticker"]))
        except Exception:
            coin = None
        if coin is not None and (coin in open_positions or coin in resting_coins):
            continue
        # Same gap for the liquidity floor (2026-10-29, live: LDO $431 + SUPER
        # $175 of a $747 allocation, both then skipped at entry for < $3M 24h
        # volume). _liquidity_skip_reason() fails open, so only a confirmed
        # sub-floor coin is excluded.
        if coin is not None and _liquidity_skip_reason(broker, coin):
            continue
        # Same for the meanrevert 4h trend filter -- a blocked plan shouldn't
        # take an allocation slot from one that can actually enter.
        if (is_meanrevert and coin is not None
                and _trend_skip_reason(_meanrevert_symbol(pl["ticker"], dl, coin), pl.get("direction"))):
            continue
        kept.append(pl)
    return kept


def _run_portfolio_allocator(trades, momentum_actionable, existing_margin_used,
                             equity, utilization_ceiling, assets_data):
    """
    LIVE (2026-09-13, promoted from shadow-only after real-data validation
    below) -- replaces apply_portfolio_risk_adjustments()'s gross-exposure
    + copula-concentration stages AND MAX_CONCURRENT_NEW_ENTRIES's hard
    top-N truncation with ONE joint solve (see portfolio_allocator.py's
    own module docstring for the full math and the real bugs this
    replacement fixes). Mutates every plan in `trades`/`momentum_actionable`
    IN PLACE (shares/position_pct scaled down per the solve) -- same
    contract apply_portfolio_risk_adjustments() had, so nothing downstream
    (the entry loops, _fit_plan_to_utilization_ceiling as a defensive
    backstop) needs to change.

    VALIDATION BEFORE THIS WAS EVER LIVE (this exact function ran in
    shadow/observe-only mode first, against real momentum candidates and
    real account numbers, before being flipped to actually apply its
    result) caught THREE real bugs, none of which a synthetic test alone
    surfaced:
      1. portfolio_allocator's original LINEAR objective put 100% of the
         real margin budget into the single highest-conviction candidate
         (ETH, conviction 0.53) and zeroed 5 other real, live SHORT
         signals (all conviction 0.45) -- fixed by switching to a concave
         (sqrt) objective, see that module's docstring.
      2. Its floor-enforcement re-solve zeroed EVERY below-floor candidate
         in one pass instead of one at a time -- against a real tight
         budget ($19.80 margin available), that zeroed all 6 real
         candidates together even though the same budget comfortably
         funds the best one alone. Fixed to remove one (the worst
         offender) per pass.
      3. THIS function's own pair_tail_dep key parsing split on "-"
         instead of "/" (18_copula_risk.py's real key format is
         "TICKA/TICKB") -- the correlation constraint was silently inert
         against real copula output until this was caught and fixed.
    Confirmed via real account numbers (2026-09-13): normal-budget cycle
    matched the old heuristic's total deployment almost exactly ($237.25
    vs $237.23) with a more principled conviction tilt; a tight-budget
    cycle used the FULL real margin budget ($19.80/$19.80) where the old
    two-stage heuristic left $3.77 of real capacity unused (no visibility
    into the true margin constraint until its separate, order-dependent
    ceiling-fit ran afterward).

    Best-effort: any failure here falls back to leaving `trades`/
    `momentum_actionable` at their RAW per-ticker sizes (pre any
    portfolio-level scaling) rather than raising and killing the cycle --
    _fit_plan_to_utilization_ceiling() downstream is still a real
    (if cruder) backstop against a raw size blowing the margin budget in
    that case, same safety net that existed before this module did.
    """
    try:
        all_plans = trades + momentum_actionable
        candidates = []
        for pl in all_plans:
            shares, entry, leverage = pl.get("shares"), pl.get("entry"), pl.get("leverage")
            if not shares or not entry or not leverage:
                continue
            notional = abs(shares) * entry
            margin = notional / leverage
            if notional <= 0 or margin <= 0:
                continue
            candidates.append({"id": pl["ticker"], "conviction": pl.get("conviction", 0.5),
                               "notional": notional, "margin": margin})
        if not candidates:
            return

        pair_tail_dep = {}
        risk_mult = None
        if assets_data and getattr(_r17, "COPULA_AVAILABLE", False):
            try:
                positions = [(pl["ticker"], pl["direction"], pl.get("position_pct", 0.0)) for pl in all_plans]
                risk_mult, pair_risks = _r17.get_concentration_adjustment(assets_data, positions)
                pair_tail_dep = {tuple(k.split("/", 1)): v for k, v in (pair_risks or {}).items()}
                print(f"\n  {'─'*56}\n  CONCENTRATION RISK CHECK (Copula Tail Dependence)\n  {'─'*56}")
                print(f"  Risk multiplier: {risk_mult:.2f}x (informational -- portfolio_allocator "
                      f"applies per-PAIR tail-dependence constraints directly, not this scalar)")
                correlated = {k: v for k, v in pair_risks.items() if v > portfolio_allocator.PAIR_TAIL_DEP_THRESHOLD}
                if correlated:
                    print(f"  Correlated pairs (tail dep > {portfolio_allocator.PAIR_TAIL_DEP_THRESHOLD:.0%}, "
                          f"each constrained individually):")
                    for pair, td in sorted(correlated.items(), key=lambda x: -x[1]):
                        print(f"    {pair}: {td:.3f}")
            except Exception as e:
                print(f"  Copula check failed (non-fatal, allocator runs without pairwise constraints): {e}")
                pair_tail_dep = {}

        raw_total_notional = sum(c["notional"] for c in candidates)
        scales, diag = portfolio_allocator.allocate_capital(
            candidates, existing_margin_used=existing_margin_used, equity=equity,
            utilization_ceiling_pct=utilization_ceiling,
            max_gross_exposure_pct=getattr(_r17, "MAX_GROSS_EXPOSURE_PCT", 100.0),
            pair_tail_dep=pair_tail_dep, min_trade_notional_floor=MIN_TRADE_NOTIONAL_FLOOR,
        )
        if diag.get("solver") == "fallback":
            print(f"  !! portfolio_allocator: cvxpy solve failed/unavailable this cycle -- used the "
                  f"conservative proportional fallback (status: {diag.get('status')}).")

        by_ticker = {pl["ticker"]: pl for pl in all_plans}
        rows = []
        final_total_notional = 0.0
        for c in candidates:
            pl = by_ticker[c["id"]]
            scale = scales.get(c["id"], 0.0)
            pl["shares"] *= scale
            if "position_pct" in pl:
                pl["position_pct"] *= scale
            final_notional = scale * c["notional"]
            final_total_notional += final_notional
            rows.append({"timestamp": _utc_now_naive().isoformat(), "ticker": c["id"],
                        "conviction": c["conviction"], "raw_notional": c["notional"],
                        "raw_margin": c["margin"], "allocator_scale": scale,
                        "final_notional": final_notional, "solver": diag.get("solver"),
                        "status": diag.get("status")})

        print(f"\n  portfolio_allocator: {len(candidates)} candidate(s), raw notional "
              f"${raw_total_notional:,.2f} ({raw_total_notional/equity*100:.0f}% of equity, "
              f"pre-allocation) -> ${final_total_notional:,.2f} after joint allocation "
              f"(solver={diag.get('solver')}).")
        for c in candidates:
            s = scales.get(c["id"], 0.0)
            print(f"    {c['id']}: conviction={c['conviction']:.2f}  scale={s:.2f}  "
                  f"notional=${s*c['notional']:,.2f}")

        alloc_df = pd.concat([_load_shadow_allocator_log(), pd.DataFrame(rows)], ignore_index=True)
        alloc_df.to_csv(SHADOW_ALLOCATOR_LOG_PATH, index=False)
    except Exception as e:
        print(f"  !! portfolio_allocator failed entirely this cycle ({e}) -- leaving candidates at "
              f"their RAW per-ticker sizes; _fit_plan_to_utilization_ceiling() below is still a "
              f"backstop against the margin budget.")


def _load_shadow_allocator_log():
    if os.path.exists(SHADOW_ALLOCATOR_LOG_PATH):
        try:
            return pd.read_csv(SHADOW_ALLOCATOR_LOG_PATH)
        except Exception:
            pass
    return pd.DataFrame()


def run_once(broker, dl, args, mode, do_meanrevert=True, do_momentum=False):
    global _cached_plans_meanrevert, _cached_plan_by_coin_meanrevert, _cached_plan_direction_by_coin_meanrevert
    global _cached_plan_by_coin_momentum, _cached_plan_direction_by_coin_momentum
    global _cached_squeeze_pctile_by_coin, _cached_momentum_strength_by_coin
    _r17.refresh_signal_weights()   # pick up any predictions Script 29 has graded since this process started
    print("=" * 70)
    print(f"  SCRIPT 30 — LIVE ORDER EXECUTION  [{mode}]")
    print(f"  {datetime.now():%Y-%m-%d %H:%M}")  # naive-ok: cosmetic console header only
    if getattr(args, "shadow", False):
        print("  SHADOW MODE — NO new entries will be sent; would-be entries go to the shadow book."
              + ("  Existing positions are still managed live." if args.live else ""))
    elif args.live:
        print("  !! LIVE MODE — real orders will be sent to Hyperliquid.")
    else:
        print("  DRY RUN — no orders will be sent. Pass --live to actually trade.")
    print("=" * 70)

    if args.tickers:
        lookup = {**dl.COMMON_SYMBOLS, **dl.SYMBOLS}
        ov = {t: lookup[t] for t in args.tickers if t in lookup}
        if ov:
            dl.SYMBOLS = ov
            print(f"[30] Tickers restricted to: {list(dl.SYMBOLS.keys())}")
        else:
            print(f"[30] Warning: none of {args.tickers} found — using full universe.")

    equity = broker.get_equity()
    open_positions = broker.get_open_positions()
    try:
        open_orders = broker.get_open_orders()
    except Exception:
        open_orders = []
    if getattr(args, "shadow", False):
        print("\n  [shadow] refreshing the shadow book on fresh candles...")
        shadow_tracker.update()
        for _ln in shadow_tracker.summary_lines():
            print(_ln)
    resting_coins = {o.get("coin") for o in open_orders} | _shadow_busy_coins(args)
    print(f"\n  Account equity: ${equity:,.2f}")
    print(f"  Open positions on Hyperliquid: {list(open_positions.keys()) or 'none'}")
    print(f"  Resting entry brackets: {list(resting_coins) or 'none'}")

    _append_log([])   # rows a previous cycle couldn't save (locked CSV) -- before anything reads the log

    print("\n  Reconciling pending entry brackets (filled -> attach TP, expired -> stop tracking)...")
    log_df, newly_filled = reconcile_pending_entries(broker, open_positions, resting_coins, live=args.live)
    for t in newly_filled:
        print(f"  {t['ticker']} ({t['coin']}) bracket filled — TP1/TP2 now attached.")

    print("\n  Reconciling tranche-2 (add) outcomes...")
    log_df, tranche_finalized = reconcile_tranches(broker, open_positions, open_orders, live=args.live)
    for t in tranche_finalized:
        print(f"  {t['ticker']} ({t['coin']}) tranche 2 filled — avg entry {t['avg_price']:.6g}, "
              f"final stop recomputed.")

    print("\n  Reconciling prior live orders against actual fills...")
    # Bookkeeping only (closed-trade P&L) -- a failure here must not skip the
    # adoption/stop-coverage/management passes below (2026-10-30: 4 loop
    # cycles died here on a locked CSV or a mid-call network drop).
    try:
        log_df, newly_closed = reconcile_live_orders(broker)
    except Exception as e:
        print(f"  !! close reconciliation failed ({e}) -- retried next cycle; protection still runs.")
        log_df, newly_closed = _load_log(), []
    for t in newly_closed:
        print(f"  {t['ticker']} ({t['coin']}) closed — exit~${t['exit_px']:,.2f}  pnl=${t['pnl']:+,.2f}")
    breakdown = compute_track_record_breakdown(log_df)
    if breakdown is None:
        print("  No closed main-book trades yet.")
    else:
        combined = breakdown["combined"]
        print(f"  Main-book track record (meanrevert/momentum/news; excludes alt packages): "
              f"{combined['win_rate']:.1%} win rate  "
              f"({combined['n_wins']}/{combined['n_trades']} closed trades)  "
              f"total pnl=${combined['total_pnl']:+,.2f} (net of fees)")
        for label, stats in breakdown["by_origin"].items():
            print(f"    {label}: {stats['win_rate']:.1%} win rate  "
                  f"({stats['n_wins']}/{stats['n_trades']} closed trades)  "
                  f"total pnl=${stats['total_pnl']:+,.2f}")
    if args.live and args.profile == "main":
        try:
            alt_summary = _cached_alt_pnl_summary(args.profile)
        except Exception as e:
            print(f"  [alt P&L] unavailable this cycle ({e}); main-book total above excludes alt packages.")
        else:
            alt_n = alt_summary["n_trades"]
            alt_pnl = alt_summary["total_pnl"]
            print(f"  Alt packages: {alt_summary['n_wins']}/{alt_n} winning closed trades  "
                  f"total pnl=${alt_pnl:+,.2f} (net of fees; funding strategies include funding)")
            all_bot = _all_bot_realized_summary(breakdown, alt_summary)
            print(f"  All bot strategies: {all_bot['n_wins']}/{all_bot['n_trades']} winning closed trades; "
                  f"realized pnl=${all_bot['total_pnl']:+,.2f} "
                  "(main book + alt packages; net of fees)")
    # Keep the clean main-book record separate from alt-package results below.
    try:
        clean = log_df[pd.to_datetime(log_df["timestamp"], format="mixed") >= pd.Timestamp(CLEAN_DATA_START)]
        clean_bd = compute_track_record_breakdown(clean) if not clean.empty else None
        if clean_bd is None:
            print(f"  Clean main-book record (since {CLEAN_DATA_START[:10]}): no closed trades yet.")
        else:
            c = clean_bd["by_origin"].get("automated (this bot)")
            if c is None:
                print(f"  Clean main-book record (since {CLEAN_DATA_START[:10]}, bot only): "
                      "no closed bot trades yet.")
            else:
                print(f"  Clean main-book record (since {CLEAN_DATA_START[:10]}, bot only): "
                      f"{c['win_rate']:.1%} win rate  "
                      f"({c['n_wins']}/{c['n_trades']} closed trades)  total pnl=${c['total_pnl']:+,.2f}")
    except Exception as e:
        print(f"  Clean record unavailable ({e})")

    # Fetched once per cycle (one bulk /info call), not once per ticker --
    # a fresher execution anchor than plan["entry"]'s daily-bar close, used
    # by _process_ticker()/_process_momentum_ticker() below. Best-effort:
    # a failed fetch degrades to exactly today's flat-percentage-tolerance
    # behavior (see MAX_ANCHOR_DIVERGENCE_PCT), never blocks the cycle.
    try:
        live_mids = broker.get_live_mids()
    except Exception as e:
        print(f"  live mids fetch failed ({e}) -- entry pricing falls back to plan anchor this cycle.")
        live_mids = {}

    if args.confirm_news_flip is not None:
        print("\n  Executing confirmed news-flip(s)...")
        _execute_confirmed_news_flips(broker, args.confirm_news_flip, live_mids, live=_real_entries(args))
        if args.live:
            open_positions = broker.get_open_positions()
            try:
                open_orders = broker.get_open_orders()
            except Exception:
                open_orders = []
            resting_coins = {o.get("coin") for o in open_orders} | _shadow_busy_coins(args)

    # Plans are generated unconditionally, even if the gates further down
    # are about to block NEW entries this cycle -- manage_open_positions()
    # (profit ratchet, signal-invalidation close) needs this cycle's fresh
    # signal regardless of whether opening new exposure is currently allowed.
    profile_preset = RISK_PROFILES[args.profile]

    # A scan/data failure must not abort the cycle (2026-10-08, live: two
    # cycles died on an API 429 inside a SCAN, and since scans run before
    # management, that also skipped re-protection / stop-gap cover / TP attach
    # -- exactly when protection matters). Fall back to the off-tick path:
    # cached plans, no NEW meanrevert entries this cycle, management still runs.
    if do_meanrevert:
        try:
            assets_data = load_all_assets(period_days=LOOKBACK_DAYS)
        except Exception as e:
            print(f"\n  !! meanrevert market-data load FAILED ({e}) -- skipping NEW meanrevert entries this "
                  f"cycle; management/protection still runs on cached plans.")
            do_meanrevert = False
    if do_meanrevert:
        # verbose=True (2026-09-30, real gap found live): this call's own default
        # (verbose=False) prints NOTHING while it runs, no matter how long it
        # takes -- a cold cache (any ticker whose funding data is >12h stale,
        # load_all_funding's own TTL) can genuinely take several minutes for a
        # ~80-ticker universe, and with zero console output in between it reads
        # exactly like a silent hang/crash. Confirmed live: mistaken for one
        # after a restart interrupted the usual every-5min refresh cadence
        # long enough for a real chunk of the universe to go stale at once.
        # verbose=True gets its own "Fetching funding rate history for N
        # symbols..." / "Loaded funding for N/M symbols in X.Xs" prints for
        # free -- no new logic, just turning on what the function already knows
        # how to report.
        load_all_funding(symbols={t: (dl.SYMBOLS.get(t) or dl.COMMON_SYMBOLS.get(t))
                                   for t in assets_data if (dl.SYMBOLS.get(t) or dl.COMMON_SYMBOLS.get(t))},
                          verbose=True)

        # None values mean "use 17_trade_planner.py's own module constants" --
        # only pass an override through when this profile actually sets one, so
        # "main"/"testnet" call generate_plan() exactly as before this feature.
        # "exchange_max" (main's own max_leverage, see RISK_PROFILES's own
        # comment) needs broker.get_max_leverage(coin) -- not available yet
        # at this shared-dict-building point (no ticker) -- so it's excluded
        # here and resolved PER-TICKER instead, inside _build_plan_for_ticker
        # below.
        use_exchange_max_leverage = profile_preset["max_leverage"] == "exchange_max"
        plan_kwargs = {k: v for k, v in {
            "max_risk_pct": profile_preset["max_risk_pct"],
            "max_leverage": None if use_exchange_max_leverage else profile_preset["max_leverage"],
            "max_position_pct": profile_preset["max_position_pct"],
            "quantile_extreme_pct": profile_preset["quantile_extreme_pct"],
        }.items() if v is not None}

        plans = []
        # Caps how many NEW (cache-miss) quantile-timeframe sweeps run THIS
        # cycle -- each sweep is a full 3-interval backtest (measured
        # 2026-07-28: ~15-60s/ticker). Caught for real: with only BTC's
        # cache warm, the first cycle after this feature shipped blocked a
        # LIVE --loop cycle for 15+ minutes evaluating ~57 cold tickers
        # sequentially, inline, before any position could be managed or any
        # order placed. A ticker not resolved this cycle just falls back to
        # "1d" below (today's exact pre-feature behavior, always safe) and
        # gets picked up on a later cycle -- the cache is 24h-TTL, so the
        # whole universe warms gradually over a few hours instead of
        # blocking one cycle for the entire cost up front.
        QUANTILE_TIMEFRAME_SWEEP_BUDGET_PER_CYCLE = 3
        quantile_sweeps_this_cycle = 0
        # Same budget idea as the quantile-timeframe one above, covering the
        # THREE other uncached-sweep risks living inside generate_plan()
        # itself (ML confirmation's get_cached_best_timeframe, forecast's
        # get_cached_best_model, leverage's get_cached_best_controller) --
        # confirmed 2026-07-28 these were EQUALLY unbounded (no per-cycle
        # cap existed for any of them either) and the ML one in particular
        # is comparable-or-worse cost than the quantile sweep that was
        # already fixed. One shared budget/counter across all three (not
        # three separate ones) -- simplest policy that still bounds total
        # added cost per cycle: a ticker needing ANY of the three cold
        # counts once against the budget, and once exhausted, ALL THREE are
        # skipped for that ticker this cycle (falls back to the plain/
        # heuristic path generate_plan() already uses when these flags are
        # off -- today's pre-cache-feature behavior, always safe), retried
        # next cycle.
        WALKFORWARD_SWEEP_BUDGET_PER_CYCLE = 3
        walkforward_sweeps_this_cycle = 0

        # Parallelized 2026-07-29: this loop was sequential, one ticker at a
        # time, through the FULL generate_plan() pipeline (regime detection,
        # GARCH vol, forecast, quantile fit, Monte Carlo+EVT, ML signal,
        # Bayesian, control filter) -- confirmed live to take 10-20+ minutes
        # across ~57 tickers even with the budget caps above (those only cap
        # the cold-cache walk-forward SELECTION cost, not the rest of the
        # per-ticker pipeline, which runs unconditionally regardless of cache
        # state). On a fast-moving market, a --interval-5min cycle that takes
        # 10+ minutes to just compute plans is stale by the time it's done.
        # ThreadPoolExecutor mirrors data_loader.py's fetch_intraday_parallel
        # -- same established pattern already used for the momentum
        # screener's fetch step. Fewer workers than that one's 20: this is
        # CPU-heavy (numpy/scipy/sklearn/cvxpy per call, some of which
        # already thread internally), not lightweight I/O -- oversubscribing
        # risks contention eating into the speedup rather than adding to it.
        # The two budget counters are now genuinely shared mutable state
        # across threads, so both go through `budget_lock` for their
        # check-then-increment (must be atomic together, not just the
        # increment) -- a plain increment alone would race two threads both
        # reading "2 of 3 used" and both proceeding as the 3rd.
        GENERATE_PLAN_MAX_WORKERS = 8
        budget_lock = threading.Lock()

        def _build_plan_for_ticker(ticker, df):
            nonlocal quantile_sweeps_this_cycle, walkforward_sweeps_this_cycle
            quantile_returns_override = None
            if QUANTILE_TIMEFRAME_AVAILABLE:
                try:
                    symbol = dl.SYMBOLS.get(ticker) or dl.COMMON_SYMBOLS.get(ticker)
                    already_cached = symbol and _r16.is_quantile_timeframe_cached(symbol)
                    claimed = False
                    if symbol and not already_cached:
                        with budget_lock:
                            if quantile_sweeps_this_cycle < QUANTILE_TIMEFRAME_SWEEP_BUDGET_PER_CYCLE:
                                quantile_sweeps_this_cycle += 1
                                claimed = True
                    if symbol and (already_cached or claimed):
                        q_interval = get_cached_quantile_timeframe(symbol)
                        if q_interval != "1d":
                            alt_df = fetch_intraday(symbol, interval=q_interval)
                            # closed bars only, same as the daily signals (2026-11-26)
                            alt_df = dl.drop_forming_bar(alt_df, q_interval)
                            if alt_df is not None and len(alt_df) >= 60:
                                quantile_returns_override = alt_df["log_return"].dropna()
                except Exception:
                    quantile_returns_override = None

            # Budget-skip turns off ONLY the components whose cache is cold
            # (2026-11-24). It used to switch off ML + walk-forward model
            # selection + controller selection together whenever ANY of the
            # three was cold. Model selection runs for every ticker and its
            # cache was warm for 49/49, but it got switched off anyway, which
            # changed the forecast and the plan's direction (checked: ACE, DOT,
            # TRUMP, XRP were SHORT with it on, NO TRADE with the skip). And
            # because the ML/controller caches are only written when a plan
            # reaches those steps (LONG/SHORT plans), NO TRADE tickers stayed
            # cold forever and spent the budget every cycle.
            skip_flags = {}
            try:
                symbol = dl.SYMBOLS.get(ticker) or dl.COMMON_SYMBOLS.get(ticker)
                ml_cached = (not ML_TIMEFRAME_PEEK_AVAILABLE) or bool(symbol and is_ml_timeframe_cached(symbol))
                model_cached = (not BEST_MODEL_PEEK_AVAILABLE) or is_best_model_cached(ticker)
                controller_cached = (not BEST_CONTROLLER_PEEK_AVAILABLE) or is_best_controller_cached(ticker)
                needs_cold_sweep = not (ml_cached and model_cached and controller_cached)
                if needs_cold_sweep:
                    with budget_lock:
                        if walkforward_sweeps_this_cycle < WALKFORWARD_SWEEP_BUDGET_PER_CYCLE:
                            walkforward_sweeps_this_cycle += 1
                        else:
                            if not ml_cached:
                                skip_flags["ML_AVAILABLE"] = False
                            if not model_cached:
                                skip_flags["WALKFORWARD_MODEL_SELECTION"] = False
                            if not controller_cached:
                                skip_flags["CONTROLLER_WALKFORWARD_SELECTION"] = False
            except Exception:
                pass   # can't tell if it's cached -- don't block a plan over a peek failure
            skip_walkforward = bool(skip_flags)

            ticker_plan_kwargs = plan_kwargs
            if use_exchange_max_leverage:
                # Per-ticker resolve (2026-09-16, see RISK_PROFILES's own
                # comment on "exchange_max") -- broker.get_max_leverage()
                # needs a specific coin, so this couldn't be folded into the
                # shared plan_kwargs dict built once above. Falls back to
                # generate_plan()'s own module default (by simply omitting
                # the override, same as any other profile) if the lookup
                # fails for any reason -- a metadata hiccup must never block
                # a plan outright.
                try:
                    ticker_plan_kwargs = {**plan_kwargs, "max_leverage": broker.get_max_leverage(ticker)}
                except Exception:
                    pass

            with (_r17.override_flags(**skip_flags) if skip_flags else nullcontext()):
                # bigger_picture_confirm_fn (2026-09-14, explicit user request
                # after flagging the risk of touching this shared function --
                # "just fix it now"): reuses _weekly_fade_confirmed() verbatim,
                # same (ticker, side) -> bool contract momentum's structure-
                # fade entries already use. Only THIS call site ever supplies
                # it -- 16_backtesting.py/29_live_accuracy_check.py/run.py all
                # still call generate_plan() without it, so their behavior is
                # unchanged (see generate_plan()'s own docstring on this param).
                if not MEANREVERT_FORECAST_BRANCH:
                    ticker_plan_kwargs = {**ticker_plan_kwargs, "fc_total_threshold": float("inf")}
                plan = generate_plan(ticker, df, capital=equity,
                                     quantile_returns_override=quantile_returns_override,
                                     bigger_picture_confirm_fn=_weekly_fade_confirmed,
                                     **ticker_plan_kwargs)
            # Re-plan actionable tickers with every component ON (2026-11-24):
            # a LONG/SHORT plan made with ML or controller selection skipped
            # for budget would trade without them (lt_ml_ran was True on 1 of
            # 3,277 logged entries Nov 10-21). Only the few actionable tickers
            # per cycle pay for the full sweep, and it warms their caches.
            if skip_walkforward and plan.get("direction") in ("LONG", "SHORT"):
                plan = generate_plan(ticker, df, capital=equity,
                                     quantile_returns_override=quantile_returns_override,
                                     bigger_picture_confirm_fn=_weekly_fade_confirmed,
                                     **ticker_plan_kwargs)
            return plan

        with ThreadPoolExecutor(max_workers=GENERATE_PLAN_MAX_WORKERS) as pool:
            futures = {pool.submit(_build_plan_for_ticker, ticker, df): ticker
                       for ticker, df in assets_data.items()}
            for fut in as_completed(futures):
                ticker = futures[fut]
                try:
                    plans.append(fut.result())
                except Exception as e:
                    print(f"  {ticker}: plan error — {e}")

        # Recalibrate drift_flag across THIS cycle's whole universe -- an
        # absolute PSI cutoff can't discriminate here (see PSI_SIGNIFICANT's
        # comment in 25_ml_forecast_signal.py); flagging relative to this
        # cycle's own cross-sectional distribution can. In place on each
        # plan's "ml" dict, which is what append_todays_calls() logs from.
        if calibrate_drift_flags is not None:
            calibrate_drift_flags([pl["ml"] for pl in plans if pl.get("ml")])

        try:
            log_universe_snapshot(assets_data.keys())
        except Exception:
            pass   # point-in-time record-keeping only -- never worth blocking a live cycle over

        plan_by_coin = {}
        for pl in plans:
            coin = resolve_coin(pl["ticker"], dl, broker)
            if coin:
                plan_by_coin[coin] = pl
        plan_direction_by_coin = {c: p["direction"] for c, p in plan_by_coin.items()}
        _cached_plans_meanrevert = plans
        _cached_plan_by_coin_meanrevert = plan_by_coin
        _cached_plan_direction_by_coin_meanrevert = plan_direction_by_coin
    else:
        # Off-tick for meanrevert (momentum-only cadence firing) -- reuse
        # whatever meanrevert last computed rather than recompute (heavy:
        # full-universe generate_plan()) or leave it empty (would silently
        # disable meanrevert's own signal-invalidation/ratchet this tick).
        assets_data = {}
        plans = _cached_plans_meanrevert
        plan_by_coin = _cached_plan_by_coin_meanrevert
        plan_direction_by_coin = _cached_plan_direction_by_coin_meanrevert

    if args.enable_momentum and do_momentum:
        print("\n  Scanning momentum screener (swing 4h + day 15m, dual-timeframe confirm)...")
        try:
            momentum_plans, squeeze_pctile_by_ticker = generate_momentum_signals()
        except Exception as e:
            # Same rule as the meanrevert load above: no NEW momentum entries
            # this cycle, but management/protection below still runs -- on the
            # CACHED scan (2026-10-30): falling through with empty results
            # wiped the persistence streaks and the squeeze-pctile map, so one
            # failed scan disabled the squeeze guard/veto and reset every
            # candidate's N-consecutive-scans count for the following cycles.
            print(f"  !! momentum scan FAILED ({e}) -- skipping NEW momentum entries this cycle; "
                  f"management/protection still runs on the last good scan.")
            do_momentum = False
    if args.enable_momentum and do_momentum:
        # Signal-persistence filter (2026-08-21) -- see MOMENTUM_SIGNAL_
        # PERSISTENCE_SCANS' comment: this is the fix that was already live
        # in 48_momentum_executor.py but never made it into THIS file, the
        # one actually placing real trades. Only gates NEW entries -- a
        # coin already in open_positions passes through unfiltered so
        # existing positions still get managed every cycle.
        momentum_plans = _filter_by_signal_persistence(momentum_plans, open_positions)
        momentum_plans = _apply_momentum_max_stop_veto(momentum_plans)
        if args.tickers:
            # --tickers already restricts meanrevert's universe above -- without
            # this, momentum would keep scanning/trading every other coin
            # regardless, which defeats the point of an "only focuses on X"
            # restricted process (see 2026-07-21's dedicated-ETH-process request).
            momentum_plans = [pl for pl in momentum_plans if pl["ticker"] in args.tickers]
        plan_by_coin_momentum = {}
        for pl in momentum_plans:
            try:
                coin = broker.resolve_native_coin(pl["ticker"])
            except KeyError:
                continue
            plan_by_coin_momentum[coin] = pl
        plan_direction_by_coin_momentum = {c: p["direction"] for c, p in plan_by_coin_momentum.items()}
        _cached_plan_by_coin_momentum = plan_by_coin_momentum
        _cached_plan_direction_by_coin_momentum = plan_direction_by_coin_momentum
        # Squeeze-risk map (2026-09-11) -- resolve EVERY scanned ticker to its
        # native coin, not just actionable ones, so manage_open_positions()
        # can look up squeeze risk for a coin currently held even though it
        # isn't (or is no longer) an actionable new-entry candidate itself.
        squeeze_pctile_by_coin = {}
        for ticker, pctile in squeeze_pctile_by_ticker.items():
            try:
                coin = broker.resolve_native_coin(ticker)
            except KeyError:
                continue
            squeeze_pctile_by_coin[coin] = pctile
        _cached_squeeze_pctile_by_coin = squeeze_pctile_by_coin
        momentum_strength_by_coin = {}
        for ticker, strength in _last_momentum_strength_by_ticker.items():
            try:
                momentum_strength_by_coin[broker.resolve_native_coin(ticker)] = strength
            except KeyError:
                continue
        _cached_momentum_strength_by_coin = momentum_strength_by_coin
    elif args.enable_momentum:
        # Off-tick for momentum -- reuse its last scan the same way meanrevert
        # reuses its own cache on momentum-only ticks.
        plan_by_coin_momentum = _cached_plan_by_coin_momentum
        plan_direction_by_coin_momentum = _cached_plan_direction_by_coin_momentum
        squeeze_pctile_by_coin = _cached_squeeze_pctile_by_coin
        momentum_strength_by_coin = _cached_momentum_strength_by_coin
    else:
        # Momentum disabled entirely for this run -- empty dicts mean every
        # momentum-branch lookup below naturally no-ops, and behavior is
        # byte-for-byte what this file did before the merge.
        plan_by_coin_momentum = {}
        plan_direction_by_coin_momentum = {}
        squeeze_pctile_by_coin = {}
        momentum_strength_by_coin = {}

    # Cross-strategy direction conflict resolution (2026-07-29). Meanrevert
    # and momentum scan the same wallet's universe independently, with no
    # awareness of each other's call. The 2026-07-28 fix (resting_coins.add()
    # in _process_ticker()/_process_momentum_ticker()) only prevents BOTH
    # from actually placing an order on the same coin -- it does that by
    # letting whichever strategy's loop runs first (meanrevert, always, by
    # this function's own code order below) win by default, not necessarily
    # the better-supported signal. If the two disagree on DIRECTION for the
    # same coin (one wants LONG, the other SHORT), that's a real conflict,
    # not just a duplicate-entry risk -- explicitly reconcile it here by
    # keeping only the higher-conviction plan and downgrading the other to
    # NO TRADE before either strategy's sizing/entry loop ever sees it.
    # Caveat: meanrevert's and momentum's conviction scores come from
    # different formulas, not a shared calibrated scale -- this is a
    # reasonable, transparent tiebreaker, not a rigorous apples-to-apples
    # comparison. Ties favor meanrevert (arbitrary, documented here so it's
    # not a silent default). Mutates the plan dicts in place, which is also
    # what plan_direction_by_coin(_momentum) and the trades/momentum_actionable
    # lists built further below read from -- one resolution point, no
    # separate bookkeeping needed downstream.
    for coin in set(plan_by_coin) & set(plan_by_coin_momentum):
        mr_plan, mo_plan = plan_by_coin[coin], plan_by_coin_momentum[coin]
        mr_dir, mo_dir = mr_plan.get("direction"), mo_plan.get("direction")
        if mr_dir in ("LONG", "SHORT") and mo_dir in ("LONG", "SHORT") and mr_dir != mo_dir:
            # 2026-11-12: a meanrevert plan the 4h trend filter would block at
            # entry can't trade, so it can't win the conflict either -- otherwise
            # it kills the momentum plan and then nothing trades (ZEC 11/13:
            # meanrevert LONG 0.98 beat momentum SHORT 0.87 into the dump).
            mr_trend_block = _trend_skip_reason(
                _meanrevert_symbol(mr_plan.get("ticker"), dl, coin), mr_dir)
            if mr_trend_block:
                print(f"  !! {coin}: meanrevert {mr_dir} vs momentum {mo_dir} -- meanrevert is "
                      f"blocked by the {mr_trend_block[len('trend filter: '):]}, keeping momentum.")
                mr_plan["direction"] = "NO TRADE"
                continue
            if mr_plan.get("conviction", 0) >= mo_plan.get("conviction", 0):
                loser, winner_strategy = mo_plan, "meanrevert"
            else:
                loser, winner_strategy = mr_plan, "momentum"
            print(f"  !! {coin}: meanrevert wants {mr_dir} (conviction {mr_plan.get('conviction', 0):.2f}) "
                  f"but momentum wants {mo_dir} (conviction {mo_plan.get('conviction', 0):.2f}) -- "
                  f"conflicting signals, keeping {winner_strategy} only this cycle.")
            loser["direction"] = "NO TRADE"
    plan_direction_by_coin = {c: p["direction"] for c, p in plan_by_coin.items()}
    plan_direction_by_coin_momentum = {c: p["direction"] for c, p in plan_by_coin_momentum.items()}

    if args.profile == "fade":
        # 2026-08-07, explicit user ask -- run AFTER cross-strategy conflict
        # resolution above (so fading acts on whichever plan actually won,
        # not a plan that's about to be downgraded to NO TRADE) and BEFORE
        # adoption/sizing/execution below (so every downstream mechanism --
        # position sizing off stop distance, leverage calc, adoption,
        # ratchet, kill switches -- runs completely unchanged, just against
        # an already-inverted plan. One transform point, not a parallel
        # inverted code path to keep in sync.
        for coin, plan in list(plan_by_coin.items()):
            _fade_plan(plan)
        for coin, plan in list(plan_by_coin_momentum.items()):
            _fade_plan(plan)
        plan_direction_by_coin = {c: p["direction"] for c, p in plan_by_coin.items()}
        plan_direction_by_coin_momentum = {c: p["direction"] for c, p in plan_by_coin_momentum.items()}

    # Manual trades (2026-11-03, user request -- see manual_trade_guard): close
    # any at -50% ROE, then leave the ones with the user's own SL/TP as is.
    try:
        guard_orders = broker.get_frontend_open_orders()
    except Exception:
        guard_orders = []
    guard_log = _load_log()
    try:
        manual = manual_trade_guard.manual_positions(
            guard_log, open_positions,
            _load_scout_owned_coins(args.profile) | alt_executor.owned_coins(args.profile))
        guard_log, max_loss_closed = manual_trade_guard.enforce_max_loss(
            broker, guard_log, open_positions, guard_orders, manual, live=args.live, alert=send_alert,
            finalize=lambda df, idx, coin, reason: _finalize_forced_close(df, idx, broker, coin, reason=reason))
    except Exception as e:
        print(f"  manual-trade max-loss check failed ({e}) -- retrying next cycle.")
        max_loss_closed = []
    if max_loss_closed:
        _save_log(guard_log)
        open_positions = broker.get_open_positions()
        try:
            open_orders = broker.get_open_orders()
            guard_orders = broker.get_frontend_open_orders()
        except Exception:
            open_orders = []
    hands_off = _manual_trade_hands_off(guard_log, open_positions, guard_orders, args.profile)
    if hands_off:
        print(f"  Manual trades with your own SL/TP, left as is: {sorted(hands_off)} "
              f"(bot closes them only at -{manual_trade_guard.MANUAL_MAX_LOSS_ROE:.0%} ROE).")
    # Bot positions you put your own SL/TP on (2026-11-06): your levels replace
    # the bot's, and the ratchet leaves your stop alone.
    user_exits = _bot_positions_with_user_exits(guard_log, open_positions, guard_orders, args.profile)
    if user_exits:
        print(f"  Bot positions using YOUR SL/TP: {sorted(user_exits)}")
        if defer_to_user_exits(broker, user_exits, open_positions, guard_orders, live=args.live):
            try:
                open_orders = broker.get_open_orders()
            except Exception:
                open_orders = []
    user_stop_coins = {c for c, orders in user_exits.items()
                       if any("Stop" in str(o.get("orderType", "")) for o in orders)}

    print("\n  Checking for untracked open positions (adopting/protecting anything opened or "
          "resized outside this bot)...")
    adopted = adopt_unprotected_positions(broker, plan_by_coin, plan_by_coin_momentum,
                                           open_positions, open_orders, live=args.live,
                                           profile=args.profile, hands_off_coins=hands_off)
    if adopted:
        # A freshly-adopted coin's new SL/TP orders aren't in the pre-adoption
        # open_orders snapshot yet -- refetch before manage_open_positions()
        # runs so its signal-invalidation cancel step (if it fires on the
        # SAME coin this SAME cycle) sees them, instead of missing them and
        # leaving them orphaned exactly like the bug just fixed above.
        open_positions = broker.get_open_positions()
        try:
            open_orders = broker.get_open_orders()
        except Exception:
            open_orders = []

    print("\n  Managing open positions (profit ratchet + closing any the signal no longer supports)...")
    _, invalidated = manage_open_positions(
        broker,
        {"meanrevert": plan_direction_by_coin, "momentum": plan_direction_by_coin_momentum},
        {"meanrevert": (profile_preset["profit_ratchet_trigger_price_pct"], profile_preset["profit_ratchet_lock_fraction"],
                        PROFIT_RATCHET_MIN_STEP_PCT),
         "momentum": (MOMENTUM_RATCHET_TRIGGER_PRICE_PCT, MOMENTUM_RATCHET_LOCK_FRACTION, MOMENTUM_RATCHET_MIN_STEP_PCT)},
        open_positions, open_orders,
        skip_invalidation_coins={a["coin"] for a in adopted}, live=args.live,
        allow_news_flip=args.allow_news_flip and not getattr(args, "shadow", False), squeeze_pctile_by_coin=squeeze_pctile_by_coin,
        hands_off_coins=hands_off | user_stop_coins)
    if invalidated:
        # Positions/orders changed underneath the earlier snapshot -- refetch
        # so everything below (utilization %, duplicate-entry skip) reflects
        # what's actually open now, not what was open at the top of this cycle.
        open_positions = broker.get_open_positions()
        try:
            open_orders = broker.get_open_orders()
        except Exception:
            open_orders = []
        resting_coins = {o.get("coin") for o in open_orders} | _shadow_busy_coins(args)
        equity = broker.get_equity()

    # Stop-coverage alert (2026-09-22) -- see check_stop_coverage_gaps()'s own
    # docstring for the real, same-day BCH/XRP losses this closes: a manual
    # add growing a tracked position past what its own stop covers, which
    # nothing else here (adopt_unprotected_positions()'s `existing` check
    # only verifies SOME order exists, not that it covers the full size)
    # ever notices. Runs against this cycle's freshest open_positions/
    # open_orders, after every above management action has already happened.
    #
    # Deliberately get_frontend_open_orders(), NOT the plain open_orders
    # already fetched above -- 2026-10-01, real bug found live: the plain
    # endpoint never carries orderType, so check_stop_coverage_gaps()'s own
    # "Stop" in orderType check silently saw stop_sz=0 for every position,
    # every time, regardless of real coverage (confirmed: both ETH and STX
    # had a genuine full-size Stop Market order resting the whole time).
    # A second request, not reused from `open_orders` above -- that one is
    # also used for resting_coins (plain coin presence, doesn't need this),
    # so this stays scoped to only where the richer fields actually matter.
    #
    # Tranche 2 can fill MID-cycle (2026-10-29, USELESS: cycle-start
    # reconcile at 21:15, add filled 21:20) -- finalize it here first so the
    # doubled position gets its re-centered full-size stop rather than an
    # auto-cover patch at tranche 1's trigger. No-op without SL_ONLY rows.
    _, late_finalized = reconcile_tranches(broker, live=args.live)
    if late_finalized:
        for t in late_finalized:
            print(f"  {t['ticker']} ({t['coin']}) tranche 2 filled mid-cycle — avg entry "
                  f"{t['avg_price']:.6g}, final stop recomputed.")
        open_positions = broker.get_open_positions()
    try:
        frontend_orders = broker.get_frontend_open_orders()
    except Exception:
        frontend_orders = []
    check_stop_coverage_gaps(open_positions, frontend_orders, live=args.live, broker=broker,
                             hands_off_coins=_manual_trade_hands_off(_load_log(), open_positions,
                                                                     frontend_orders, args.profile))
    check_manual_tilt(broker, open_positions, live=args.live)
    _log_oi_snapshot(broker)
    _check_key_levels(broker, open_positions)

    # Alt-strategy packages (2026-10-20): managed on EVERY pass, before any
    # early return below, so exits/leg-integrity run even when new entries
    # are halted. Their coins are then treated as busy for this book's own
    # entries (one netted position per coin per account on Hyperliquid).
    if args.profile == "main":
        try:
            alt_executor.manage(broker, live=args.live, profile=args.profile, alert=_alert_and_print)
        except Exception as e:
            print(f"  [alt] manage failed (retrying next pass): {e}")
            send_alert(f"alt-strategy manage pass failed: {e}")
        resting_coins |= alt_executor.owned_coins(args.profile)

    if equity <= MIN_EQUITY_FLOOR:
        print(f"\n  !! TRADING HALTED — equity ${equity:,.2f} is at or below the "
              f"${MIN_EQUITY_FLOOR:,.0f} drawdown floor. No new entries will be placed. "
              f"Existing positions are still actively managed (profit ratchet, "
              f"signal-invalidation close, above) -- only opening NEW exposure is blocked. "
              f"Raise MIN_EQUITY_FLOOR in 30_live_executor.py (or add capital) to resume.")
        return

    ostate = _load_overall_state()
    wallet_key = _wallet_state_key(broker.account_address)
    overall_state = _wallet_drawdown_state(ostate, wallet_key)
    if overall_state["peak_equity"] is None and ostate.get("legacy_unscoped"):
        print("  [drawdown] Legacy peak was not tied to a wallet; preserving it but starting "
              "this wallet's watermark from current equity.")
    overall_peak_equity = _withdrawal_adjusted_peak(broker, overall_state)
    if overall_peak_equity is None or equity > overall_peak_equity:
        overall_peak_equity = equity
    overall_state["peak_equity"] = overall_peak_equity
    _save_overall_state(ostate)
    overall_drawdown_pct = (1 - equity / overall_peak_equity) if overall_peak_equity > 0 else 0.0
    print(f"  Account peak equity: ${overall_peak_equity:,.2f}  (current drawdown: {overall_drawdown_pct:.1%})")
    if overall_drawdown_pct >= OVERALL_DRAWDOWN_KILL_SWITCH_PCT:
        print(f"\n  !! ACCOUNT DRAWDOWN KILL SWITCH — equity ${equity:,.2f} is "
              f"{overall_drawdown_pct:.1%} below its peak of ${overall_peak_equity:,.2f} "
              f"(>= {OVERALL_DRAWDOWN_KILL_SWITCH_PCT:.0%} threshold). No NEW entries "
              f"(either strategy) will be placed this run. Existing positions are still "
              f"actively managed (profit ratchet, signal-invalidation close, above) -- "
              f"only opening NEW exposure is blocked. Resumes automatically once equity "
              f"recovers back above {1 - OVERALL_DRAWDOWN_KILL_SWITCH_PCT:.0%} of peak.")
        return

    existing_margin_used = sum(p.get("margin_used", 0.0) for p in open_positions.values())
    utilization_pct = (existing_margin_used / equity * 100) if equity > 0 else 0.0
    print(f"  Portfolio margin utilization: ${existing_margin_used:,.2f} / ${equity:,.2f} "
          f"({utilization_pct:.1f}%)")
    utilization_ceiling = profile_preset["max_portfolio_utilization_pct"]
    if utilization_pct >= utilization_ceiling:
        print(f"\n  !! PORTFOLIO MARGIN UTILIZATION CEILING REACHED ({utilization_pct:.1f}% >= "
              f"{utilization_ceiling:.0f}% for profile {args.profile!r}) — no NEW entries will be "
              f"placed this cycle, regardless of any individual signal's sizing. Existing positions "
              f"are still actively managed (profit ratchet, signal-invalidation close, above) -- only "
              f"opening NEW exposure is blocked. Resumes automatically once committed margin drops "
              f"back under the ceiling (a position closes, or equity grows), or adjust this profile's "
              f"preset in RISK_PROFILES.")
        return

    log_rows = []

    # Running utilization tracker (2026-07-29) -- utilization_ceiling above is
    # only checked ONCE, before this whole cycle's entries. On a volatile
    # cycle where many tickers clear the entry bar at once (confirmed live:
    # 12 simultaneous entries pushed utilization to 77.6% despite a 60%
    # ceiling), nothing re-checked it between individual entries -- each one
    # only ever saw the SAME stale snapshot from the top of this function.
    # Re-checked before EACH entry attempt below, using the plan's own
    # already-risk-adjusted shares/leverage/entry as an estimate of the
    # margin it's about to commit (apply_portfolio_risk_adjustments() has
    # already run by this point, so these are the real intended sizes, not
    # pre-scaling ones). Slightly conservative by design: a ticker later
    # skipped inside _process_ticker/_process_momentum_ticker for an
    # unrelated reason (notional floor, price divergence) still counts here
    # as if it succeeded -- errs toward under-spending the budget, not over.
    running_margin_used = existing_margin_used

    def _fit_plan_to_utilization_ceiling(plan):
        """Returns True if `plan` should be attempted this cycle (as-is, or
        shrunk to fit), False if there's no room left worth using. Mutates
        plan["shares"]/plan["position_pct"] in place when shrinking.

        2026-09-11: replaces the old binary _over_utilization_ceiling skip,
        which treated the ceiling as all-or-nothing -- the instant ONE
        candidate's full-sized estimate would cross it, the WHOLE trade was
        skipped outright, even with substantial real margin room left below
        the ceiling (confirmed live 2026-09-10/11: repeated "would exceed
        utilization ceiling" skips while sitting at ~51% against an 80%
        ceiling). Root cause: apply_portfolio_risk_adjustments() sizes each
        new candidate against this CYCLE's gross-exposure/conviction only --
        it has no visibility into margin ALREADY committed by existing open
        positions, so a candidate can be sized well beyond the remaining
        budget before this check ever runs. Now scales the candidate DOWN to
        whatever margin room is actually left below the ceiling instead of
        refusing it outright, as long as the shrunk notional still clears
        MIN_TRADE_NOTIONAL_FLOOR (not worth placing a token-sized order
        otherwise -- true skip, same as before, only for that case).
        """
        try:
            est_margin = abs(plan["shares"]) * plan["entry"] / plan["leverage"]
        except (KeyError, TypeError, ZeroDivisionError):
            return True   # can't estimate -- don't block on incomplete data, _process_ticker's own checks still apply

        remaining_budget = max(0.0, (utilization_ceiling / 100.0) * equity - running_margin_used)
        if est_margin <= remaining_budget:
            return True   # fits as-is, no change needed
        if remaining_budget <= 0:
            return False  # already at/over the ceiling -- nothing left to give this trade

        scale = remaining_budget / est_margin
        shrunk_notional = abs(plan["shares"]) * plan["entry"] * scale
        if shrunk_notional < MIN_TRADE_NOTIONAL_FLOOR:
            return False  # remaining room is real but too small to be worth placing

        plan["shares"] *= scale
        if "position_pct" in plan:
            plan["position_pct"] *= scale
        shrink_note = (f"shrunk to {scale:.0%} of original size to fit remaining utilization "
                       f"budget (${remaining_budget:,.2f} left below the {utilization_ceiling:.0f}% ceiling)")
        # 2026-09-11, real gap found in review: this was print-only -- fired
        # live (confirmed, e.g. SPX) but never made it into the log's own
        # "detail" field, so there was no permanent record of it. Stashed on
        # the plan dict here; the call site in run_once() appends it onto
        # whatever detail string _process_ticker()/_process_momentum_ticker()
        # ends up producing, regardless of which status branch (PLACED,
        # SL_ONLY, TP_FAILED, ...) the trade takes.
        plan["utilization_shrink_note"] = shrink_note
        print(f"  {plan['ticker']}: {shrink_note}, notional now ${shrunk_notional:,.2f}.")
        return True

    trades = []   # default for a momentum-only cycle (do_meanrevert False) -- see below,
                  # 2026-07-30 fix: apply_portfolio_risk_adjustments() needs this name
                  # to exist regardless of which strategy(ies) are due this cycle.
    if do_meanrevert:
        trades = [pl for pl in plans if pl["direction"] != "NO TRADE"]

        if not LIVE_EXECUTE_CRISIS_PILOT:
            pilot_trades = [pl for pl in trades if pl.get("crisis_pilot")]
            if pilot_trades:
                print(f"\n  Skipping {len(pilot_trades)} Crisis-regime pilot signal(s) for REAL "
                      f"execution (paper-tracked only via Script 29 for now -- flip "
                      f"LIVE_EXECUTE_CRISIS_PILOT once trade_outcomes_log.csv shows enough "
                      f"resolved Crisis-tagged trades to trust it): "
                      f"{', '.join(p['ticker'] for p in pilot_trades)}")
            trades = [pl for pl in trades if not pl.get("crisis_pilot")]

        # MAX_CONCURRENT_NEW_ENTRIES's hard top-N truncation REMOVED 2026-09-13
        # (superseded, not just disabled): that was a crude fix for exactly the
        # problem portfolio_allocator.py's own floor-enforcement now handles
        # properly -- a candidate too diluted to clear MIN_TRADE_NOTIONAL_FLOOR
        # gets zeroed (freeing its share for the rest) via a real re-solve,
        # continuously trading off by conviction instead of an arbitrary "keep
        # exactly this many, drop everyone else" cutoff. See
        # _run_portfolio_allocator() below, called once for trades+
        # momentum_actionable together.
        trades = _apply_meanrevert_max_stop_veto(trades)
        trades = _apply_meanrevert_counter_breakout_veto(
            trades, momentum_strength_by_coin, broker.resolve_native_coin)
        # Same squeeze-guard consistency veto as generate_momentum_signals()'s
        # tail (2026-10-20): XMR meanrevert shorts were opened then squeeze-
        # closed minutes later on 10/13. Needs momentum's funding map -- empty
        # (no-op) when momentum is disabled, exactly like the guard itself.
        kept = []
        for pl in trades:
            try:
                pctile = squeeze_pctile_by_coin.get(broker.resolve_native_coin(pl["ticker"]))
            except KeyError:
                pctile = None
            if (pl["direction"] == "SHORT" and pctile is not None
                    and pctile >= _r27.SQUEEZE_CROWDING_VETO_PCTILE):
                print(f"  {pl['ticker']}: meanrevert SHORT vetoed -- funding in the most-crowded-short "
                      f"tail (pctile={pctile:.2f}); the squeeze guard would close it at once.")
                continue
            kept.append(pl)
        trades = kept

        # MEANREVERT_PRE_ALLOCATOR_MIN_CONVICTION (2026-09-15, see that
        # constant's own comment): applied before the allocator, not inside
        # it -- a genuinely weak candidate (conviction 0.09-0.30, seen live)
        # shouldn't be part of the concave-objective spread at all, vs. the
        # 2026-09-13 fix above, which is about how the allocator decides among
        # candidates that DO deserve to compete. Top-N cap AFTER the vetoes
        # (2026-10-29) -- it used to run first, so vetoed candidates held
        # slots that valid lower-ranked ones lost.
        def _unenterable(pl):
            try:
                coin = resolve_coin(pl["ticker"], dl, broker)
            except Exception:
                return False
            return bool(coin) and (coin in open_positions or coin in resting_coins
                                   or _liquidity_skip_reason(broker, coin) is not None)
        trades = _apply_pre_allocator_conviction_filter(trades, unenterable=_unenterable)

    # Cross-strategy concentration check (2026-07-24, confirmed real gap:
    # apply_portfolio_risk_adjustments was never referenced anywhere in
    # 48_momentum_executor.py) -- momentum's own simultaneous positions
    # (opened independently, own vol-adaptive sizing, zero portfolio-
    # level awareness of what meanrevert already holds) are now folded
    # into the SAME gross-exposure/concentration scaling meanrevert's
    # own trades already went through, instead of each book being risk-
    # checked in isolation. apply_portfolio_risk_adjustments() mutates
    # each plan dict's position_pct/shares IN PLACE, so momentum's
    # scaled-down sizes flow straight back into plan_by_coin_momentum
    # (same dict objects) for the momentum execution loop below to use,
    # with no separate write-back needed.
    #
    # Real limit this does NOT fix: a correlation/tail-dependence check
    # needs return HISTORY for both names in a pair -- a listing too new
    # to have any (e.g. a brand-new momentum short like CASHCAT) still
    # can't be scored against anything else this way, and isn't in
    # `assets_data` at all if it fails the loader's own min-history bar.
    # That's a structural property of correlation, not something this
    # fix can paper over -- the actual protection for that class of
    # asset is excluding insufficient-history listings from the
    # shortable universe in the first place, a separate change.
    #
    # Moved out of `if do_meanrevert:` (2026-07-30, confirmed real live bug):
    # this used to only run on cycles where meanrevert was ALSO due, so on
    # every momentum-only cycle (do_meanrevert=False, the common case since
    # --momentum-interval < --interval) momentum_actionable plans never got
    # "shares"/"leverage" set here at all. The entry loop below still placed
    # the order fine (_process_momentum_ticker has its own defensive
    # fallback that computes shares locally when missing), but this file's
    # own running-utilization bookkeeping (`running_margin_used += abs(
    # plan["shares"]) ...` in the momentum loop below) then crashed with
    # KeyError('shares') on the SAME plan object, caught and logged as a
    # noisy but real ERROR row every time -- confirmed live overnight
    # 2026-07-29/30 (KAITO, BNB, ETH all hit this within seconds of a
    # successful entry/ratchet). Worse than the noise: momentum's new
    # entries on those cycles skipped gross-exposure/concentration risk
    # scaling ENTIRELY, silently, every momentum-only cycle -- exactly the
    # cross-strategy gap this check exists to close. Now runs whenever
    # momentum entries are being considered at all, independent of whether
    # meanrevert is also due this cycle.
    momentum_actionable = []
    if args.enable_momentum and do_momentum:
        momentum_actionable = [pl for pl in plan_by_coin_momentum.values() if pl["direction"] != "NO TRADE"]
        for pl in momentum_actionable:
            m_leverage = round(MOMENTUM_MIN_LEVERAGE + pl["conviction"] * (MOMENTUM_MAX_LEVERAGE - MOMENTUM_MIN_LEVERAGE), 1)
            m_stop_pct = abs(pl["entry"] - pl["sl1"]) / pl["entry"]
            m_shares, m_position_pct = calc_position_size(
                equity, pl["entry"], m_stop_pct, m_leverage,
                max_risk_pct=MOMENTUM_MAX_RISK_PCT, max_position_pct=MOMENTUM_MAX_POSITION_PCT)
            pl["leverage"] = m_leverage
            pl["shares"] = m_shares
            pl["position_pct"] = m_position_pct

    # News strategy (2026-09-14) -- see NEWS_* constants' own comment block.
    # Deliberately NOT cadence-decoupled like momentum (no do_news/--news-
    # interval, no separate _cached_plan_by_coin_news) -- headline scanning
    # (news_feed.scan_headline_entry_candidates + a light per-candidate
    # price/vol fetch) is cheap, like momentum's own screener, and headline
    # signals are comparatively rare, so simplest is to just scan fresh every
    # run_once() call when --enable-news is set, no on/off-tick distinction.
    # Deliberately NOT folded into the meanrevert-vs-momentum cross-strategy
    # conflict-resolution matrix a few blocks above either (that machinery
    # compares conviction scores to pick a winner on a DIRECTLY conflicting
    # coin) -- a 3-way version of that comparison is real added complexity
    # this first cut skips; a news candidate that collides with an already-
    # claimed coin this cycle is still caught by the ordinary resting_coins/
    # open_positions checks every _process_*_ticker() already does (first-
    # committed wins, not conviction-weighted) -- a real, if less refined,
    # safety net, not a silent gap.
    news_actionable = []
    if args.enable_news:
        print("\n  Scanning news feed for whale-headline entry signals...")
        news_plans = generate_news_signals(ai_autonomous_requested=args.news_ai_autonomous,
                                           exclude_tickers=set(open_positions.keys()))
        news_by_coin = {}
        for pl in news_plans:
            try:
                coin = broker.resolve_native_coin(pl["ticker"])
            except KeyError:
                continue
            news_by_coin[coin] = pl   # last-seen wins on a same-cycle duplicate ticker, same as momentum's dict build
        news_actionable = list(news_by_coin.values())
        for pl in news_actionable:
            n_leverage = round(NEWS_MIN_LEVERAGE + pl["conviction"] * (NEWS_MAX_LEVERAGE - NEWS_MIN_LEVERAGE), 1)
            n_stop_pct = abs(pl["entry"] - pl["sl1"]) / pl["entry"]
            n_shares, n_position_pct = calc_position_size(
                equity, pl["entry"], n_stop_pct, n_leverage,
                max_risk_pct=NEWS_MAX_RISK_PCT, max_position_pct=NEWS_MAX_POSITION_PCT)
            pl["leverage"] = n_leverage
            pl["shares"] = n_shares
            pl["position_pct"] = n_position_pct

    _dedupe_cross_strategy_same_ticker_candidates(trades, momentum_actionable, news_actionable)
    _cap_same_direction_concentration(
        trades, momentum_actionable, news_actionable,
        cannot_enter=lambda pl, is_mr: not _exclude_already_positioned_from_allocator(
            [pl], dl, broker, open_positions, resting_coins, is_meanrevert=is_mr))

    if trades or momentum_actionable or news_actionable:
        # assets_data is {} (not None) on a momentum-only cycle (meanrevert's
        # own load_all_assets() didn't run this tick, see do_meanrevert's
        # plan-generation branch above) -- pass None explicitly rather than
        # an empty dict so the copula/correlation step inside
        # _run_portfolio_allocator() correctly skips (no return history
        # available to correlate against anyway) while the margin/exposure
        # allocation still runs for momentum_actionable/news_actionable alone.
        #
        # 2026-08-16 fix (confirmed live, applies unchanged to this call's
        # replacement below): this used to run AFTER the meanrevert entry
        # loop, so every meanrevert candidate sized/attempted its entry using
        # its RAW, pre-redistribution position_pct/shares (each individually
        # capped only at MAX_POSITION_PCT or leverage*100 -- up to the FULL
        # account, not its fair share of the shared budget). With several
        # simultaneous candidates, that raw size alone was often enough to
        # blow the SEPARATE, margin-based utilization ceiling on the very
        # first candidate, skipping every meanrevert entry that cycle even
        # when real committed margin was nowhere near the ceiling (confirmed
        # live 2026-08-16: 37.5% actual utilization, 6 candidates, ALL
        # skipped). Momentum's loop already ran after this call and never
        # had the problem -- meanrevert's entry loop stays after this call
        # too, so all three strategies size/enter using their real, allocated
        # (much smaller) shares.
        # 2026-09-30 fix (see _exclude_already_positioned_from_allocator()'s
        # own docstring for the real numbers): the allocator gets a
        # FILTERED view with already-open/already-resting candidates
        # dropped, so their share of the real budget goes to candidates
        # that can actually be entered this cycle -- trades/momentum_
        # actionable/news_actionable themselves stay unfiltered for
        # everything below (entry loop, SKIPPED-row logging).
        trades_for_allocator = _exclude_already_positioned_from_allocator(
            trades, dl, broker, open_positions, resting_coins, is_meanrevert=True)
        momentum_news_for_allocator = (
            _exclude_already_positioned_from_allocator(
                momentum_actionable, dl, broker, open_positions, resting_coins, is_meanrevert=False)
            + _exclude_already_positioned_from_allocator(
                news_actionable, dl, broker, open_positions, resting_coins, is_meanrevert=False))
        _run_portfolio_allocator(trades_for_allocator, momentum_news_for_allocator, existing_margin_used, equity,
                                 utilization_ceiling, assets_data if assets_data else None)
        # Hard backstop, OUTSIDE the allocator entirely (2026-09-16, see
        # HARD_MAX_SINGLE_POSITION_PCT's own comment) -- runs unconditionally
        # regardless of whether the allocator above succeeded, used its
        # proportional fallback, or failed outright (it never raises, so
        # this line is always reached).
        _apply_hard_position_cap(trades + momentum_actionable + news_actionable)

    if do_meanrevert:
        if not trades:
            print("\n  No actionable meanrevert trades this run.")
        else:
            print(f"\n  {len(trades)} actionable meanrevert plan(s):")
            for plan in sorted(trades, key=lambda x: -x["conviction"]):
                ticker = plan["ticker"]
                if not _fit_plan_to_utilization_ceiling(plan):
                    print(f"  {ticker}: no margin room left below the "
                          f"{utilization_ceiling:.0f}% ceiling (already committed this cycle) — skipping.")
                    log_rows.append({"timestamp": _utc_now_naive().isoformat(), "mode": mode, "ticker": ticker,
                                      "coin": None, "direction": plan.get("direction"), "leverage": plan.get("leverage"),
                                      "entry_price": plan.get("entry"), "size": 0, "sl1": plan.get("sl1"),
                                      "tp1": plan.get("tp1"), "tp2": plan.get("tp2"), "strategy": "meanrevert",
                                      "status": "SKIPPED", "detail": "would exceed utilization ceiling this cycle"})
                    continue
                if mode == "LIVE" and plan["conviction"] >= HIGH_CONVICTION_ALERT_THRESHOLD:
                    send_alert(f"HIGH CONVICTION ({plan['conviction']:.0%}) {ticker}: {plan['direction']}  "
                               f"entry~${plan['entry']:,.6g}  sl=${plan['sl1']:,.6g}  tp1=${plan['tp1']:,.6g}")
                try:
                    row = _process_ticker(plan, broker, dl, mode, args, open_positions, resting_coins, live_mids)
                    if plan.get("utilization_shrink_note") and row.get("detail"):
                        row["detail"] = f"{row['detail']} ({plan['utilization_shrink_note']})"
                    log_rows.append(row)
                    _shadow_record(row, args)
                    if row.get("status") in ("PENDING", "DRY_RUN", "SHADOW"):
                        running_margin_used += abs(plan["shares"]) * plan["entry"] / plan["leverage"]
                except Exception as e:
                    # A single ticker's failure (bad coin mapping, unexpected API
                    # shape, etc.) must never take down every other actionable
                    # trade in the run -- log it and move on to the next ticker.
                    print(f"  {ticker}: unexpected ERROR, skipping this ticker only — {e}")
                    log_rows.append({"timestamp": _utc_now_naive().isoformat(), "mode": mode, "ticker": ticker,
                                      "coin": None, "direction": plan.get("direction"), "leverage": plan.get("leverage"),
                                      "entry_price": plan.get("entry"), "size": 0, "sl1": plan.get("sl1"),
                                      "tp1": plan.get("tp1"), "tp2": plan.get("tp2"), "strategy": "meanrevert",
                                      "status": "ERROR", "detail": f"unexpected error: {e}"})

    if args.enable_momentum and do_momentum:
        # Momentum's own relative peak-equity drawdown gate -- ADDITIONAL to
        # (not instead of) the shared MIN_EQUITY_FLOOR/margin-utilization
        # gates above, which already guard both strategies since a return
        # from either one exits this whole function. Ported unchanged from
        # 48_momentum_executor.py's run_once().
        mstate = _load_momentum_state()
        momentum_state = _wallet_drawdown_state(mstate, wallet_key)
        if momentum_state["peak_equity"] is None and mstate.get("legacy_unscoped"):
            print("  [momentum] Legacy peak was not tied to a wallet; starting this wallet's "
                  "momentum watermark from current equity.")
        peak_equity = _withdrawal_adjusted_peak(broker, momentum_state)
        if peak_equity is None or equity > peak_equity:
            peak_equity = equity
        momentum_state["peak_equity"] = peak_equity
        _save_momentum_state(mstate)
        drawdown_pct = (1 - equity / peak_equity) if peak_equity > 0 else 0.0
        print(f"\n  [momentum] Peak equity: ${peak_equity:,.2f}  (current drawdown: {drawdown_pct:.1%})")
        if drawdown_pct >= MOMENTUM_DRAWDOWN_KILL_SWITCH_PCT:
            print(f"  !! MOMENTUM DRAWDOWN KILL SWITCH — equity ${equity:,.2f} is {drawdown_pct:.1%} "
                  f"below its peak of ${peak_equity:,.2f} (>= {MOMENTUM_DRAWDOWN_KILL_SWITCH_PCT:.0%} "
                  f"threshold). No NEW momentum entries. Existing momentum positions keep their live "
                  f"SL/ratchet (above) -- only opening new momentum exposure is blocked. Resumes "
                  f"automatically once equity recovers back above "
                  f"{1 - MOMENTUM_DRAWDOWN_KILL_SWITCH_PCT:.0%} of peak.")
        else:
            # direction != "NO TRADE" filter added 2026-07-29: generate_momentum_
            # signals() itself never produces a "NO TRADE" entry (it only ever
            # appends a plan when EXPLOSIVE/EXHAUSTION actually fires), so this
            # filter was previously redundant -- but the SAME-cycle cross-strategy
            # conflict resolution added earlier tonight can now downgrade a
            # momentum plan's direction to "NO TRADE" in place. Without this
            # filter, that downgraded plan still reached _process_momentum_ticker()
            # unfiltered, where `is_buy = plan["direction"] == "LONG"` evaluates
            # False for "NO TRADE" too -- silently treating a suppressed conflict
            # as a real SHORT and placing an order the conflict resolution was
            # specifically supposed to prevent. Caught in review, not live.
            #
            # Iterates momentum_actionable, NOT plan_by_coin_momentum.values()
            # (2026-10-29, live: the concentration cap "dropped" USELESS/AAVE/
            # DOT, which only removed them from momentum_actionable -- this loop
            # rebuilt its list from the unfiltered dict, so all three entered
            # anyway at RAW, never-allocated size, ~2x the allocated plans,
            # ~$450 each once tranche 2 filled). Same list meanrevert's loop
            # uses for the same reason: dedupe + concentration cap + allocator
            # scaling all act on it in place.
            momentum_trades = sorted((pl for pl in momentum_actionable if pl["direction"] != "NO TRADE"),
                                      key=lambda x: -x["conviction"])
            if not momentum_trades:
                print("\n  No actionable momentum trades this cycle.")
            else:
                print(f"\n  {len(momentum_trades)} actionable momentum plan(s):")
                for plan in momentum_trades:
                    ticker = plan["ticker"]
                    if not _fit_plan_to_utilization_ceiling(plan):
                        print(f"  {ticker} [momentum]: no margin room left below "
                              f"the {utilization_ceiling:.0f}% ceiling (already committed this "
                              f"cycle) — skipping.")
                        log_rows.append({"timestamp": _utc_now_naive().isoformat(), "mode": mode, "ticker": ticker,
                                          "coin": None, "direction": plan.get("direction"), "size": 0,
                                          "strategy": "momentum",
                                          "status": "SKIPPED", "detail": "would exceed utilization ceiling this cycle"})
                        continue
                    if mode == "LIVE" and plan["conviction"] >= HIGH_CONVICTION_ALERT_THRESHOLD:
                        send_alert(f"HIGH CONVICTION ({plan['conviction']:.0%}) {ticker} [momentum]: "
                                   f"{plan['direction']}  entry~${plan['entry']:,.6g}  "
                                   f"sl=${plan['sl1']:,.6g}  tp1=${plan['tp1']:,.6g}")
                    try:
                        row = _process_momentum_ticker(plan, broker, mode, args, open_positions, resting_coins, live_mids)
                        if plan.get("utilization_shrink_note") and row.get("detail"):
                            row["detail"] = f"{row['detail']} ({plan['utilization_shrink_note']})"
                        log_rows.append(row)
                        _shadow_record(row, args)
                        if row.get("status") in ("PENDING", "DRY_RUN", "SHADOW"):
                            running_margin_used += abs(plan["shares"]) * plan["entry"] / plan["leverage"]
                    except Exception as e:
                        print(f"  {ticker}: unexpected ERROR, skipping this ticker only — {e}")
                        log_rows.append({"timestamp": _utc_now_naive().isoformat(), "mode": mode, "ticker": ticker,
                                          "coin": None, "direction": plan.get("direction"), "size": 0,
                                          "strategy": "momentum",
                                          "status": "ERROR", "detail": f"unexpected error: {e}"})

    if args.enable_news:
        news_trades = sorted((pl for pl in news_actionable if pl["direction"] != "NO TRADE"),
                             key=lambda x: -x["conviction"])
        if not news_trades:
            print("\n  No actionable news trades this cycle.")
        else:
            print(f"\n  {len(news_trades)} actionable news plan(s):")
            for plan in news_trades:
                ticker = plan["ticker"]
                if not _fit_plan_to_utilization_ceiling(plan):
                    print(f"  {ticker} [news]: no margin room left below "
                          f"the {utilization_ceiling:.0f}% ceiling (already committed this "
                          f"cycle) — skipping.")
                    log_rows.append({"timestamp": _utc_now_naive().isoformat(), "mode": mode, "ticker": ticker,
                                      "coin": None, "direction": plan.get("direction"), "size": 0,
                                      "strategy": "news",
                                      "status": "SKIPPED", "detail": "would exceed utilization ceiling this cycle"})
                    continue
                if mode == "LIVE" and plan["conviction"] >= HIGH_CONVICTION_ALERT_THRESHOLD:
                    send_alert(f"HIGH CONVICTION ({plan['conviction']:.0%}) {ticker} [news]: "
                               f"{plan['direction']}  entry~${plan['entry']:,.6g}  "
                               f"sl=${plan['sl1']:,.6g}  tp1=${plan['tp1']:,.6g}")
                try:
                    row = _process_news_ticker(plan, broker, mode, args, open_positions, resting_coins, live_mids)
                    if plan.get("utilization_shrink_note") and row.get("detail"):
                        row["detail"] = f"{row['detail']} ({plan['utilization_shrink_note']})"
                    log_rows.append(row)
                    _shadow_record(row, args)
                    if row.get("status") in ("PENDING", "DRY_RUN", "SHADOW"):
                        running_margin_used += abs(plan["shares"]) * plan["entry"] / plan["leverage"]
                except Exception as e:
                    print(f"  {ticker}: unexpected ERROR, skipping this ticker only — {e}")
                    log_rows.append({"timestamp": _utc_now_naive().isoformat(), "mode": mode, "ticker": ticker,
                                      "coin": None, "direction": plan.get("direction"), "size": 0,
                                      "strategy": "news",
                                      "status": "ERROR", "detail": f"unexpected error: {e}"})

    # Alternative strategies (2026-10-20, user request): vol breakout, pairs,
    # funding carry, LST arb. The router logs every signal for grading
    # (hourly-throttled); alt_executor then opens the fresh ones whose
    # strategy is LIVE_ENABLED, within its own caps. Reached only when no
    # kill switch / utilization ceiling returned early above.
    if args.profile == "main":
        try:
            fresh = _im("67_alt_strategy_router").run_shadow_cycle()
            if fresh:
                alt_executor.open_from_signals(
                    broker, fresh, live=_real_entries(args), profile=args.profile, alert=_alert_and_print,
                    busy_coins=set(broker.get_open_positions()) | {o.get("coin") for o in broker.get_open_orders()})
        except Exception as e:
            print(f"  [alt] skipped this pass: {e}")
        # The router only scans hourly and was otherwise silent, so the console
        # looked like only meanrevert/momentum ran (2026-10-22). One line per cycle.
        try:
            active = [p for p in alt_executor.load_state(args.profile).get("packages", [])
                      if p.get("status") in alt_executor.ACTIVE]
            print(f"  [alt] {len(active)}/{alt_executor.MAX_PACKAGES} package(s) active"
                  + (": " + ", ".join(f"{p['strategy']} {p['key']} {p['direction']} ({p['status']})"
                                      for p in active) if active else ""))
        except Exception as e:
            print(f"  [alt] status unavailable: {e}")

    if not log_rows:
        print("\n  No actionable trades this run.")
        _append_log([])   # still flush any rows a previous cycle couldn't save
        return

    _append_log(log_rows)
    print(f"\n  Logged {len(log_rows)} row(s) to {LOG_PATH}")
    print("\nLive executor run complete.")


class _Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for st in self.streams:
            try:
                st.write(data)
                st.flush()
            except Exception:
                pass
        return len(data)

    def flush(self):
        for st in self.streams:
            try:
                st.flush()
            except Exception:
                pass


CONSOLE_LOG_MAX_BYTES = 500 * 1024 * 1024
CONSOLE_LOG_BACKUPS = 3


class _RotatingLogFile:
    """Append-only text log that rolls path -> path.1 -> ... -> path.N once
    it passes max_bytes (checked at open and on every write). 2026-10-22:
    main_live.log had grown to 7GB with no cap (~0.5GB/day). Never raises
    from write -- a logging failure must not reach the trading loop."""

    def __init__(self, path, max_bytes=None, backups=None):
        self.path = path
        self.max_bytes = CONSOLE_LOG_MAX_BYTES if max_bytes is None else max_bytes
        self.backups = CONSOLE_LOG_BACKUPS if backups is None else backups
        self._f = open(path, "a", encoding="utf-8", buffering=1)
        self._size = os.path.getsize(path)
        self._limit = self.max_bytes
        if self._size > self._limit:
            self._rotate()

    def _rotate(self):
        self._f.close()
        try:
            for i in range(self.backups - 1, 0, -1):
                src = f"{self.path}.{i}"
                if os.path.exists(src):
                    os.replace(src, f"{self.path}.{i + 1}")
            os.replace(self.path, f"{self.path}.1")
            self._limit = self.max_bytes
        except OSError:   # e.g. Windows: another program has the file open --
            self._limit = os.path.getsize(self.path) + self.max_bytes // 8   # keep appending, retry later
        self._f = open(self.path, "a", encoding="utf-8", buffering=1)
        self._size = os.path.getsize(self.path)

    def write(self, data):
        try:
            self._f.write(data)
            self._size += len(data)
            if self._size > self._limit:
                self._rotate()
        except Exception:
            pass
        return len(data)

    def flush(self):
        try:
            self._f.flush()
        except Exception:
            pass


def _tee_console_to_file(path):
    """Mirror everything --loop prints into `path` (append), with a timestamp
    header per run (2026-10-07: GRIFFAIN/PENDLE/ZEC were force-closed minutes
    after entry and the console -- the only record of WHICH rule fired -- was
    gone). Never raises; the terminal output is unchanged."""
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        f = _RotatingLogFile(path)
        f.write(f"\n===== run started {_utc_now_naive().isoformat()} UTC (pid {os.getpid()}) =====\n")
        sys.stdout = _Tee(sys.__stdout__, f)
        sys.stderr = _Tee(sys.__stderr__, f)
        print(f"[30] console also logged to {path}")
    except Exception as e:
        print(f"[30] console file logging unavailable ({e})")


def _keep_system_awake():
    """Ask Windows not to idle-sleep while the --loop process runs (2026-10-07,
    live GRIFFAIN: the laptop slept 06:10-13:54 UTC, no cycle ran, and a stop
    removed at 06:35 by a web-UI "cancel all" wasn't re-placed for 7h while the
    coin fell 28% -- -$45.77). SetThreadExecutionState(ES_CONTINUOUS |
    ES_SYSTEM_REQUIRED) lasts until this process exits. It blocks IDLE sleep
    only -- closing the lid or a manual Sleep still suspends the machine, and
    the display may still turn off. Never raises; no-op off Windows."""
    try:
        import ctypes
        ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
        if ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED):
            print("[30] Windows idle-sleep blocked while this loop runs (lid-close/manual sleep still suspend).")
    except Exception:
        pass



def main():
    p = argparse.ArgumentParser(description="Script 30 — Live Order Execution (Hyperliquid)")
    p.add_argument("--live", action="store_true",
                    help="Actually place orders. Without this flag, runs are "
                         "dry-run only — no orders are sent.")
    p.add_argument("--shadow", action="store_true",
                    help="Paper-trade every NEW entry instead of sending it (meanrevert, momentum, news, "
                         "alt book, Scout, news flips). Would-be entries are logged with status SHADOW and "
                         "followed to an exit on real candles in shadow_trades_log.csv -- report with "
                         "`python shadow_tracker.py`. Combine with --live (`--live --loop --shadow`) to "
                         "keep managing positions that are ALREADY open (stops/TPs/ratchet) with zero new risk.")
    p.add_argument("--shadow-equity", type=float, default=None, metavar="USD",
                    help="With --shadow only: size and gate every would-be entry as if the account held "
                         "this much equity (e.g. 600), instead of the real wallet balance. Lets the shadow "
                         "book keep collecting trades while the wallet is empty or below the drawdown floor. "
                         "Drawdown/peak state goes to separate *_shadow_* files so the real peak is untouched.")
    p.add_argument("--tickers", nargs="*", default=None, metavar="T",
                    help="Restrict to a subset of tickers (e.g. --tickers BTC ETH) "
                         "instead of the full dynamic universe.")
    p.add_argument("--loop", action="store_true",
                    help="Run forever, sleeping --interval minutes between checks, "
                         "instead of checking once and exiting.")
    p.add_argument("--interval", type=int, default=5, metavar="MINUTES",
                    help="Minutes between checks in --loop mode (default 5). The "
                         "systematic book's own daily-bar data/cache doesn't change "
                         "faster than every few hours, so this doesn't get fresher "
                         "underlying signals -- it's about reacting to fills/closes/"
                         "adoption sooner, not rescanning faster. Scout (new_listing_"
                         "sniper.py) is a separate standalone bot/process with its own "
                         "5-min default, not driven by this loop.")
    p.add_argument("--profile", choices=list(RISK_PROFILES), default="main",
                    help="Which wallet + risk tier to trade as (default main). "
                         "main = today's bot, config.json, unchanged behavior. "
                         "aggressive/conservative = separate wallets (config.aggressive.json / "
                         "config.conservative.json) with a different risk-tier preset -- see "
                         "RISK_PROFILES. testnet = Hyperliquid's sandbox via config.testnet.json, "
                         "same risk preset as main, for testing without real money. fade = a "
                         "SEPARATE wallet (config.fade.json) that takes the OPPOSITE side of every "
                         "signal -- see _fade_plan() and RISK_PROFILES['fade']. restart = a SEPARATE "
                         "wallet (config.restart.json) running the SAME logic/risk-tier as main, on "
                         "a clean wallet with no prior trade/incident history. Each profile logs to "
                         "its own file, never mixed with another's.")
    p.add_argument("--enable-momentum", action="store_true",
                    help="Also run the momentum/exhaustion screener (Script 27, dual-timeframe) "
                         "as a SECOND strategy on this SAME --profile wallet, sharing its equity/"
                         "margin pool with the meanrevert strategy -- each strategy's positions "
                         "are only ever invalidated by that strategy's own fresh signal (see "
                         "manage_open_positions()'s docstring for the 2026-07-20 collision this "
                         "fixes). Off by default -- explicit opt-in per profile. When off, this "
                         "file's behavior is byte-for-byte what it was before this flag existed.")
    p.add_argument("--momentum-interval", type=int, default=3, metavar="MINUTES",
                    help="Minutes between momentum-only checks when --enable-momentum and --loop "
                         "are both set (default 3, independent of --interval's meanrevert cadence "
                         "-- momentum setups fade in minutes, meanrevert's daily-bar signal doesn't "
                         "need checking nearly that often). Ignored without --enable-momentum.")
    p.add_argument("--manage-interval", type=float, default=None, metavar="MINUTES",
                    help="Minutes between PROTECTION-ONLY passes in --loop mode (2026-10-07): "
                         "reconcile fills, attach TPs, re-protect, manage positions, auto-cover "
                         "stop gaps -- no entry scans. Lets --interval/--momentum-interval be "
                         "slower (fewer threshold-blink entries, fewer API calls) without slowing "
                         "protection. Default: off (protection runs only with the entry scans, as before).")
    p.add_argument("--enable-news", action="store_true",
                    help="Also run the whale-headline entry scan (merged in 2026-09-14 from the "
                         "standalone news_entry_bot.py) as a THIRD strategy on this SAME --profile "
                         "wallet, sharing its equity/margin pool -- same pattern as --enable-momentum. "
                         "No separate --news-interval: the scan is cheap and runs every time this "
                         "cycle fires at all (same cadence as whichever of meanrevert/momentum "
                         "triggered it), not cadence-decoupled like momentum's own screener is. "
                         "News positions are exempted from signal-invalidation (a headline has no "
                         "'current signal' to re-check) and instead close via their own SL/TP or the "
                         "unconditional NEWS_MAX_HOLD_HOURS time-stop. HONEST CAVEAT (see NEWS_* "
                         "constants' own comment): this signal has never been backtested, forward-"
                         "tested only, by design -- NEWS_LIVE_ENABLED (module constant) is True as of "
                         "2026-09-14 on explicit user instruction, NOT after an observed soak period "
                         "the way MOMENTUM_LIVE_ENABLED's own flip was -- so --live really does place "
                         "real orders the first time you pass this flag. Off by default -- explicit "
                         "opt-in per profile.")
    p.add_argument("--news-ai-autonomous", action="store_true",
                    help="Explicit, opt-in, BOUNDED one-day trial (ported unchanged from "
                         "news_entry_bot.py's own --ai-autonomous): also lets an LLM decide WHETHER "
                         "and WHICH DIRECTION on headlines the deterministic news scan would reject "
                         "outright (see llm_advisor.get_llm_autonomous_headline_read()'s own "
                         "docstring for the exact decision boundary). Ignored without --enable-news. "
                         f"Auto-expires {NEWS_AI_AUTONOMOUS_MAX_HOURS:.0f}h after first passed "
                         "(persisted to disk, survives --loop/restarts, uses this file's OWN state "
                         "path -- see NEWS_AI_AUTONOMOUS_STATE_PATH's own comment) -- pass it again "
                         "after expiry to start a fresh, deliberate trial window rather than silently "
                         "resuming a stale one.")
    p.add_argument("--enable-scout", action="store_true",
                    help="Also run Scout (new_listing_sniper.py's new-Hyperliquid-listing sniper) "
                         "as a THIRD independent cadence in this SAME process/wallet -- same pattern "
                         "as --enable-momentum. 2026-09-11 explicit user choice: Scout used to insist "
                         "on being a fully separate process specifically to avoid MULTIPLE INDEPENDENT "
                         "processes racing the same wallet -- that reasoning doesn't apply to one "
                         "process visiting it sequentially on its own timer, which is exactly what "
                         "momentum already proved out here. Uses this profile's own log "
                         "({profile}_listing_bets_log.csv) and wallet -- no separate config.scout.json "
                         "needed. ON by default since 2026-10-27 (missed XTEN running the usual "
                         "command without it) -- this flag is now a no-op kept for old commands; "
                         "use --no-scout to turn it off.")
    p.add_argument("--no-scout", action="store_true",
                    help="Turn OFF Scout (new-listing sniper), which otherwise runs every "
                         "--scout-interval minutes in this process by default.")
    p.add_argument("--scout-interval", type=int, default=5, metavar="MINUTES",
                    help="Minutes between Scout checks when --enable-scout and --loop are both set "
                         "(default 5, matching new_listing_sniper.py's own standalone default -- a "
                         "fast-moving new listing's trailing stop needs to react quickly). Ignored "
                         "without --enable-scout.")
    p.add_argument("--allow-news-flip", action="store_true",
                    help="Arms the news-driven FLIP mechanism (2026-09-10): when a position gets "
                         "auto-closed on EXTREME adverse news (a named whale actor's own buy/sell, "
                         "see news_feed.WHALE_ACTORS), also write a pending-flip suggestion and alert "
                         "you to run --confirm-news-flip. Without this flag, extreme adverse news "
                         "still closes the position immediately (that part is always on) but no flip "
                         "is suggested. The flip itself NEVER executes from this flag alone -- it "
                         "always needs a separate --confirm-news-flip run (explicit user decision: "
                         "auto-reversing a position on a headline-driven heuristic needs a human step "
                         "in between, even when armed).")
    p.add_argument("--confirm-news-flip", nargs="*", default=None, metavar="TICKER",
                    help="Execute a pending news-flip suggestion for these tickers (from a prior "
                         f"--allow-news-flip close, valid for {PENDING_NEWS_FLIP_EXPIRY_HOURS:.0f}h -- "
                         "see PENDING_NEWS_FLIP_EXPIRY_HOURS). Requires --live. Opens the OPPOSITE "
                         "direction at the same margin/leverage the closed position had, with a "
                         "fresh ATR-based SL/TP -- same protection path as any other bot entry. "
                         "Expired or missing pending records are skipped with a printed reason, "
                         "never silently ignored.")
    p.add_argument("--macro-dampener-strength", type=float, default=None, metavar="0.0-1.0",
                    help="Explicit, opt-in, THIS-RUN-ONLY override of the CPI/FOMC/macro-news "
                         "dampener's strength (macro_events.py). Omit for full normal strength "
                         "(the safe default, unchanged from before this flag existed). 1.0 is the "
                         "same as omitting it. 0.0 fully defangs the dampener (score floor and "
                         "conviction cut both removed) while still REPORTING every event it detects "
                         "in every log line, so the caution stays visible even when it's not holding "
                         "anything back. A value in between (e.g. 0.5) halves both effects. Does NOT "
                         "persist -- has to be passed explicitly every run, so a future session never "
                         "silently inherits a weakened dampener. Exists because this is a defense "
                         "built for a real, named incident pattern (FOMC/CPI pump-and-dump -- see "
                         "user_fomc_trading_experience) -- loosening it is a deliberate, visible, "
                         "per-run choice, not a permanent setting.")
    args = p.parse_args()
    if args.shadow_equity is not None and not args.shadow:
        p.error("--shadow-equity only applies together with --shadow")
    if args.shadow_equity is not None and args.shadow_equity <= MIN_EQUITY_FLOOR:
        p.error(f"--shadow-equity must be above the ${MIN_EQUITY_FLOOR:,.0f} drawdown floor")
    mode = "LIVE" if args.live else "DRY_RUN"

    # Duplicate-process guard (2026-09-16, see _acquire_process_lock's own
    # docstring for the real incident) -- only meaningful for --live (a
    # duplicate DRY_RUN process never touches real orders/positions, no
    # need to block it). Checked as early as possible, before any broker
    # connection or setup, so a refused run does nothing at all.
    if args.live and not _acquire_process_lock(args.profile):
        return

    if args.live:
        llm_advisor.FAILURE_ALERT = send_alert
    print(f"[30] LLM advisor: {'SHADOW (logs only, size unchanged)' if LLM_ADVISOR_SHADOW else 'LIVE (adjusts size)'}"
          + ("" if llm_advisor.ANTHROPIC_API_KEY else " -- no ANTHROPIC_API_KEY set, so it's off entirely"))

    if args.macro_dampener_strength is not None:
        macro_events.set_dampener_strength(args.macro_dampener_strength)
        print(f"!! MACRO DAMPENER STRENGTH OVERRIDDEN to {args.macro_dampener_strength:.2f} "
              f"for this run only (--macro-dampener-strength). Normal strength is 1.0.")

    global LOG_PATH, MOMENTUM_STATE_PATH, OVERALL_STATE_PATH, ADOPTION_CANDIDATE_STATE_PATH, SIGNAL_STREAK_STATE_PATH
    global PENDING_NEWS_FLIP_STATE_PATH, SHADOW_ALLOCATOR_LOG_PATH, NEWS_AI_AUTONOMOUS_STATE_PATH
    global QUANTILE_TRANCHE_SHADOW_LOG_PATH, ORDERBOOK_IMBALANCE_LOG_PATH, STOP_COVERAGE_ALERT_STATE_PATH
    global EFFICIENCY_RATIO_SHADOW_LOG_PATH, TOKEN_UNLOCK_SHADOW_LOG_PATH
    global BTC_VOL_SHADOW_LOG_PATH, WEEKLY_RSI_SHADOW_LOG_PATH, KEY_LEVELS_SHADOW_LOG_PATH, TRADE_CONTEXT_SHADOW_LOG_PATH
    global BOOK_PRESSURE_LOG_PATH, ORDERBOOK_IMBALANCE_WEIGHTED_LOG_PATH
    shadow_tracker.set_profile(args.profile)
    if args.shadow:
        print(f"[30] SHADOW MODE: no new entries will be sent -- would-be trades go to "
              f"{os.path.basename(shadow_tracker.LOG_PATH)}"
              + (" (existing positions still managed live)" if args.live else ""))
    if args.profile != "main":
        LOG_PATH = os.path.join(SUITE_DIR, f"{args.profile}_orders_log.csv")
        SHADOW_ALLOCATOR_LOG_PATH = os.path.join(SUITE_DIR, f"{args.profile}_shadow_allocator_log.csv")
        MOMENTUM_STATE_PATH = os.path.join(SUITE_DIR, f"{args.profile}_momentum_gate_state.json")
        OVERALL_STATE_PATH = os.path.join(SUITE_DIR, f"{args.profile}_overall_gate_state.json")
        STOP_COVERAGE_ALERT_STATE_PATH = os.path.join(SUITE_DIR, f"{args.profile}_stop_coverage_alert_state.json")
        ADOPTION_CANDIDATE_STATE_PATH = os.path.join(SUITE_DIR, f"{args.profile}_adoption_candidates_state.json")
        SIGNAL_STREAK_STATE_PATH = os.path.join(SUITE_DIR, f"{args.profile}_momentum_signal_streak_state.json")
        PENDING_NEWS_FLIP_STATE_PATH = os.path.join(SUITE_DIR, f"{args.profile}_pending_news_flips_state.json")
        NEWS_AI_AUTONOMOUS_STATE_PATH = os.path.join(SUITE_DIR, f"{args.profile}_news_ai_autonomous_state.json")
        QUANTILE_TRANCHE_SHADOW_LOG_PATH = os.path.join(SUITE_DIR, f"{args.profile}_shadow_quantile_tranche_log.csv")
        EFFICIENCY_RATIO_SHADOW_LOG_PATH = os.path.join(SUITE_DIR, f"{args.profile}_shadow_efficiency_ratio_log.csv")
        TOKEN_UNLOCK_SHADOW_LOG_PATH = os.path.join(SUITE_DIR, f"{args.profile}_shadow_token_unlock_log.csv")
        BTC_VOL_SHADOW_LOG_PATH = os.path.join(SUITE_DIR, f"{args.profile}_shadow_btc_vol_log.csv")
        WEEKLY_RSI_SHADOW_LOG_PATH = os.path.join(SUITE_DIR, f"{args.profile}_shadow_weekly_rsi_log.csv")
        KEY_LEVELS_SHADOW_LOG_PATH = os.path.join(SUITE_DIR, f"{args.profile}_shadow_key_levels_log.csv")
        TRADE_CONTEXT_SHADOW_LOG_PATH = os.path.join(SUITE_DIR, f"{args.profile}_shadow_trade_context_log.csv")
        ORDERBOOK_IMBALANCE_LOG_PATH = os.path.join(SUITE_DIR, f"{args.profile}_orderbook_imbalance_log.csv")
        ORDERBOOK_IMBALANCE_WEIGHTED_LOG_PATH = os.path.join(
            SUITE_DIR, f"{args.profile}_orderbook_imbalance_weighted_log.csv")
        BOOK_PRESSURE_LOG_PATH = os.path.join(SUITE_DIR, f"{args.profile}_book_pressure_log.csv")
    if args.shadow:
        # Paper entries get their own overlay files (see _log_entry_overlays).
        _sb = lambda name: os.path.join(SUITE_DIR, f"{args.profile}_shadowbook_{name}.csv")
        QUANTILE_TRANCHE_SHADOW_LOG_PATH = _sb("quantile_tranche_log")
        EFFICIENCY_RATIO_SHADOW_LOG_PATH = _sb("efficiency_ratio_log")
        TOKEN_UNLOCK_SHADOW_LOG_PATH = _sb("token_unlock_log")
        BTC_VOL_SHADOW_LOG_PATH = _sb("btc_vol_log")
        WEEKLY_RSI_SHADOW_LOG_PATH = _sb("weekly_rsi_log")
        KEY_LEVELS_SHADOW_LOG_PATH = _sb("key_levels_log")
        TRADE_CONTEXT_SHADOW_LOG_PATH = _sb("trade_context_log")

    from hyperliquid_broker import HyperliquidBroker
    broker = HyperliquidBroker(profile=args.profile)
    if args.shadow_equity is not None:
        # Paper equity for the shadow book (2026-11-24, user request after the
        # wallet was emptied on Nov 21 and --shadow alone still halted at the
        # $50 floor, so 3 days produced no shadow trades). Every equity read on
        # THIS broker -- sizing, floor, kill switch, exposure caps, tilt --
        # sees the paper amount. Only valid with --shadow, so no real entry can
        # ever be sized off it. Peak/drawdown state is kept in separate files:
        # a $600 paper peak written to the real state would later make a real
        # (smaller) balance look like a deep drawdown and trip the kill switch.
        _paper_equity = float(args.shadow_equity)
        broker.get_equity = lambda: _paper_equity
        OVERALL_STATE_PATH = os.path.join(SUITE_DIR, f"{args.profile}_shadow_overall_gate_state.json")
        MOMENTUM_STATE_PATH = os.path.join(SUITE_DIR, f"{args.profile}_shadow_momentum_gate_state.json")
        print(f"[30] SHADOW EQUITY: sizing would-be trades off ${_paper_equity:,.2f} paper equity "
              f"(real wallet untouched); drawdown state -> {os.path.basename(OVERALL_STATE_PATH)}")
    import data_loader as dl

    args.enable_scout = not args.no_scout
    if args.enable_scout:
        # Matches new_listing_sniper.py's own main() override exactly (its
        # own comment: "'main'/... remain selectable... without needing a
        # 4th wallet funded yet") -- without this, its LOG_PATH stays at
        # the module default (new_listing_bets_log.csv) instead of this
        # profile's own file, which is also what 30_live_executor.py's
        # _load_scout_owned_coins() expects to find.
        new_listing_sniper.LOG_PATH = os.path.join(SUITE_DIR, f"{args.profile}_listing_bets_log.csv")

    if not args.loop:
        # do_momentum=True on a single run too -- --enable-momentum without
        # --loop should still scan momentum once, same as meanrevert does.
        # Same for --enable-scout.
        run_once(broker, dl, args, mode, do_meanrevert=True, do_momentum=args.enable_momentum)
        if args.enable_scout:
            new_listing_sniper.run_once(broker, args)
        return

    # Multi-cadence loop -- meanrevert always on --interval; momentum
    # (--enable-momentum) and scout (--enable-scout) are each independent
    # OPTIONAL cadences on their own interval, all sharing this one
    # process/wallet. Replaces the old two-branch (momentum on/off)
    # structure with one generalized loop (2026-09-11, adding scout as a
    # third cadence) -- a disabled cadence's due-time just stays at +inf
    # and never enters the min()/sleep calculation, so behavior for
    # existing --enable-momentum on/off combinations is unchanged.
    #
    # Meanrevert and momentum stay combined into ONE run_once() call per
    # tick when both happen to be due together (shares reconcile/live-mids
    # overhead, exactly as before this change) -- scout is fully
    # independent (new_listing_sniper.run_once() shares no setup with this
    # file's own run_once(), so there's no analogous efficiency reason to
    # combine those calls, and its own module docstring's original
    # "avoid multiple processes racing one wallet" concern doesn't apply
    # to one process visiting it sequentially on its own timer).
    now0 = datetime.now().timestamp()  # naive-ok: self-consistent relative scheduling deltas below, never compared against UTC
    next_mr_due = now0
    next_mom_due = now0 if args.enable_momentum else float("inf")
    next_manage_due = now0 + (args.manage_interval or 0) * 60 if args.manage_interval else float("inf")
    next_scout_due = now0 if args.enable_scout else float("inf")

    # Consecutive-failure circuit breaker (2026-09-11) -- confirmed gap:
    # a persistent problem (rate-limited/banned API key, network outage,
    # expired credentials) previously just printed a traceback and
    # silently retried forever, every cycle, with nothing ever escalating
    # it -- easy to miss for hours in a log file nobody's watching. This
    # doesn't change retry behavior (still retries every cycle exactly as
    # before) -- it only adds an ALERT once failures cross a threshold,
    # so a real outage gets surfaced instead of scrolling by silently.
    # Counters are independent per cadence (meanrevert+momentum share one,
    # scout has its own, matching how the two failure-catches below were
    # already split) and reset to 0 on the next success.
    CONSECUTIVE_FAILURE_ALERT_THRESHOLD = 3
    mr_mom_failures = 0
    scout_failures = 0

    label = f"meanrevert every {args.interval} min"
    if args.enable_momentum:
        label += f", momentum every {args.momentum_interval} min"
    if args.enable_scout:
        label += f", scout every {args.scout_interval} min"
    _tee_console_to_file(os.path.join(SUITE_DIR, "bot_logs", f"{args.profile}_live.log"))
    print(f"[30] Continuous mode — {label}. Ctrl+C to stop.\n")
    _keep_system_awake()

    while True:
        now = datetime.now().timestamp()  # naive-ok: same self-consistent scheduling system as now0 above
        do_meanrevert = now >= next_mr_due
        do_momentum = args.enable_momentum and now >= next_mom_due
        do_manage_only = (not (do_meanrevert or do_momentum)) and now >= next_manage_due
        do_scout = args.enable_scout and now >= next_scout_due

        if do_meanrevert or do_momentum or do_manage_only:
            try:
                # both False = protection-only pass (see --manage-interval)
                run_once(broker, dl, args, mode, do_meanrevert=do_meanrevert, do_momentum=do_momentum)
                mr_mom_failures = 0
            except Exception:
                mr_mom_failures += 1
                print(f"\n[30] Iteration failed ({mr_mom_failures} in a row), will retry next cycle:"
                      f"\n{traceback.format_exc()}")
                if (mr_mom_failures == CONSECUTIVE_FAILURE_ALERT_THRESHOLD
                        or (mr_mom_failures > CONSECUTIVE_FAILURE_ALERT_THRESHOLD
                            and mr_mom_failures % CONSECUTIVE_FAILURE_ALERT_THRESHOLD == 0)):
                    send_alert(f"main/momentum cycle has failed {mr_mom_failures} times in a row -- "
                               f"likely a real outage (API/credentials/network), not a one-off blip. "
                               f"Still retrying automatically, but check bot_logs/logs.")
            if do_meanrevert:
                next_mr_due = datetime.now().timestamp() + args.interval * 60  # naive-ok: same self-consistent scheduling system
            if do_momentum:
                next_mom_due = datetime.now().timestamp() + args.momentum_interval * 60  # naive-ok: same
            if args.manage_interval:
                # any pass (entry scans included) also manages, so restart the protection clock
                next_manage_due = datetime.now().timestamp() + args.manage_interval * 60  # naive-ok: same

        if do_scout:
            try:
                new_listing_sniper.run_once(broker, args)
                scout_failures = 0
            except Exception:
                scout_failures += 1
                print(f"\n[30] Scout iteration failed ({scout_failures} in a row), will retry next cycle:"
                      f"\n{traceback.format_exc()}")
                if (scout_failures == CONSECUTIVE_FAILURE_ALERT_THRESHOLD
                        or (scout_failures > CONSECUTIVE_FAILURE_ALERT_THRESHOLD
                            and scout_failures % CONSECUTIVE_FAILURE_ALERT_THRESHOLD == 0)):
                    send_alert(f"Scout cycle has failed {scout_failures} times in a row -- likely a "
                               f"real outage, not a one-off blip. Still retrying automatically, but "
                               f"check bot_logs/logs.")
            next_scout_due = datetime.now().timestamp() + args.scout_interval * 60  # naive-ok: same self-consistent scheduling system

        due_times = [next_mr_due, next_manage_due]
        next_desc = f"meanrevert {datetime.fromtimestamp(next_mr_due):%H:%M}"
        if args.enable_momentum:
            due_times.append(next_mom_due)
            next_desc += f", momentum {datetime.fromtimestamp(next_mom_due):%H:%M}"
        if args.enable_scout:
            due_times.append(next_scout_due)
            next_desc += f", scout {datetime.fromtimestamp(next_scout_due):%H:%M}"
        sleep_for = max(1.0, min(due_times) - datetime.now().timestamp())  # naive-ok: same self-consistent scheduling system
        print(f"\n[30] Sleeping ~{sleep_for/60:.1f} min — next: {next_desc}")
        try:
            time.sleep(sleep_for)
        except KeyboardInterrupt:
            print("\n[30] Stopped.")
            break


if __name__ == "__main__":
    main()
