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
gone; (b) otherwise, once unrealized ROE crosses PROFIT_RATCHET_TRIGGER_ROE,
the live SL is pulled to breakeven and then ratcheted further as price
extends favorably, locking in PROFIT_RATCHET_LOCK_FRACTION of the peak
favorable move — so a spike that never quite reaches static TP1/TP2 still
banks some of the gain instead of round-tripping back to breakeven.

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
import os
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager, nullcontext
from datetime import datetime
from importlib import import_module as _im
import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings("ignore")

from data_loader import load_all_assets, LOOKBACK_DAYS, load_all_funding, fetch_intraday

_r17 = _im("17_trade_planner")
generate_plan = _r17.generate_plan
apply_portfolio_risk_adjustments = _r17.apply_portfolio_risk_adjustments
calc_position_size = _r17.calc_position_size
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
    original = (_r17.ML_AVAILABLE, _r17.WALKFORWARD_MODEL_SELECTION, _r17.CONTROLLER_WALKFORWARD_SELECTION)
    _r17.ML_AVAILABLE = False
    _r17.WALKFORWARD_MODEL_SELECTION = False
    _r17.CONTROLLER_WALKFORWARD_SELECTION = False
    try:
        yield
    finally:
        (_r17.ML_AVAILABLE, _r17.WALKFORWARD_MODEL_SELECTION,
         _r17.CONTROLLER_WALKFORWARD_SELECTION) = original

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

BOOK_PRICE_BUFFER = 0.0005   # 5bps -- room for the live best bid/ask to tick
                                  # between the l2 snapshot and order submission.
                                  # Only ever TIGHTENS tolerant_entry_px toward
                                  # the real book (never widens it past the
                                  # ENTRY_PRICE_TOLERANCE/MOMENTUM_ENTRY_PRICE_
                                  # TOLERANCE ceiling above), so fill probability
                                  # never drops versus the flat-percentage price.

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

MAX_CONCURRENT_NEW_ENTRIES = 1    # when capital is too thin to size every
                                    # actionable signal above MIN_TRADE_NOTIONAL_
                                    # FLOOR, fully concentrate the cycle's risk
                                    # budget into this many by conviction instead
                                    # of diluting across all of them until most
                                    # fall under the floor. Trigger is self-scaling
                                    # (equity / trade count vs a safety multiple of
                                    # the floor), not a fixed dollar cutoff -- a
                                    # hardcoded threshold like "$50" would miss real
                                    # balances that sit just above it (e.g. $50.21).
LOW_CAPITAL_SAFETY_MULTIPLE = 2.0  # trigger when equity/len(trades) would land
                                    # under this many times MIN_TRADE_NOTIONAL_FLOOR

MIN_EQUITY_FLOOR = 100.0   # was 50.0 -- raised 2026-07-29 (explicit user
                            # request ahead of the first live run on the new
                            # wallet: "i cant lose 150"). Absolute-dollar
                            # backstop: if combined equity is at or below
                            # this, no NEW entries are placed this run (or
                            # any run, until equity recovers above it).
                            # Does NOT touch existing positions -- each one
                            # already has its own live SL/TP managing it, and
                            # force-closing everything mid-drawdown could
                            # realize losses at exactly the wrong moment.
                            # Works alongside the percentage-based
                            # OVERALL_DRAWDOWN_KILL_SWITCH_PCT below --
                            # whichever gate trips first blocks new entries.

OVERALL_DRAWDOWN_KILL_SWITCH_PCT = 0.60   # account-wide, peak-equity-relative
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

MAX_PORTFOLIO_MARGIN_UTILIZATION_PCT = 80.0   # was 60.0 -- raised 2026-07-29
                            # (explicit user request: "we will be using 80
                            # percent of our folder") now that
                            # OVERALL_DRAWDOWN_KILL_SWITCH_PCT above is the
                            # primary account-level brake -- this ceiling's job
                            # is just capping how much of equity is committed
                            # as margin at once, not drawdown protection.
                            # book-wide cap on already-committed
                            # margin (existing positions), as a % of equity, before
                            # NEW entries are blocked outright. apply_portfolio_risk_
                            # adjustments()'s gross-exposure cap only ever looked at
                            # the trades being considered THIS cycle -- it had no
                            # visibility into margin already committed by positions
                            # opened on prior days, which is exactly how the book
                            # crept up to 98% margin utilization with nothing ever
                            # flagging it. This is a hard binary gate (blocks ALL new
                            # entries once already at/above the ceiling), not a
                            # partial-headroom calculation -- simpler to verify is
                            # worth more than precision here. Existing positions and
                            # their SL/TP are untouched either way.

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

ENABLE_TRANCHE_AVERAGING = True   # bounded 2-tranche scale-in: splits a trade's
                            # already-computed risk-budgeted size into two equal
                            # entries -- the original planned entry, and one
                            # contingent "add" at a worse price if it fires before
                            # the original stop. NOT unbounded martingale: total risk
                            # across both tranches is capped at exactly what ONE
                            # normal single-entry trade risks today (see
                            # reconcile_tranches()'s final-stop math) -- averaging in
                            # changes the entry price distribution, never the total
                            # dollar risk. Flip to False to revert to today's exact
                            # single-bracket behavior with no other code changes.
TRANCHE_ADD_FRACTION = 0.5   # tranche 2 triggers this fraction of the way from the
                            # original entry to the original SL1 (0.5 = halfway) --
                            # meaningfully adverse but with room left before the
                            # stop that would otherwise close tranche 1 alone.

# PROFIT_RATCHET_TRIGGER_ROE (unrealized pnl / margin_used at which a tracked
# position's live SL first gets pulled to breakeven) and
# PROFIT_RATCHET_LOCK_FRACTION (fraction of the peak favorable move locked in
# once triggered) are tuned PER PROFILE below in RISK_PROFILES, not here --
# conservative locks in earlier/tighter (protect capital fast), aggressive
# later/looser (give higher-leverage moves room to run). Static TP1/TP2 (see
# module docstring) only protect profit if price happens to touch the exact
# planned target -- a leveraged position can show a large ROE gain on a
# comparatively small price move, spike near TP without ever touching it,
# then reverse all the way back to breakeven or worse while the SL never
# moves from its original entry-time level. manage_open_positions() closes
# that gap; the SL only ever moves in the position's favor once triggered --
# a pullback after a new peak still exits at the better level already locked
# in, never back toward the original entry-time stop.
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
RISK_PROFILES = {
    "main": dict(
        max_risk_pct=None, max_leverage=None, max_position_pct=None,
        max_portfolio_utilization_pct=MAX_PORTFOLIO_MARGIN_UTILIZATION_PCT,
        enable_tranche_averaging=True,
        profit_ratchet_trigger_roe=0.15, profit_ratchet_lock_fraction=0.50,
    ),
    "aggressive": dict(
        max_risk_pct=0.15, max_leverage=25.0, max_position_pct=65.0,
        max_portfolio_utilization_pct=75.0,
        enable_tranche_averaging=True,
        # Higher-leverage, higher-conviction tier -- let winners run further
        # before capping upside (higher trigger, smaller locked fraction)
        # rather than protecting profit as eagerly as the other tiers.
        profit_ratchet_trigger_roe=0.22, profit_ratchet_lock_fraction=0.35,
    ),
    "conservative": dict(
        max_risk_pct=0.03, max_leverage=5.0, max_position_pct=30.0,
        max_portfolio_utilization_pct=35.0,
        enable_tranche_averaging=False,   # simplest, most predictable behavior for the cautionary tier
        # Capital-protection tier -- lock in gains earlier and harder than
        # the other tiers, consistent with its lower risk/leverage ceilings.
        profit_ratchet_trigger_roe=0.10, profit_ratchet_lock_fraction=0.65,
    ),
    "testnet": dict(
        max_risk_pct=None, max_leverage=None, max_position_pct=None,
        max_portfolio_utilization_pct=MAX_PORTFOLIO_MARGIN_UTILIZATION_PCT,
        enable_tranche_averaging=True,
        profit_ratchet_trigger_roe=0.15, profit_ratchet_lock_fraction=0.50,
    ),
}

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
MOMENTUM_MAX_RISK_PCT = 0.045
MOMENTUM_MIN_LEVERAGE = 2.0
MOMENTUM_MAX_LEVERAGE = 3.5
MOMENTUM_MAX_POSITION_PCT = 70.0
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
MOMENTUM_RATCHET_TRIGGER_ROE = 0.12
MOMENTUM_RATCHET_LOCK_FRACTION = 0.40
MOMENTUM_RATCHET_MIN_STEP_PCT = 0.01
MOMENTUM_ENTRY_PRICE_TOLERANCE = 0.004
MOMENTUM_STALE_ENTRY_MINUTES = 45
MOMENTUM_DRAWDOWN_KILL_SWITCH_PCT = 0.35   # was 0.20 -- raised 2026-07-22 after it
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

SUITE_DIR = os.path.dirname(os.path.abspath(__file__))
LOG_PATH = os.path.join(SUITE_DIR, "live_orders_log.csv")
MOMENTUM_STATE_PATH = os.path.join(SUITE_DIR, "main_momentum_gate_state.json")   # remapped per-profile in main()
OVERALL_STATE_PATH = os.path.join(SUITE_DIR, "main_overall_gate_state.json")   # OVERALL_DRAWDOWN_KILL_SWITCH_PCT's
                                                                                # peak-equity watermark; separate file
                                                                                # from MOMENTUM_STATE_PATH so the two
                                                                                # kill switches don't stomp each
                                                                                # other's peak. Remapped per-profile
                                                                                # in main(), same as momentum's.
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
            "origin"]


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
    derived view for your own tracking, not a second source of truth."""
    log_df.to_csv(LOG_PATH, index=False)
    manual_path = LOG_PATH.replace(".csv", "_manual.csv")
    manual_df = log_df[log_df.get("origin", pd.Series(dtype=str)) == "adopted"] if "origin" in log_df.columns else log_df.iloc[0:0]
    manual_df.to_csv(manual_path, index=False)


def _append_log(rows):
    if not rows:
        return
    log_df = pd.concat([_load_log(), pd.DataFrame(rows)], ignore_index=True)
    _save_log(log_df)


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


def generate_momentum_signals():
    """
    Ported unchanged from 48_momentum_executor.py. Runs both of Script 27's
    profiles fresh and returns actionable LONG (EXPLOSIVE) / SHORT
    (EXHAUSTION) plans for every coin clearing the score floor on BOTH
    timeframes at once. Entry/SL/TP use the DAY (15m) timeframe's price and
    volatility. Returns a LIST of dicts (not a coin-keyed dict like
    meanrevert's plan_by_coin) -- callers build their own coin-keyed views.
    """
    swing = _r27.scan_once("swing", plot=False)
    day = _r27.scan_once("day", plot=False)
    if swing is None or day is None:
        return []

    common = swing.index.intersection(day.index)
    plans = []
    for name in common:
        sw, dy = swing.loc[name], day.loc[name]
        price, cv = float(dy["price"]), float(dy["cv"])

        # Trend veto (2026-07-28): don't chase an EXPLOSIVE breakout LONG
        # against a bearish trend, and don't short an EXHAUSTION "top" while
        # trend is still bullish -- same incident class, same fix pattern
        # 17_trade_planner.py's quantile branch already got on 2026-07-24
        # (see that fix's own comment). Uses the DAY timeframe's trend since
        # entry/SL/TP are already priced off DAY (see this function's own
        # docstring), not swing's.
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
        day_trend = dy.get("trend", "NEUTRAL")

        if (sw["explosion_score"] >= MOMENTUM_EXPLOSION_SCORE_MIN
                and dy["explosion_score"] >= MOMENTUM_EXPLOSION_SCORE_MIN
                and day_trend != "BEARISH"):
            conviction = (float(sw["explosion_score"]) + float(dy["explosion_score"])) / 200.0
            sl, tp = compute_squeeze_trade_levels(price, cv, "LONG")
            plans.append({"ticker": name, "direction": "LONG", "entry": price, "sl1": sl, "tp1": tp,
                          "conviction": conviction, "swing_score": float(sw["explosion_score"]),
                          "day_score": float(dy["explosion_score"])})

        if (sw["exhaustion_score"] >= MOMENTUM_EXHAUSTION_SCORE_MIN
                and dy["exhaustion_score"] >= MOMENTUM_EXHAUSTION_SCORE_MIN
                and day_trend != "BULLISH"):
            conviction = (float(sw["exhaustion_score"]) + float(dy["exhaustion_score"])) / 200.0
            sl, tp = compute_squeeze_trade_levels(price, cv, "SHORT")
            plans.append({"ticker": name, "direction": "SHORT", "entry": price, "sl1": sl, "tp1": tp,
                          "conviction": conviction, "swing_score": float(sw["exhaustion_score"]),
                          "day_score": float(dy["exhaustion_score"])})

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
    try:
        import requests
        requests.post(f"https://api.telegram.org/bot{token}/sendMessage",
                       json={"chat_id": chat_id, "text": f"[Script 30] {message}"},
                       timeout=10)
    except Exception:
        pass


def reconcile_live_orders(broker):
    """
    live_orders_log.csv only records intent at entry time -- this fills in
    what actually happened. For every LIVE row that placed an entry
    (status PLACED or SL_ONLY) and isn't marked closed yet: if that coin no
    longer shows an open position on Hyperliquid, pull fills since the
    entry's timestamp and sum the closing ones (side-effect of the
    "skip tickers with an open position" rule elsewhere in this script --
    at most one logical trade per coin is ever open at a time, so every
    Close fill for that coin in the window belongs to this row) into a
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

    for col in ("exit_price", "realized_pnl", "exit_time", "mfe_pct", "mae_pct"):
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

        entry_ts_ms = int(pd.Timestamp(row["timestamp"]).timestamp() * 1000)
        try:
            fills = broker.get_fills_since(coin, entry_ts_ms)
        except Exception:
            continue   # transient API issue -- retry next run
        closes = [f for f in fills if "Close" in f.get("dir", "")]
        if not closes:
            continue   # exchange hasn't reported the closing fill(s) yet -- retry next run

        total_pnl = sum(float(f["closedPnl"]) for f in closes)
        total_sz  = sum(float(f["sz"]) for f in closes)
        exit_px   = (sum(float(f["px"]) * float(f["sz"]) for f in closes) / total_sz
                     if total_sz else None)
        exit_time = pd.Timestamp(max(f["time"] for f in closes), unit="ms").isoformat()

        log_df.loc[idx, "exit_price"]   = exit_px
        log_df.loc[idx, "realized_pnl"] = total_pnl
        log_df.loc[idx, "exit_time"]    = exit_time
        log_df.loc[idx, "closed"]       = True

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

        newly_closed.append({"ticker": row["ticker"], "coin": coin, "pnl": total_pnl, "exit_px": exit_px})

    _save_log(log_df)
    return log_df, newly_closed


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
            # protection. Momentum never uses tranches, so this never fires
            # for a momentum row.
            if row.get("tranche2_status") == "RESTING":
                log_df.loc[idx, "status"] = "SL_ONLY"
                log_df.loc[idx, "detail"] = "tranche 1 filled, SL active; watching for tranche 2"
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

            if strategy == "momentum":
                # Momentum: one TP leg at the full size (Script 27 produces
                # one target, not two) -- stored in tp1_oid like meanrevert's
                # first leg, so manage_open_positions()'s existing tp1/tp2
                # cancel-on-ratchet loop needs no separate momentum branch.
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
                    send_alert(f"{row['ticker']} ({coin}) [momentum]: bracket filled and SL is "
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
            # Momentum actively cancels a still-unfilled entry once it's old
            # enough that the setup has likely faded -- unlike meanrevert's
            # GTC brackets, which rest indefinitely (a daily-bar setup doesn't
            # go stale in under an hour the way a 15m breakout does).
            if strategy == "momentum":
                age_min = (datetime.now() - pd.Timestamp(row["timestamp"]).to_pydatetime()).total_seconds() / 60.0
                if age_min >= MOMENTUM_STALE_ENTRY_MINUTES:
                    if not live:
                        print(f"  [DRY RUN] {row['ticker']} ({coin}): stale unfilled entry "
                              f"({age_min:.0f}min) -- would cancel now, no order sent.")
                        continue
                    try:
                        for o in broker.get_open_orders():
                            if o.get("coin") == coin:
                                broker.cancel_order(coin, int(o["oid"]))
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
                try:
                    broker.cancel_order(coin, int(tranche2_oid))
                except Exception:
                    pass   # already gone/filled/invalid -- nothing more to do
            log_df.loc[idx, "tranche2_status"] = "CANCELLED"
            log_df.loc[idx, "detail"] = "original SL fired before tranche 2 filled; add order cancelled"
            continue

        current_sz = abs(open_positions[coin]["szi"])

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
            avg_price = (entry_orig + trigger_px) / 2
            final_stop = avg_price + (sl1_orig - entry_orig)
            new_tp1 = avg_price + (tp1_orig - entry_orig)
            new_tp2 = avg_price + (tp2_orig - entry_orig)

            try:
                _retry(lambda: broker.stop_loss(coin, not is_buy, current_sz, final_stop))
                if pd.notna(row.get("sl_oid")):
                    try:
                        broker.cancel_order(coin, int(row["sl_oid"]))
                    except Exception:
                        pass   # harmless if already gone/triggered -- the new SL is what matters now
                tp1_sz = broker.round_size(coin, current_sz / 2)
                tp2_sz = round(current_sz - tp1_sz, 10)
                tp1_resp = _retry(lambda: broker.take_profit(coin, not is_buy, tp1_sz, new_tp1))
                tp2_resp = _retry(lambda: broker.take_profit(coin, not is_buy, tp2_sz, new_tp2))
                tp1_oids, tp2_oids = _order_oids(tp1_resp), _order_oids(tp2_resp)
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
                    if pd.notna(row.get("sl_oid")):
                        try:
                            broker.cancel_order(coin, int(row["sl_oid"]))
                        except Exception:
                            pass   # harmless if already gone/triggered -- the new SL is what matters now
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
            tp1_sz = float(row["tp1_sz"]) if pd.notna(row.get("tp1_sz")) else 0.0
            tp2_sz = float(row["tp2_sz"]) if pd.notna(row.get("tp2_sz")) else 0.0
            try:
                tp1_resp = _retry(lambda: broker.take_profit(coin, not is_buy, tp1_sz, float(row["tp1"])))
                tp2_resp = _retry(lambda: broker.take_profit(coin, not is_buy, tp2_sz, float(row["tp2"])))
                tp1_oids, tp2_oids = _order_oids(tp1_resp), _order_oids(tp2_resp)
                log_df.loc[idx, "tp1_oid"] = tp1_oids[0] if tp1_oids else None
                log_df.loc[idx, "tp2_oid"] = tp2_oids[0] if tp2_oids else None
                log_df.loc[idx, "status"] = "PLACED"
                log_df.loc[idx, "tranche2_status"] = "CANCELLED"
                log_df.loc[idx, "detail"] = "tranche 2 never filled (expired/cancelled); TP attached for tranche 1 only"
            except Exception as e:
                log_df.loc[idx, "status"] = "TP_FAILED"
                log_df.loc[idx, "tranche2_status"] = "CANCELLED"
                log_df.loc[idx, "detail"] = f"tranche 2 never filled; TP attach failed after retries: {e}"
        # else: tranche 2 still resting, size unchanged -- still waiting, no action.

    _save_log(log_df)
    return log_df, finalized


def manage_open_positions(broker, plan_direction_by_coin_by_strategy, ratchet_params_by_strategy,
                           open_positions=None, open_orders=None,
                           skip_invalidation_coins=None, live=True):
    """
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

      2. Profit ratchet: for a position NOT closed by (1), once unrealized
         ROE (pnl / margin_used) crosses PROFIT_RATCHET_TRIGGER_ROE, the
         live SL is replaced with one at breakeven, then ratcheted further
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

    ratchet_params_by_strategy: {"meanrevert": (trigger_roe, lock_fraction,
    min_step_pct), "momentum": (...)} -- each strategy ratchets on its own
    tuned thresholds (momentum's are tighter/looser than meanrevert's own
    per-profile settings, see MOMENTUM_RATCHET_* constants).
    """
    log_df = _load_log()
    if log_df.empty:
        return log_df, []

    if "peak_price" not in log_df.columns:
        log_df["peak_price"] = np.nan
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
        margin_used = pos.get("margin_used")
        if margin_used is not None and margin_used < MIN_TRADE_MARGIN_FLOOR:
            print(f"  !! {row['ticker']} ({coin}): margin ${margin_used:.2f} is below the "
                  f"${MIN_TRADE_MARGIN_FLOOR:.0f} floor (likely a manual leverage change since "
                  f"entry) -- alert only, no automatic action taken.")
            send_alert(f"{row['ticker']} ({coin}): margin ${margin_used:.2f} has fallen below "
                       f"the ${MIN_TRADE_MARGIN_FLOOR:.0f} floor (likely a manual leverage "
                       f"change) -- alert only, review manually.")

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
        now_ts = pd.Timestamp.now(tz=entry_ts.tz) if entry_ts.tz is not None else pd.Timestamp.now()
        days_held = (now_ts - entry_ts).total_seconds() / 86400
        if (days_held >= MAX_ADVERSE_HOLD_DAYS and pos.get("unrealized_pnl", 0) <= 0
                and origin != "adopted"):
            if not live:
                print(f"  [DRY RUN] {row['ticker']} ({coin}): stale thesis ({days_held:.1f}d, "
                      f"still a loser) -- would close now, no order sent.")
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
        if (current_direction is not None and current_direction != pos["side"]
                and origin != "adopted"
                and strategy != "momentum"
                and coin not in (skip_invalidation_coins or ())):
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
            print(f"  {row['ticker']} ({coin}): signal invalidated ({pos['side']} -> "
                  f"{current_direction}) -- position closed, resting orders cancelled.")
            send_alert(f"{row['ticker']} ({coin}): signal invalidated ({pos['side']} -> "
                       f"{current_direction}) -- position closed, resting orders cancelled.")
            invalidated.append({"ticker": row["ticker"], "coin": coin,
                                 "from_side": pos["side"], "to_direction": current_direction})
            continue   # nothing left to ratchet -- it's flat now

        if pd.isna(row.get("sl_oid")):
            continue   # no tracked SL order id -- can't safely cancel/replace, leave alone
        margin_used = pos["margin_used"]
        if margin_used <= 0 or pos["szi"] == 0:
            continue
        is_buy = row["direction"] == "LONG"
        entry_px = pos["entry_px"] if pos["entry_px"] else float(row["entry_price"])
        current_px = entry_px + pos["unrealized_pnl"] / pos["szi"]
        roe = pos["unrealized_pnl"] / margin_used

        prior_peak = float(row["peak_price"]) if pd.notna(row.get("peak_price")) else entry_px
        peak_px = max(prior_peak, current_px) if is_buy else min(prior_peak, current_px)
        log_df.loc[idx, "peak_price"] = peak_px

        trigger_roe, lock_fraction, min_step_pct = ratchet_params_by_strategy.get(
            strategy, ratchet_params_by_strategy["meanrevert"])

        if roe < trigger_roe:
            continue

        breakeven = entry_px
        ratcheted = (entry_px + lock_fraction * (peak_px - entry_px) if is_buy
                     else entry_px - lock_fraction * (entry_px - peak_px))
        target_sl = max(breakeven, ratcheted) if is_buy else min(breakeven, ratcheted)

        current_sl = float(row["sl1"])
        improved = (target_sl > current_sl * (1 + min_step_pct) if is_buy
                    else target_sl < current_sl * (1 - min_step_pct))
        if not improved:
            continue

        if not live:
            print(f"  [DRY RUN] {row['ticker']} ({coin}): profit ratchet would move SL to "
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
            try:
                broker.cancel_order(coin, int(row["sl_oid"]))
            except Exception:
                pass   # already gone/triggered -- the new SL is what matters now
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

            log_df.loc[idx, "detail"] = (f"profit ratchet: SL moved to {target_sl:.6g} "
                                          f"(ROE {roe:.1%}, peak {peak_px:.6g})")
            print(f"  {row['ticker']} ({coin}): profit ratchet — SL moved to ${target_sl:,.4g} "
                  f"(ROE {roe:+.1%}, peak ${peak_px:,.4g}).")
        except Exception as e:
            print(f"  {row['ticker']} ({coin}): profit ratchet SL update FAILED "
                  f"(original SL still live): {e}")

    _save_log(log_df)
    return log_df, invalidated


def _load_scalp_owned_coins(profile):
    """Coins with a currently OPEN position that 54_scalp_trader.py's own
    log knows about, for THIS profile -- {profile}_scalp_orders_log.csv,
    same naming convention scalp's own main() uses (always profile-prefixed,
    unlike this file's own LOG_PATH which is unprefixed for "main").

    2026-07-30 fix (confirmed real, live-money interaction, not hypothetical):
    adopt_unprotected_positions() below has zero awareness of scalp as a
    concept -- to it, "untracked open position with a live protective order"
    is indistinguishable from "opened manually" or "opened by scalp". Since
    a scalp entry always has a live SL the instant it fills (bracket_entry,
    atomic), EVERY scalp position was getting swept into THIS file's own
    tracking within one cycle of opening (the "untracked, has existing
    protection, just adopt" branch), origin="adopted", strategy=None. From
    that point on, manage_open_positions()'s profit ratchet -- which is NOT
    exempted for adopted positions, only signal-invalidation/stale-thesis
    force-close is -- would treat it as its own, and could replace scalp's
    SL with a ratcheted one on meanrevert's trigger/lock parameters, entirely
    invisible to scalp's own log/reconcile() (which never learns the sl_oid
    changed). Not fund-losing (the position stays protected throughout,
    reduce-only orders don't stack), but two independently-designed
    management philosophies (scalp's fixed-TP + max-hold timeout vs this
    file's trailing ratchet) silently fighting over the same position's
    stop order was never intended. Fix: never adopt a coin scalp's own log
    still considers open -- leave it alone entirely, same as any other
    coin this bot has no business touching. Best-effort: a missing/corrupt
    scalp log just means nothing gets excluded (today's exact pre-fix
    behavior), never blocks adoption of genuinely orphaned positions.
    """
    scalp_log_path = os.path.join(SUITE_DIR, f"{profile}_scalp_orders_log.csv")
    if not os.path.exists(scalp_log_path):
        return set()
    try:
        scalp_df = pd.read_csv(scalp_log_path)
        if scalp_df.empty or "coin" not in scalp_df.columns:
            return set()
        if "closed" in scalp_df.columns:
            scalp_df["closed"] = scalp_df["closed"].fillna(False).astype(bool)
        else:
            scalp_df["closed"] = False
        open_mask = scalp_df["status"].isin(["PENDING", "OPEN", "TP_FAILED"]) & (~scalp_df["closed"])
        return set(scalp_df.loc[open_mask, "coin"].dropna())
    except Exception:
        return set()   # can't tell -- don't block adoption of a genuinely orphaned position over this


def adopt_unprotected_positions(broker, plan_by_coin_meanrevert, plan_by_coin_momentum,
                                 open_positions=None, open_orders=None, live=True, profile="main"):
    """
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

    scalp_owned_coins = _load_scalp_owned_coins(profile)

    adopted = []
    new_rows = []
    updated_any = False
    for coin, pos in open_positions.items():
        if coin in scalp_owned_coins:
            continue   # scalp's own position, scalp's own management -- not ours to touch
        already_tracked = coin in tracked_coins
        existing = [o for o in open_orders
                    if o.get("coin") == coin and float(o.get("sz", 0) or 0) > 0]
        if already_tracked and existing:
            continue   # normal case: tracked, and still has a live protective order

        is_buy = pos["side"] == "LONG"
        entry_px = pos["entry_px"]
        sz = abs(pos["szi"])
        leverage = (round(pos["position_value"] / pos["margin_used"], 2)
                    if pos.get("margin_used") else None)

        if existing:
            # Reached only when NOT already_tracked (the already_tracked+existing
            # case continued above) -- genuinely untracked position, existing
            # protection assumed sufficient, just adopt into tracking.
            sl_oid = existing[0].get("oid")
            print(f"  {coin}: untracked open position adopted into tracking "
                  f"({len(existing)} existing live order(s) found -- not adding a duplicate).")
            send_alert(f"{coin}: found an untracked open position (opened/resized outside "
                       f"the bot) with {len(existing)} existing live order(s) -- adopted into "
                       f"tracking, assumed already protected. Worth double-checking manually.")
            new_rows.append({
                "timestamp": datetime.now().isoformat(), "mode": "LIVE", "ticker": coin,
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

        mr_plan = plan_by_coin_meanrevert.get(coin)
        has_mr = mr_plan is not None and mr_plan.get("direction") != "NO TRADE"
        mom_plan = plan_by_coin_momentum.get(coin)
        has_mom = mom_plan is not None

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
                "timestamp": datetime.now().isoformat(), "mode": "LIVE", "ticker": ticker,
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

    # Save order matters: updates must land BEFORE _append_log's own fresh
    # _load_log() call below, or they'd be silently overwritten by a stale
    # on-disk read.
    if updated_any:
        _save_log(log_df)
    if new_rows:
        _append_log(new_rows)
    return adopted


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
    ml = plan.get("ml")
    bd = plan.get("bayes_detect")
    base_row = {"timestamp": datetime.now().isoformat(), "mode": mode, "ticker": ticker,
                 "coin": coin, "direction": plan["direction"], "leverage": plan["leverage"],
                 "entry_price": plan["entry"], "sl1": plan["sl1"],
                 "tp1": plan["tp1"], "tp2": plan["tp2"], "strategy": "meanrevert", "origin": "bot_entry",
                 "regime": plan.get("regime"), "conviction": plan.get("conviction"),
                 "fc_source": plan.get("fc_source"), "fc_total": plan.get("fc_total"),
                 "ml_signal": ml["signal"] if ml else None,
                 "ml_confidence": ml["confidence"] if ml else None,
                 "bayes_signal": bd["signal"] if bd else None,
                 "bayes_confidence": bd["confidence"] if bd else None,
                 # Directional string (LONG/SHORT), not the raw boolean plan["quantile_signal"] --
                 # matches ml_signal/bayes_signal's convention so 29_live_accuracy_check.py's
                 # existing grade_pending() comparison pattern (row["X_signal"] == "LONG") works unchanged.
                 "quantile_signal": plan["direction"] if plan.get("quantile_signal") else None}

    if coin is None:
        print(f"  {ticker}: no Hyperliquid symbol mapping — skipping.")
        return {**base_row, "size": 0, "status": "SKIPPED", "detail": "no coin mapping"}

    if coin in open_positions:
        print(f"  {ticker} ({coin}): position already open on Hyperliquid — skipping (no duplicate entry).")
        return {**base_row, "size": 0, "status": "SKIPPED", "detail": "position already open"}

    if coin in resting_coins:
        print(f"  {ticker} ({coin}): already has a resting entry bracket — skipping (no duplicate order).")
        return {**base_row, "size": 0, "status": "SKIPPED", "detail": "bracket entry already resting"}

    is_buy = plan["direction"] == "LONG"
    sz = broker.round_size(coin, plan["shares"])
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
    best_bid, best_ask = broker.get_best_bid_ask(coin)
    if is_buy and best_ask:
        tolerant_entry_px = min(tolerant_entry_px, best_ask * (1 + BOOK_PRICE_BUFFER))
    elif not is_buy and best_bid:
        tolerant_entry_px = max(tolerant_entry_px, best_bid * (1 - BOOK_PRICE_BUFFER))

    notional = sz * tolerant_entry_px
    if notional < MIN_TRADE_NOTIONAL_FLOOR:
        print(f"  {ticker} ({coin}): notional ${notional:.2f} (at tolerant entry price) below "
              f"the ${MIN_TRADE_NOTIONAL_FLOOR:.0f} worth-doing floor — skipping.")
        return {**base_row, "size": 0, "status": "SKIPPED",
                "detail": f"notional ${notional:.2f} below ${MIN_TRADE_NOTIONAL_FLOOR:.0f} floor"}

    margin = notional / plan["leverage"]
    if margin < MIN_TRADE_MARGIN_FLOOR:
        print(f"  {ticker} ({coin}): margin ${margin:.2f} (notional/leverage) below "
              f"the ${MIN_TRADE_MARGIN_FLOOR:.0f} floor — skipping.")
        return {**base_row, "size": 0, "status": "SKIPPED",
                "detail": f"margin ${margin:.2f} below ${MIN_TRADE_MARGIN_FLOOR:.0f} floor"}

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

    # Bounded 2-tranche averaging: split the SAME already risk-budgeted `sz`
    # into two equal halves rather than committing it all at the original
    # entry. Tranche 1 is submitted exactly as a normal single-entry trade
    # (bracket_entry, protected by the ORIGINAL sl1 the instant it fills --
    # if tranche 2 never fills, tranche 1 alone is still fully protected).
    # Tranche 2 is a separate, plain resting limit order at a worse,
    # contingent price -- see reconcile_tranches() for what happens once
    # its fate (filled / cancelled / never resting) is known. Falls back to
    # today's exact single-entry behavior if the flag is off or the split
    # would round to 0.
    use_tranches = RISK_PROFILES[args.profile]["enable_tranche_averaging"]
    entry_sz = broker.round_size(coin, sz / 2) if use_tranches else sz
    if use_tranches and entry_sz <= 0:
        use_tranches = False
        entry_sz = sz

    tranche2_trigger_px = None
    if use_tranches:
        # Halfway from the original entry to the original stop -- meaningfully
        # adverse, but with room left before tranche 1's own SL would fire.
        tranche2_trigger_px = plan["entry"] + TRANCHE_ADD_FRACTION * (plan["sl1"] - plan["entry"])

    tp1_sz = broker.round_size(coin, entry_sz / 2)
    tp2_sz = round(entry_sz - tp1_sz, 10)   # remainder, so the two legs never exceed entry size

    if use_tranches:
        print(f"\n  {ticker} ({coin})  {plan['direction']}  {plan['leverage']}x  "
              f"tranche1={entry_sz} @ ~${plan['entry']:,.4g}  sl1=${plan['sl1']:,.4g}  "
              f"tranche2={entry_sz} @ ${tranche2_trigger_px:,.4g} (contingent add, "
              f"cancelled if sl1 fires first)")
    else:
        print(f"\n  {ticker} ({coin})  {plan['direction']}  {plan['leverage']}x  "
              f"size={sz}  entry~${plan['entry']:,.2f}  sl1=${plan['sl1']:,.2f}  "
              f"tp1=${plan['tp1']:,.2f} ({tp1_sz})  tp2=${plan['tp2']:,.2f} ({tp2_sz})")

    status, detail = "DRY_RUN", "no order sent"
    sl_oid, tranche2_oid, tranche2_status = None, None, None
    if args.live:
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
            print(f"  -> GTC entry+SL bracket submitted — resting until filled or cancelled "
                  f"(SL already active the instant it fills).")
            send_alert(f"{ticker} ({coin}): {plan['direction']} opened, {plan['leverage']}x, "
                       f"entry~${plan['entry']:,.6g}, sl=${plan['sl1']:,.6g}")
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


def _process_momentum_ticker(plan, broker, mode, args, open_positions, resting_coins, live_mids=None):
    """
    Momentum's entry placement, adapted from 48_momentum_executor.py's
    _process_ticker(). Differs from this file's own _process_ticker() (used
    for the meanrevert strategy) in three ways: (1) resolves the coin via
    broker.resolve_native_coin() directly, not this file's resolve_coin(dl,
    ...) -- momentum's ticker is already Script 27's raw base symbol, not a
    data_loader.SYMBOLS key, so meanrevert's resolver would wrongly fail on
    any momentum-only coin outside meanrevert's tracked universe; (2) no
    tranche averaging (momentum never splits its entry); (3) row dict sets
    "strategy": "momentum" plus swing_score/day_score for manage_open_
    positions()'s per-strategy invalidation to key off later.

    MOMENTUM_LIVE_ENABLED gates whether this actually places a live order
    even when args.live is set -- see that constant's own comment for why.
    """
    ticker = plan["ticker"]
    try:
        coin = broker.resolve_native_coin(ticker)
    except KeyError:
        coin = None
    base_row = {"timestamp": datetime.now().isoformat(), "mode": mode, "ticker": ticker, "coin": coin,
                "direction": plan["direction"], "entry_price": plan["entry"], "sl1": plan["sl1"],
                "conviction": plan["conviction"], "swing_score": plan["swing_score"],
                "day_score": plan["day_score"], "strategy": "momentum", "origin": "bot_entry"}

    if coin is None:
        return {**base_row, "size": 0, "status": "SKIPPED", "detail": "no coin mapping"}
    if coin in open_positions:
        return {**base_row, "size": 0, "status": "SKIPPED", "detail": "position already open"}
    if coin in resting_coins:
        return {**base_row, "size": 0, "status": "SKIPPED", "detail": "already has a resting entry"}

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
    sz = broker.round_size(coin, shares)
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

    best_bid, best_ask = broker.get_best_bid_ask(coin)
    if is_buy and best_ask:
        tolerant_entry_px = min(tolerant_entry_px, best_ask * (1 + BOOK_PRICE_BUFFER))
    elif not is_buy and best_bid:
        tolerant_entry_px = max(tolerant_entry_px, best_bid * (1 - BOOK_PRICE_BUFFER))

    notional = sz * tolerant_entry_px
    if notional < MIN_TRADE_NOTIONAL_FLOOR:
        return {**base_row, "size": 0, "status": "SKIPPED",
                "detail": f"notional ${notional:.2f} below ${MIN_TRADE_NOTIONAL_FLOOR:.0f} floor"}
    margin = notional / leverage
    if margin < MIN_TRADE_MARGIN_FLOOR:
        return {**base_row, "size": 0, "status": "SKIPPED",
                "detail": f"margin ${margin:.2f} below ${MIN_TRADE_MARGIN_FLOOR:.0f} floor"}

    # See the matching comment in _process_ticker() -- claims this coin in
    # the shared resting_coins set the moment we commit to entering it, so
    # any ticker processed after this one in the same cycle sees it as taken.
    resting_coins.add(coin)

    print(f"\n  {ticker} ({coin})  {plan['direction']}  {leverage}x  size={sz}  "
          f"entry~${plan['entry']:,.6g}  sl1=${plan['sl1']:,.6g}  tp1=${plan['tp1']:,.6g}  "
          f"conviction={plan['conviction']:.2f} (swing={plan['swing_score']:.0f} day={plan['day_score']:.0f})"
          f"  [momentum]")

    status, detail, sl_oid = "DRY_RUN", "no order sent", None
    if args.live and MOMENTUM_LIVE_ENABLED:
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
            send_alert(f"{ticker} ({coin}) [momentum]: entry+SL bracket FAILED to place: {e}")
        else:
            status, detail = "PENDING", str(entry_resp)
            print(f"  -> GTC entry+SL bracket submitted (cancelled if unfilled after "
                  f"{MOMENTUM_STALE_ENTRY_MINUTES}min).")
            send_alert(f"{ticker} ({coin}) [momentum]: {plan['direction']} opened, {leverage}x, "
                       f"entry~${plan['entry']:,.6g}, sl=${plan['sl1']:,.6g}")
    elif args.live and not MOMENTUM_LIVE_ENABLED:
        status, detail = "DRY_RUN", "MOMENTUM_LIVE_ENABLED is False -- pipeline proving out live, not yet placing real momentum orders"

    return {**base_row, "size": sz, "leverage": leverage, "tp1": plan["tp1"],
            "status": status, "detail": detail, "sl_oid": sl_oid}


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


def run_once(broker, dl, args, mode, do_meanrevert=True, do_momentum=False):
    global _cached_plans_meanrevert, _cached_plan_by_coin_meanrevert, _cached_plan_direction_by_coin_meanrevert
    global _cached_plan_by_coin_momentum, _cached_plan_direction_by_coin_momentum
    _r17.refresh_signal_weights()   # pick up any predictions Script 29 has graded since this process started
    print("=" * 70)
    print(f"  SCRIPT 30 — LIVE ORDER EXECUTION  [{mode}]")
    print(f"  {datetime.now():%Y-%m-%d %H:%M}")
    if args.live:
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
    resting_coins = {o.get("coin") for o in open_orders}
    print(f"\n  Account equity: ${equity:,.2f}")
    print(f"  Open positions on Hyperliquid: {list(open_positions.keys()) or 'none'}")
    print(f"  Resting entry brackets: {list(resting_coins) or 'none'}")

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
    log_df, newly_closed = reconcile_live_orders(broker)
    for t in newly_closed:
        print(f"  {t['ticker']} ({t['coin']}) closed — exit~${t['exit_px']:,.2f}  pnl=${t['pnl']:+,.2f}")
    closed = log_df[(log_df["mode"] == "LIVE") & log_df["closed"]] if not log_df.empty else log_df
    if len(closed):
        wins = (closed["realized_pnl"].astype(float) > 0)
        print(f"  Live track record (combined): {wins.mean():.1%} win rate  "
              f"({int(wins.sum())}/{len(closed)} closed trades)  "
              f"total pnl=${closed['realized_pnl'].astype(float).sum():+,.2f}")
        # Split by origin (2026-07-23) -- a blended figure hides how the
        # AUTOMATED decision-making is actually doing whenever a manually-
        # opened ("adopted") position's own P&L gets folded in -- a single
        # good manual trade can make the bot's own record look better (or
        # worse) than it really is. bot_entry = the bot's own signal chose
        # to open this; adopted = you opened it yourself (or another
        # process did) and the bot only ever protected/managed it.
        origin = closed["origin"].fillna("bot_entry") if "origin" in closed.columns else pd.Series("bot_entry", index=closed.index)
        for label, mask_val in [("automated", "bot_entry"), ("manual", "adopted")]:
            subset = closed[origin == mask_val]
            if len(subset):
                sub_wins = (subset["realized_pnl"].astype(float) > 0)
                print(f"    {label}: {sub_wins.mean():.1%} win rate  "
                      f"({int(sub_wins.sum())}/{len(subset)} closed trades)  "
                      f"total pnl=${subset['realized_pnl'].astype(float).sum():+,.2f}")
    else:
        print("  No closed live trades yet.")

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

    # Plans are generated unconditionally, even if the gates further down
    # are about to block NEW entries this cycle -- manage_open_positions()
    # (profit ratchet, signal-invalidation close) needs this cycle's fresh
    # signal regardless of whether opening new exposure is currently allowed.
    profile_preset = RISK_PROFILES[args.profile]

    if do_meanrevert:
        assets_data = load_all_assets(period_days=LOOKBACK_DAYS)
        load_all_funding(symbols={t: (dl.SYMBOLS.get(t) or dl.COMMON_SYMBOLS.get(t))
                                   for t in assets_data if (dl.SYMBOLS.get(t) or dl.COMMON_SYMBOLS.get(t))})

        # None values mean "use 17_trade_planner.py's own module constants" --
        # only pass an override through when this profile actually sets one, so
        # "main"/"testnet" call generate_plan() exactly as before this feature.
        plan_kwargs = {k: v for k, v in {
            "max_risk_pct": profile_preset["max_risk_pct"],
            "max_leverage": profile_preset["max_leverage"],
            "max_position_pct": profile_preset["max_position_pct"],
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
                            if alt_df is not None and len(alt_df) >= 60:
                                quantile_returns_override = alt_df["log_return"].dropna()
                except Exception:
                    quantile_returns_override = None

            skip_walkforward = False
            try:
                symbol = dl.SYMBOLS.get(ticker) or dl.COMMON_SYMBOLS.get(ticker)
                ml_cached = (not ML_TIMEFRAME_PEEK_AVAILABLE) or (symbol and is_ml_timeframe_cached(symbol))
                model_cached = (not BEST_MODEL_PEEK_AVAILABLE) or is_best_model_cached(ticker)
                controller_cached = (not BEST_CONTROLLER_PEEK_AVAILABLE) or is_best_controller_cached(ticker)
                needs_cold_sweep = not (ml_cached and model_cached and controller_cached)
                if needs_cold_sweep:
                    with budget_lock:
                        if walkforward_sweeps_this_cycle < WALKFORWARD_SWEEP_BUDGET_PER_CYCLE:
                            walkforward_sweeps_this_cycle += 1
                        else:
                            skip_walkforward = True
            except Exception:
                pass   # can't tell if it's cached -- don't block a plan over a peek failure

            with (_skip_uncached_walkforward_selection() if skip_walkforward else nullcontext()):
                return generate_plan(ticker, df, capital=equity,
                                      quantile_returns_override=quantile_returns_override,
                                      **plan_kwargs)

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
        momentum_plans = generate_momentum_signals()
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
    elif args.enable_momentum:
        # Off-tick for momentum -- reuse its last scan the same way meanrevert
        # reuses its own cache on momentum-only ticks.
        plan_by_coin_momentum = _cached_plan_by_coin_momentum
        plan_direction_by_coin_momentum = _cached_plan_direction_by_coin_momentum
    else:
        # Momentum disabled entirely for this run -- empty dicts mean every
        # momentum-branch lookup below naturally no-ops, and behavior is
        # byte-for-byte what this file did before the merge.
        plan_by_coin_momentum = {}
        plan_direction_by_coin_momentum = {}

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

    print("\n  Checking for untracked open positions (adopting/protecting anything opened or "
          "resized outside this bot)...")
    adopted = adopt_unprotected_positions(broker, plan_by_coin, plan_by_coin_momentum,
                                           open_positions, open_orders, live=args.live,
                                           profile=args.profile)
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
        {"meanrevert": (profile_preset["profit_ratchet_trigger_roe"], profile_preset["profit_ratchet_lock_fraction"],
                        PROFIT_RATCHET_MIN_STEP_PCT),
         "momentum": (MOMENTUM_RATCHET_TRIGGER_ROE, MOMENTUM_RATCHET_LOCK_FRACTION, MOMENTUM_RATCHET_MIN_STEP_PCT)},
        open_positions, open_orders,
        skip_invalidation_coins={a["coin"] for a in adopted}, live=args.live)
    if invalidated:
        # Positions/orders changed underneath the earlier snapshot -- refetch
        # so everything below (utilization %, duplicate-entry skip) reflects
        # what's actually open now, not what was open at the top of this cycle.
        open_positions = broker.get_open_positions()
        try:
            open_orders = broker.get_open_orders()
        except Exception:
            open_orders = []
        resting_coins = {o.get("coin") for o in open_orders}
        equity = broker.get_equity()

    if equity <= MIN_EQUITY_FLOOR:
        print(f"\n  !! TRADING HALTED — equity ${equity:,.2f} is at or below the "
              f"${MIN_EQUITY_FLOOR:,.0f} drawdown floor. No new entries will be placed. "
              f"Existing positions are still actively managed (profit ratchet, "
              f"signal-invalidation close, above) -- only opening NEW exposure is blocked. "
              f"Raise MIN_EQUITY_FLOOR in 30_live_executor.py (or add capital) to resume.")
        return

    ostate = _load_overall_state()
    overall_peak_equity = ostate.get("peak_equity")
    if overall_peak_equity is None or equity > overall_peak_equity:
        overall_peak_equity = equity
    ostate["peak_equity"] = overall_peak_equity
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

    def _over_utilization_ceiling(plan):
        try:
            est_margin = abs(plan["shares"]) * plan["entry"] / plan["leverage"]
        except (KeyError, TypeError, ZeroDivisionError):
            return False   # can't estimate -- don't block on incomplete data, _process_ticker's own checks still apply
        projected_pct = (running_margin_used + est_margin) / equity * 100 if equity > 0 else 0.0
        return projected_pct >= utilization_ceiling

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

        avg_notional_if_spread = (equity / len(trades)) if trades else equity
        if (avg_notional_if_spread < MIN_TRADE_NOTIONAL_FLOOR * LOW_CAPITAL_SAFETY_MULTIPLE
                and len(trades) > MAX_CONCURRENT_NEW_ENTRIES):
            trades = sorted(trades, key=lambda x: -x["conviction"])[:MAX_CONCURRENT_NEW_ENTRIES]
            print(f"\n  Capital-constrained (${equity:,.2f} spread across the original signal "
                  f"count would average ~${avg_notional_if_spread:,.2f} each): concentrating into "
                  f"the top {MAX_CONCURRENT_NEW_ENTRIES} signal(s) by conviction "
                  f"({', '.join(t['ticker'] for t in trades)}) instead of diluting across every "
                  f"actionable signal until most fall under the ${MIN_TRADE_NOTIONAL_FLOOR:.0f} worth-doing floor.")

        if not trades:
            print("\n  No actionable meanrevert trades this run.")
        else:
            print(f"\n  {len(trades)} actionable meanrevert plan(s):")
            for plan in sorted(trades, key=lambda x: -x["conviction"]):
                ticker = plan["ticker"]
                if _over_utilization_ceiling(plan):
                    print(f"  {ticker}: would push portfolio utilization at/above the "
                          f"{utilization_ceiling:.0f}% ceiling (already committed this cycle) — skipping.")
                    log_rows.append({"timestamp": datetime.now().isoformat(), "mode": mode, "ticker": ticker,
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
                    log_rows.append(row)
                    if row.get("status") in ("PENDING", "DRY_RUN"):
                        running_margin_used += abs(plan["shares"]) * plan["entry"] / plan["leverage"]
                except Exception as e:
                    # A single ticker's failure (bad coin mapping, unexpected API
                    # shape, etc.) must never take down every other actionable
                    # trade in the run -- log it and move on to the next ticker.
                    print(f"  {ticker}: unexpected ERROR, skipping this ticker only — {e}")
                    log_rows.append({"timestamp": datetime.now().isoformat(), "mode": mode, "ticker": ticker,
                                      "coin": None, "direction": plan.get("direction"), "leverage": plan.get("leverage"),
                                      "entry_price": plan.get("entry"), "size": 0, "sl1": plan.get("sl1"),
                                      "tp1": plan.get("tp1"), "tp2": plan.get("tp2"), "strategy": "meanrevert",
                                      "status": "ERROR", "detail": f"unexpected error: {e}"})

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

    if trades or momentum_actionable:
        # assets_data is {} (not None) on a momentum-only cycle (meanrevert's
        # own load_all_assets() didn't run this tick, see do_meanrevert's
        # plan-generation branch above) -- pass None explicitly rather than
        # an empty dict so apply_portfolio_risk_adjustments' own `assets_data
        # is not None` check correctly skips ONLY the correlation/copula step
        # (no return history available to correlate against anyway) while
        # still applying its gross-exposure cap to momentum_actionable alone.
        apply_portfolio_risk_adjustments(trades + momentum_actionable, assets_data if assets_data else None)

    if args.enable_momentum and do_momentum:
        # Momentum's own relative peak-equity drawdown gate -- ADDITIONAL to
        # (not instead of) the shared MIN_EQUITY_FLOOR/margin-utilization
        # gates above, which already guard both strategies since a return
        # from either one exits this whole function. Ported unchanged from
        # 48_momentum_executor.py's run_once().
        mstate = _load_momentum_state()
        peak_equity = mstate.get("peak_equity")
        if peak_equity is None or equity > peak_equity:
            peak_equity = equity
        mstate["peak_equity"] = peak_equity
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
            momentum_trades = sorted((pl for pl in plan_by_coin_momentum.values() if pl["direction"] != "NO TRADE"),
                                      key=lambda x: -x["conviction"])
            if not momentum_trades:
                print("\n  No actionable momentum trades this cycle.")
            else:
                print(f"\n  {len(momentum_trades)} actionable momentum plan(s):")
                for plan in momentum_trades:
                    ticker = plan["ticker"]
                    if _over_utilization_ceiling(plan):
                        print(f"  {ticker} [momentum]: would push portfolio utilization at/above "
                              f"the {utilization_ceiling:.0f}% ceiling (already committed this "
                              f"cycle) — skipping.")
                        log_rows.append({"timestamp": datetime.now().isoformat(), "mode": mode, "ticker": ticker,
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
                        log_rows.append(row)
                        if row.get("status") in ("PENDING", "DRY_RUN"):
                            running_margin_used += abs(plan["shares"]) * plan["entry"] / plan["leverage"]
                    except Exception as e:
                        print(f"  {ticker}: unexpected ERROR, skipping this ticker only — {e}")
                        log_rows.append({"timestamp": datetime.now().isoformat(), "mode": mode, "ticker": ticker,
                                          "coin": None, "direction": plan.get("direction"), "size": 0,
                                          "strategy": "momentum",
                                          "status": "ERROR", "detail": f"unexpected error: {e}"})

    if not log_rows:
        print("\n  No actionable trades this run.")
        return

    _append_log(log_rows)
    print(f"\n  Logged {len(log_rows)} row(s) to {LOG_PATH}")
    print("\nLive executor run complete.")


def main():
    p = argparse.ArgumentParser(description="Script 30 — Live Order Execution (Hyperliquid)")
    p.add_argument("--live", action="store_true",
                    help="Actually place orders. Without this flag, runs are "
                         "dry-run only — no orders are sent.")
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
                         "same risk preset as main, for testing without real money. Each profile "
                         "logs to its own file, never mixed with another's.")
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
    args = p.parse_args()
    mode = "LIVE" if args.live else "DRY_RUN"

    global LOG_PATH, MOMENTUM_STATE_PATH, OVERALL_STATE_PATH
    if args.profile != "main":
        LOG_PATH = os.path.join(SUITE_DIR, f"{args.profile}_orders_log.csv")
        MOMENTUM_STATE_PATH = os.path.join(SUITE_DIR, f"{args.profile}_momentum_gate_state.json")
        OVERALL_STATE_PATH = os.path.join(SUITE_DIR, f"{args.profile}_overall_gate_state.json")

    from hyperliquid_broker import HyperliquidBroker
    broker = HyperliquidBroker(profile=args.profile)
    import data_loader as dl

    if not args.loop:
        # do_momentum=True on a single run too -- --enable-momentum without
        # --loop should still scan momentum once, same as meanrevert does.
        run_once(broker, dl, args, mode, do_meanrevert=True, do_momentum=args.enable_momentum)
        return

    if not args.enable_momentum:
        # Unchanged from before this flag existed -- single cadence, single sleep.
        print(f"[30] Continuous mode — checking every {args.interval} minute(s). Ctrl+C to stop.\n")
        while True:
            try:
                run_once(broker, dl, args, mode, do_meanrevert=True, do_momentum=False)
            except Exception:
                print(f"\n[30] Iteration failed, will retry next cycle:\n{traceback.format_exc()}")
            next_run = datetime.now().timestamp() + args.interval * 60
            print(f"\n[30] Sleeping {args.interval} min — next check at "
                  f"{datetime.fromtimestamp(next_run):%Y-%m-%d %H:%M}")
            try:
                time.sleep(args.interval * 60)
            except KeyboardInterrupt:
                print("\n[30] Stopped.")
                break
        return

    # --enable-momentum: two independent cadences in one loop. Sleep in short
    # ticks (never longer than either interval) instead of one long sleep, so
    # whichever "due" timestamp arrives first can fire without waiting on the
    # other's full interval.
    print(f"[30] Continuous mode — meanrevert every {args.interval} min, momentum every "
          f"{args.momentum_interval} min. Ctrl+C to stop.\n")
    next_mr_due = datetime.now().timestamp()
    next_mom_due = datetime.now().timestamp()
    while True:
        now = datetime.now().timestamp()
        do_meanrevert = now >= next_mr_due
        do_momentum = now >= next_mom_due
        try:
            run_once(broker, dl, args, mode, do_meanrevert=do_meanrevert, do_momentum=do_momentum)
        except Exception:
            print(f"\n[30] Iteration failed, will retry next cycle:\n{traceback.format_exc()}")
        if do_meanrevert:
            next_mr_due = datetime.now().timestamp() + args.interval * 60
        if do_momentum:
            next_mom_due = datetime.now().timestamp() + args.momentum_interval * 60
        sleep_for = max(1.0, min(next_mr_due, next_mom_due) - datetime.now().timestamp())
        print(f"\n[30] Sleeping ~{sleep_for/60:.1f} min — next meanrevert check at "
              f"{datetime.fromtimestamp(next_mr_due):%H:%M}, next momentum check at "
              f"{datetime.fromtimestamp(next_mom_due):%H:%M}")
        try:
            time.sleep(sleep_for)
        except KeyboardInterrupt:
            print("\n[30] Stopped.")
            break


if __name__ == "__main__":
    main()
