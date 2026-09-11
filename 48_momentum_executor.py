"""
================================================================
Script 48 — Momentum/Exhaustion Live Executor (fast day-trade tier)
================================================================
Turns Script 27's momentum screener into real orders on Hyperliquid, on
its own wallet ("momentum" profile, config.momentum.json), completely
separate from the daily-bar main/aggressive/conservative bots (Script 30)
and from Scout (new_listing_sniper.py) -- three independent processes
should never race on one account.

Signal: DUAL-TIMEFRAME confirmation, not a single scan.
  - "swing" (4h bars, Script 27's PROFILES["swing"]) supplies the BIGGER
    PICTURE -- is there a real multi-day setup here at all, or is this
    just 15m noise?
  - "day" (15m bars, PROFILES["day"]) supplies ENTRY TIMING -- is that
    bigger-picture setup actively firing RIGHT NOW?
  A coin is only actionable if it clears EXPLOSION_SCORE_MIN (LONG) or
  EXHAUSTION_SCORE_MIN (SHORT) on BOTH timeframes at once. Either alone is
  too noisy: swing-only misses the entry window (the setup could take
  days to actually trigger), day-only is mostly false starts (a 15m spike
  with no larger structure behind it fades as fast as it formed).

Execution reuses Hyperliquid's ATOMIC entry+SL grouping the exact same
way 30_live_executor.py's bracket_entry() does, INCLUDING today's fix for
its sl_oid-capture bug (the grouped "normalTpsl" response only echoes the
entry leg -- see that file's _process_ticker() for the full incident
writeup). A single TP leg is attached once filled -- but that TP is
deliberately a wide BACKSTOP, not the intended exit; see
compute_squeeze_trade_levels() and manage_trailing_stops() below for why.

SL/TP sizing does NOT reuse Script 27's own compute_trade_levels() (1.5x/
up-to-3x cv) -- that's calibrated for the screener's generic display
table, and live trading against it produced exactly the failure mode a
crypto squeeze is famous for: a real squeeze doesn't move in a straight
line to a fixed target, it goes 10%, retraces hard, goes 30%, retraces,
goes 40%, etc (same in reverse for an exhaustion/dump). A tight SL gets
shaken out on the first normal retracement; a tight TP caps the win right
as the move is only getting started -- both observed happening live the
first day this ran. compute_squeeze_trade_levels() widens both; the SL to
survive normal intra-squeeze whipsaws, the TP into a wide backstop that
should rarely be the actual exit. manage_trailing_stops() is what's
actually meant to ride a staged move: once a position is far enough in
profit, its SL trails behind the peak instead of sitting at a fixed
level, so it keeps participating as the move extends and only exits once
it genuinely reverses.

Deliberately still an MVP otherwise, not a port of every safety layer
30_live_executor.py has grown: no tranche-averaging, no self-healing
adoption of untracked positions, no Telegram alerting yet. Those made
sense once the daily strategy had months of live behavior to learn from
-- porting all of them onto a BRAND NEW strategy before its first live
day would be solving problems it hasn't actually had yet. The trailing
ratchet is the one exception, added on day one instead of waiting,
because the fixed-TP failure mode was severe enough (capping the exact
kind of move this strategy exists to catch) not to wait on.

Default mode is DRY RUN, same contract as Script 30: fetches real
equity/positions, builds today's dual-timeframe plan, prints exactly what
it would send, logs it -- sends nothing without --live.

Usage:
    python 48_momentum_executor.py                  # dry run, once
    python 48_momentum_executor.py --live            # PLACES REAL ORDERS, once
    python 48_momentum_executor.py --live --loop     # PLACES REAL ORDERS, forever
    python 48_momentum_executor.py --live --loop                 # every 3 min (default)
    python 48_momentum_executor.py --live --loop --interval 10   # override the interval
================================================================
"""

import argparse
import os
import time
import traceback
from datetime import datetime
from importlib import import_module as _im
import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings("ignore")

from data_loader import fetch_intraday, fetch_ohlcv
import seasonal_bias
import daily_structure
import macro_events

_r27 = _im("27_momentum_screener")
_r17 = _im("17_trade_planner")
calc_position_size = _r17.calc_position_size
_r15 = _im("15_regime_detection")
detect_regime = _r15.detect_regime

# Telegram alerting (2026-07-21) -- reuses 30_live_executor.py's send_alert()
# and shared alerts_config.json rather than duplicating the Telegram-post
# logic here; that function is already best-effort/never-raises and a
# fully supported silent no-op with no config file present, so importing
# it carries no new failure mode this executor didn't already have. Was
# the one deliberately-deferred MVP gap this script's own module docstring
# called out ("no Telegram alerting yet") -- closing it now that this
# strategy has had real live cycles to confirm what's actually worth
# paging a human for.
_r30 = _im("30_live_executor")
send_alert = _r30.send_alert

# ============================================================
# Risk parameters -- deliberately its own tier, not reusing
# 30_live_executor.py's RISK_PROFILES: this strategy trades far more
# often on far tighter stops than the daily system, so per-trade risk
# needs to be smaller for the same account-level risk budget, and
# leverage is conviction-scaled directly (no regime detection at this
# layer -- Script 27's scores already ARE the regime read: an EXPLOSIVE
# score IS "trending", an EXHAUSTION score IS "topping/mean-reverting").
# ============================================================
EXPLOSION_SCORE_MIN  = 65.0   # 0-100 scale from Script 27 -- must clear this on
EXHAUSTION_SCORE_MIN = 65.0   # BOTH swing and day timeframes to be actionable (see
                                # module docstring for why single-timeframe isn't enough).
                                # 2026-08-05: briefly raised to 72.0 after LIT/AVAX/DOT/
                                # HYPE, then reverted the SAME day after a dry-run backtest
                                # against real graded trades (60_momentum_accuracy_check.py)
                                # showed it was miscalibrated -- day_score's own real
                                # distribution rarely reaches 72 (median 68, 75th pctile
                                # 70.3 across 75 real entries) regardless of outcome, so a
                                # shared 72.0 floor would have blocked 89% of everything on
                                # day_score alone, including CASHCAT (day_score 66.0, the
                                # single BEST trade at +$16.13) right alongside HYPE
                                # (day_score 66.3, the loser) -- no threshold in this data
                                # separates them. n=5 graded trades is too small to
                                # calibrate a real floor from (same "too small to trust"
                                # bar Script 60 already uses); revisit once there's more
                                # graded history. See MOMENTUM_SIGNAL_PERSISTENCE_SCANS
                                # below, kept, for the persistence half of that fix.
MOMENTUM_SIGNAL_PERSISTENCE_SCANS = 3   # 2026-08-05, same fix as above: a coin's signal
                                # must appear with the SAME direction on this many
                                # CONSECUTIVE scans before a NEW entry is taken (existing
                                # open positions are unaffected -- see
                                # _filter_by_signal_persistence()). One single-scan score
                                # crossing the floor above isn't enough on its own anymore;
                                # it has to still be there for 2 MORE cycles after (~9min
                                # at the default 3min --interval, was 2/~6min). Only gates
                                # NEW entries, not existing position management, so this
                                # doesn't slow down protecting/exiting what's already open
                                # -- costs some speed on genuinely fast setups (this
                                # strategy's whole premise), which is the deliberate
                                # trade-off the user chose over letting flip-floppy single-
                                # scan signals keep firing.
MARKET_REGIME_TICKER = "BTC/USDC:USDC"   # single market-wide proxy, not per-coin --
                                # per-coin daily regime detection (60+ bar HMM fit) for
                                # all ~34 scanned coins every 3min cycle would blow well
                                # past this file's own "~12-15s scan, 3min leaves plenty
                                # of headroom" budget. BTC as the market proxy is the
                                # same assumption 21_optimal_control.py's own trend/regime
                                # reads lean on elsewhere in this suite.
MARKET_REGIME_CACHE_TTL_HOURS = 1.0   # regime is a slower-moving read than momentum
                                # scores -- no need to refit the HMM every scan cycle.
MARKET_REGIME_STATE_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "momentum_market_regime_state.json")
                                # 2026-08-06, explicit user request ("why not add regime
                                # detection"). Earlier comment above (see MAX_RISK_PCT's
                                # neighbor) argued regime detection was redundant for LEVERAGE
                                # sizing specifically, since Script 27's own score already
                                # reads as a per-coin regime -- that reasoning still holds for
                                # sizing. This is a DIFFERENT use: a market-wide (not per-coin)
                                # regime as an entry-timing filter. An EXPLOSIVE/breakout LONG
                                # is much more likely to be a false breakout that reverts
                                # during a Mean-Revert regime -- exactly the FARTCOIN/XPL/LIT
                                # pattern (all LONG explosive entries that reverted). See
                                # get_market_regime()/generate_momentum_signals() below.
                                # Deliberately NOT remapped per --profile in main() (unlike
                                # LOG_PATH/STATE_PATH/SIGNAL_STREAK_STATE_PATH) -- BTC's
                                # market regime is the same real read no matter which
                                # profile asks, so every profile shares one cache instead
                                # of each re-fitting its own redundant copy.

OI_HISTORY_STATE_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "momentum_oi_history_state.json")
                                # Also deliberately NOT remapped per --profile, same reason
                                # as MARKET_REGIME_STATE_PATH -- a coin's real OI doesn't
                                # depend on which profile is watching it, so every profile
                                # contributes to and benefits from one shared history
                                # instead of each building its own slower-to-fill copy.
OI_TREND_LOOKBACK_HOURS = 4.0   # matches swing's own 4h timeframe horizon
OI_TREND_MIN_HISTORY_HOURS = 2.0   # don't trust an OI trend read until there's at
                                # least this much real history behind it -- same
                                # "don't guess with insufficient data" discipline as
                                # everything else in this suite
OI_FALLING_VETO_PCT = -0.03   # 2026-08-06, explicit user request ("use the OI trend").
                                # oi_usd was computed by Script 27 every scan and never
                                # used anywhere. Price rising while OI FALLS is the classic
                                # short-covering/squeeze signature, not new money -- a much
                                # less durable move than price rising WITH OI. Vetoes a new
                                # EXPLOSIVE/LONG entry if OI has fallen at least 3% over the
                                # lookback window. Deliberately NOT applied to EXHAUSTION/
                                # SHORT entries yet -- a clean OI-divergence read for topping
                                # calls needs more care than a flat rising/falling threshold,
                                # left for a later pass once this side has real data behind it.
MAX_EXHAUSTION_FOR_LONG_ENTRY = 50.0   # 2026-08-14, real incidents same day: ACE bought
                                # LONG at $0.27-0.315 after it had ALREADY spiked ~106%
                                # intraday ($0.122->$0.252), immediately gave most of it
                                # back to $0.199; AVAX bought LONG live mid-explosion,
                                # same "catching the top" pattern. Root cause: explosion_
                                # score (vol_surge/accel/squeeze/funding) has NO extension
                                # penalty -- a coin can be both genuinely exploding AND
                                # already overbought/overextended (Script 27's OWN
                                # exhaustion_score -- z_ext/RSI/decel/crowded-funding --
                                # already measures exactly this, just was never cross-
                                # checked against explosion_score before entry). Vetoes a
                                # new EXPLOSIVE/LONG entry if the DAY timeframe (entry/SL/
                                # TP are priced off DAY, same convention as the trend veto
                                # above) is ALSO already reading at/above this on
                                # exhaustion_score -- "still early in the move" and
                                # "already ripe for reversal" shouldn't both be true at
                                # once. 50.0 (the midpoint) is a provisional starting point,
                                # not walk-forward calibrated yet -- revisit with
                                # 60_momentum_accuracy_check.py once there's graded history
                                # under this veto specifically.
DAILY_LEVEL_PROXIMITY_PCT = daily_structure.DEFAULT_PROXIMITY_PCT   # 2.5% -- see
                                # daily_structure.py module docstring (2026-08-19). This
                                # function only ever looked at 4h/15m bars, no concept of
                                # where price sits on the actual daily chart -- happy to fire
                                # a fresh LONG right into overhead daily resistance or a fresh
                                # SHORT right into underlying daily support (backwards, and
                                # exactly the setup a squeeze off that level runs over -- SOL/
                                # XRP/UNI/ETH 2026-08-19, on the "main"/"aggressive" twin of
                                # this function in 30_live_executor.py). How close price has
                                # to be to an as-yet-uncleared daily level before it's vetoed.
CHASE_RSI_MAX = 90.0   # 2026-08-21, real incident: ETH swing RSI hit 97.5 then 98.8 while
                        # the account tried to time entries off single scans of it. See
                        # 30_live_executor.py's MOMENTUM_CHASE_RSI_MAX (identical, that file's
                        # own copy) for the full rationale -- explosion_score/exhaustion_score
                        # are weighted composites (RSI is only a 0.20-weight factor in
                        # exhaustion_score, zero weight in explosion_score), so a single
                        # extreme RSI reading can get diluted past the point where it should
                        # still block something. Standalone hard veto, independent of both
                        # composite scores.
CHASE_RSI_MIN = 10.0   # mirror, for EXHAUSTION/SHORT chasing an already-oversold dump.
STRUCTURE_FADE_RSI_OVERSOLD = 40.0     # 2026-08-19, explicit user request ("open shorts
STRUCTURE_FADE_RSI_OVERBOUGHT = 60.0   # and longs at support and resistance") -- the mirror
                                # image of the vetoes above: instead of just refusing to
                                # fight a daily level, actively trade it. LONG needs day RSI
                                # at/below OVERSOLD (some real pullback into support, not a
                                # fleeting wick through it mid-uptrend); SHORT needs day RSI
                                # at/above OVERBOUGHT. Combined with the same near_support/
                                # near_resistance + trend-not-opposing checks already computed
                                # for the vetoes -- see the block below. UNVALIDATED (brand new,
                                # zero graded trade history) -- conviction is deliberately capped
                                # low (see STRUCTURE_FADE_CONVICTION_BASE) until
                                # 60_momentum_accuracy_check.py has real closed trades tagged
                                # signal_type=="structure_fade" to grade.
STRUCTURE_FADE_CONVICTION_BASE = 0.55   # + up to +0.15 for a level tested 3+ times (see
                                # daily_structure.py's `touches`) -- caps out at 0.70, below
                                # EXPLOSION/EXHAUSTION's typical 0.65-0.85 range on purpose:
                                # this signal has no track record yet, so leverage/sizing
                                # (conviction-scaled, see calc_leverage below) should stay
                                # conservative until it does.
STRUCTURE_FADE_LEVEL_SL_BUFFER_PCT = 0.005   # SL sits 0.5% beyond the level itself, not
                                # just a vol multiple off entry -- see the SL-placement
                                # comment where this is used. Without it, a structure-fade
                                # trade's stop can sit INSIDE the level it's betting will
                                # hold and get stopped by ordinary noise before the level is
                                # ever actually tested.
MAX_RISK_PCT      = 0.045   # 4.5% of equity risked per trade. Started at 2% (half of
                             # Script 17's 4% default, since this strategy takes more
                             # concurrent/sequential trades than the daily system) but
                             # raised after live testing on a ~$53 account: at 2%, risk-
                             # budgeted size on typical stop distances landed under
                             # Hyperliquid's own $25 minimum notional and every signal
                             # got skipped as "too small" regardless of quality. Revisit
                             # downward once this wallet is funded well past the point
                             # where the $25 floor stops being the binding constraint.
MIN_LEVERAGE      = 2.0
MAX_LEVERAGE      = 3.5    # was 8.0 -- margin = notional/leverage, so on a small account
                             # HIGH leverage makes the $10 margin floor MORE binding for the
                             # SAME notional, not less. At 70% MAX_POSITION_PCT and worst-case
                             # conviction=1.0 (leverage=MAX_LEVERAGE), notional=capital*0.70,
                             # margin=notional/MAX_LEVERAGE must clear $10 -- solved for
                             # MAX_LEVERAGE <= notional/10, i.e. <=3.71 at ~$53 equity. 3.5
                             # leaves a small buffer. Revisit upward once equity is large
                             # enough that margin stops being the binding floor at 8x.
MAX_POSITION_PCT  = 70.0   # was 40.0 -- THIS, not MAX_RISK_PCT, turned out to be the
                             # actual binding constraint on a small account: calc_position_
                             # size() caps notional at min(risk-based size, leverage*100,
                             # MAX_POSITION_PCT) * capital, and 40% of equity was landing
                             # under the $25 exchange minimum regardless of risk_pct (raising
                             # MAX_RISK_PCT from 2% to 4.5% earlier had ZERO effect on
                             # resulting notional -- confirmed empirically, same ~$21 both
                             # times -- because this cap, not risk_pct, was what bound).

# Volatility-adaptive leverage scaling (2026-07-21) -- this strategy's
# leverage formula (see _process_ticker()) previously scaled ONLY with
# score-derived conviction, with no volatility-adaptivity at all, unlike
# 17_trade_planner.py::calc_leverage()'s own vol_scale for the meanrevert
# strategy. Same idea, calibrated to momentum's own cv distribution
# instead of borrowing meanrevert's annualized-vol constant (cv here is a
# per-15m-bar realized-return std, not an annualized daily figure -- not
# directly comparable, needs its own reference). Deliberately NOT a
# hardcoded reference level: the cross-sectional MEDIAN cv across
# whatever's actually in this cycle's scan universe is used instead (see
# generate_momentum_signals()), so this doesn't go stale as market-wide
# volatility regimes shift over months the way a fixed constant would.
# Floor matches calc_leverage()'s own 0.15 for consistency across the
# suite's risk philosophy -- never cut below 15% of baseline regardless
# of how extreme a specific coin's volatility gets.
MOMENTUM_VOL_SCALE_FLOOR = 0.15
                             # 70% concentrates more of a small account into each trade than
                             # is comfortable at larger balances -- revisit downward once
                             # this wallet's equity makes 40% alone clear $25 notional again.
MIN_TRADE_NOTIONAL_FLOOR = 25.0   # same reasoning as Script 30's floor of the same name
MIN_TRADE_MARGIN_FLOOR   = 10.0

# No-short-on-insufficient-history guard (2026-07-24) -- confirmed causing a
# real live loss: CASHCAT (a listing with almost no daily-bar history) has
# enough INTRADAY (15m/4h) bars to clear this screener's own feature-window
# requirements, and got SHORTED as an "exhaustion/topping" candidate purely
# off a handful of hours of intraday data -- RSI/exhaustion scoring assumes
# a real price history to be topping OUT of, which a brand-new listing
# doesn't have. Explicit user decision: never short an insufficient-history
# listing; a LONG is still allowed (new listings are exactly where genuine
# explosive moves happen) but sized down for caution, not full conviction.
MOMENTUM_MIN_HISTORY_DAYS = 14
MOMENTUM_NEW_LISTING_SIZE_SCALE = 0.3


def _has_sufficient_history(name: str) -> bool:
    """Daily-bar history check via data_loader's own cached fetch --
    deliberately separate from the screener's intraday bar-count
    requirement, which a brand-new listing can already clear."""
    try:
        df = fetch_ohlcv(f"{name}/USDC:USDC", period_days=MOMENTUM_MIN_HISTORY_DAYS + 5)
        return df is not None and len(df) >= MOMENTUM_MIN_HISTORY_DAYS
    except Exception:
        return True   # fetch failure -- don't block on an unrelated error

# ---- Squeeze-aware SL/TP + trailing ratchet (see module docstring for the
# live-observed failure mode this replaces: fixed tight levels getting shaken
# out or capped early during a staged 10% -> 30% -> 40% squeeze/dump). ----
SQUEEZE_SL_HOLD_BARS = 32    # ~8h at the 15m timeframe cv is computed on -- 2026-07-30,
                             # mirrors 30_live_executor.py's identical constant/fix (see
                             # that file's own comment for the full derivation): real
                             # closed momentum trades held 7.7-14.8h (31-59 bars), not one
                             # bar, so cv (single-bar return std) needs sqrt(this)-scaling
                             # to a multi-bar magnitude before SQUEEZE_SL_MULT applies --
                             # otherwise ordinary multi-bar drift over an hours-long hold
                             # blows through a stop sized for one bar's typical range.
SQUEEZE_SL_MULT = 1.75   # was 4.5 (flat, single-bar-cv-based) -- widened AND re-based
                             # 2026-07-30, kept in sync with 30_live_executor.py's identical
                             # fix (4/5 real closed momentum trades there stopped out at
                             # 1.8%-2.4% ROE, noise-level for an hours-long hold). Smaller
                             # number than 4.5 but multiplies a sqrt(32)=5.66x-larger
                             # multi-bar cv, netting a WIDER stop overall. Was 3.0 -> 4.5 on
                             # 2026-07-23 for extra margin on top of the signal-invalidation
                             # fix (that was the actual root cause of the 2026-07-22
                             # whipsaw incident -- momentum positions were being
                             # force-closed by a noisy rescan signal, not by genuinely tight
                             # stops), as additional headroom rather than a fix in itself.
                             # Originally 1.5x cv (Script 27's own default) -> 3.0x -> 4.5x
                             # -> now re-based onto multi-bar cv instead of another flat
                             # bump. cv is 15m-bar close-to-close std, which already
                             # understates true intrabar range.
SQUEEZE_TP_MULT = 30.0   # was 10.0 -- measured against real fills, 10x cv triggered
                             # around ~4.4% ROE on a typical setup (cv~0.0015, 3x
                             # leverage), BELOW RATCHET_TRIGGER_ROE (12%) -- meaning the
                             # "backstop" was routinely closing trades before the ratchet
                             # ever got a chance to activate, capping exactly the kind of
                             # staged 20% -> 100% move this bot exists to ride. 30x cv
                             # pushes the typical trigger comfortably past the ratchet's
                             # own threshold so it activates first in the normal case.
                             # manage_trailing_stops() also explicitly CANCELS this order
                             # the moment the ratchet activates (see RATCHET_TRIGGER_ROE)
                             # -- from that point on, only the trailing SL can close the
                             # trade, so it can keep extending indefinitely instead of
                             # capping at any fixed distance. This is now purely a
                             # worst-case net for if the ratchet never gets a chance to
                             # run at all (e.g. --loop isn't running during a fast move).
RATCHET_TRIGGER_ROE = 0.12   # lower than 30_live_executor.py's 15% -- this strategy
                             # exists to catch fast-developing moves, so start
                             # protecting profit sooner given how much faster the
                             # underlying price action is than the daily system's.
RATCHET_LOCK_FRACTION = 0.40   # looser than the daily bot's 50% -- deliberately leaves
                             # more room for a staged squeeze to keep extending before
                             # locking gains in tighter, matching the "let it ride
                             # through 10% -> 30% -> 40%" behavior this was built for.
RATCHET_MIN_STEP_PCT = 0.01   # only replace the live SL when the new level is at least
                             # this much better -- avoids cancel/replace churn on noise,
                             # larger than the daily bot's 0.5% since this trades on
                             # much noisier 15m/4h bars.
DRAWDOWN_KILL_SWITCH_PCT = 0.35   # was 0.20 -- raised 2026-07-22 (see 30_live_
                             # executor.py's MOMENTUM_DRAWDOWN_KILL_SWITCH_PCT for the
                             # same change/reasoning -- both copies kept in sync) after
                             # it engaged at a real 27.5% drawdown and blocked new
                             # entries at exactly the point a fast/volatile strategy
                             # needs more room, not less, before the safety net kicks
                             # in. Halt NEW entries once equity drops this far below its
                             # own PEAK (not a flat dollar floor like Script 30's
                             # MIN_EQUITY_FLOOR=$50 -- that number was sized for a much
                             # larger daily-swing account and would either block this
                             # wallet outright or do nothing, depending on how it's
                             # funded). Peak is tracked per-wallet in momentum_state.json,
                             # updated every cycle -- a $50 account that grows to $200
                             # halts at $130, not $50; a $500 account that drops to $50
                             # halts long before hitting some hardcoded number. Existing
                             # positions keep their live SL either way -- this only blocks
                             # NEW entries, and un-halts automatically once equity
                             # recovers back above 65% of peak.
ENTRY_PRICE_TOLERANCE = 0.004   # 0.4% -- much tighter than Script 30's 1.5%. A daily
                             # plan's entry is a stale prior-close by execution time;
                             # this plan's entry is a price from the CURRENT 15m bar,
                             # already close to live, so it shouldn't need much room.
STALE_ENTRY_MINUTES = 45   # a still-unfilled resting entry this old is chasing a setup
                             # that's likely already faded -- cancel it rather than let
                             # it rest for hours like the daily bot's GTC brackets do.

SUITE_DIR = os.path.dirname(os.path.abspath(__file__))
LOG_PATH = os.path.join(SUITE_DIR, "momentum_orders_log.csv")
STATE_PATH = os.path.join(SUITE_DIR, "momentum_state.json")
SIGNAL_STREAK_STATE_PATH = os.path.join(SUITE_DIR, "momentum_signal_streak_state.json")
                             # remapped per-profile in main(), same pattern as STATE_PATH
LOG_COLS = ["timestamp", "mode", "ticker", "coin", "direction", "leverage",
            "entry_price", "size", "sl1", "tp1", "status", "detail",
            "closed", "exit_price", "realized_pnl", "exit_time",
            "swing_score", "day_score", "conviction", "sl_oid", "peak_price", "tp_oid"]


def _load_state():
    """Just the running peak-equity watermark for the drawdown kill switch
    -- separate from the log (that's per-trade history, this is one
    running number) and small enough not to need pandas."""
    if os.path.exists(STATE_PATH):
        try:
            import json
            with open(STATE_PATH) as f:
                return json.load(f)
        except Exception:
            pass
    return {"peak_equity": None}


def _save_state(state):
    import json
    with open(STATE_PATH, "w") as f:
        json.dump(state, f)


def _withdrawal_adjusted_peak(broker, state):
    """Shifts the stored peak-equity watermark down by any WITHDRAWAL since
    this state was last checked, BEFORE the caller compares current equity
    to it -- otherwise a withdrawal reads identically to a real trading
    drawdown and can trip the kill switch off a cash-out instead of a losing
    streak. Confirmed live 2026-08-06: the kill switch fired at a reported
    47.5% drawdown right after money was withdrawn; real trading drawdown
    was ~6%. Deposits are deliberately NOT netted in here -- see
    hyperliquid_broker.py's get_total_withdrawals() docstring; a deposit
    already flows into the peak through this function's own caller (`if
    equity > peak_equity: peak_equity = equity`), so adjusting for it here
    too double-counts it (confirmed live: this exact bug briefly inflated
    the overall-account peak from ~$374 to ~$1020 off one funding deposit
    and halted ALL new entries). First run after this shipped (no
    last_ledger_check_ms yet) looks back 30 days so an existing stale peak
    self-heals from real ledger history instead of needing a manual
    state-file reset."""
    peak_equity = state.get("peak_equity")
    if peak_equity is not None:
        now_ms = int(time.time() * 1000)
        last_check_ms = state.get("last_ledger_check_ms")
        lookback_ms = last_check_ms if last_check_ms is not None else now_ms - 30 * 24 * 3600 * 1000
        withdrawn = broker.get_total_withdrawals(lookback_ms)
        if withdrawn:
            peak_equity -= withdrawn
        state["last_ledger_check_ms"] = now_ms
    return peak_equity


def _load_signal_streak_state():
    """{"COIN_DIRECTION": {"count": int, "last_seen": iso_ts}} for
    MOMENTUM_SIGNAL_PERSISTENCE_SCANS -- same small-JSON pattern as
    _load_state() above, kept in its own file so a corrupt/missing
    streak file never risks the peak-equity watermark."""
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
    CONSECUTIVE calls to this function before it's allowed through; a
    miss (direction flips, or the coin drops off the actionable list
    entirely) resets that coin's streak to zero. See
    MOMENTUM_SIGNAL_PERSISTENCE_SCANS' own comment for why this exists."""
    streaks = _load_signal_streak_state()
    now_iso = datetime.now().isoformat()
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
        if count >= MOMENTUM_SIGNAL_PERSISTENCE_SCANS:
            passed.append(plan)
        else:
            print(f"  {coin} {plan['direction']}: signal seen {count}/"
                  f"{MOMENTUM_SIGNAL_PERSISTENCE_SCANS} consecutive scans -- "
                  f"waiting for persistence before entering.")

    # Any (coin, direction) tracked from a prior cycle but NOT re-seen this
    # cycle had its streak broken -- drop it so a later reappearance starts
    # counting from zero again, not resuming a stale streak.
    streaks = {k: v for k, v in streaks.items() if k in seen_keys}
    _save_signal_streak_state(streaks)
    return passed


# ============================================================
# Market regime gate (2026-08-06) -- see MARKET_REGIME_STATE_PATH's comment
# ============================================================
def _load_market_regime_cache():
    if os.path.exists(MARKET_REGIME_STATE_PATH):
        try:
            import json
            with open(MARKET_REGIME_STATE_PATH) as f:
                return json.load(f)
        except Exception:
            pass
    return None


def _save_market_regime_cache(entry):
    import json
    with open(MARKET_REGIME_STATE_PATH, "w") as f:
        json.dump(entry, f)


def get_market_regime():
    """(regime_id, regime_name) for MARKET_REGIME_TICKER, refit at most once
    per MARKET_REGIME_CACHE_TTL_HOURS. Never raises -- any failure (data
    fetch, HMM fit) falls back to (0, "Low-Vol Trend"), the LEAST
    restrictive regime, so a regime-detection outage degrades to today's
    prior behavior (no extra veto) rather than silently blocking every
    entry."""
    cached = _load_market_regime_cache()
    if cached is not None:
        age_h = (datetime.now().timestamp() - cached.get("ts", 0)) / 3600
        if age_h < MARKET_REGIME_CACHE_TTL_HOURS:
            return cached["regime_id"], cached["regime_name"]
    try:
        df = fetch_ohlcv(MARKET_REGIME_TICKER)
        regime_id, regime_name, _ = detect_regime(df, ticker="BTC")
    except Exception as e:
        print(f"  Market regime check failed ({e}) -- defaulting to Low-Vol Trend "
              f"(no extra veto) rather than blocking on a data/fit failure.")
        regime_id, regime_name = 0, "Low-Vol Trend"
    _save_market_regime_cache({"regime_id": regime_id, "regime_name": regime_name,
                                "ts": datetime.now().timestamp()})
    return regime_id, regime_name


# ============================================================
# Open Interest trend (2026-08-06) -- see OI_HISTORY_STATE_PATH's comment.
# oi_usd was already computed by Script 27 every scan and never used.
# ============================================================
def _load_oi_history():
    if os.path.exists(OI_HISTORY_STATE_PATH):
        try:
            import json
            with open(OI_HISTORY_STATE_PATH) as f:
                return json.load(f)
        except Exception:
            pass
    return {}


def _save_oi_history(history):
    import json
    with open(OI_HISTORY_STATE_PATH, "w") as f:
        json.dump(history, f)


def _update_oi_history_and_get_trend(history, coin, oi_usd, now_dt):
    """Appends (now_dt, oi_usd) to `coin`'s rolling history (mutates
    `history` in place -- caller saves once after processing every coin,
    not once per coin), prunes anything older than OI_TREND_LOOKBACK_HOURS
    (with a little slack so the oldest kept point stays close to the exact
    window edge), and returns the pct change from the oldest kept reading
    to now -- or None if there isn't OI_TREND_MIN_HISTORY_HOURS of real
    history yet for this coin."""
    now_ts = now_dt.timestamp()
    series = history.get(coin, [])
    series.append([now_ts, oi_usd])
    cutoff = now_ts - OI_TREND_LOOKBACK_HOURS * 3600 * 1.5   # 1.5x slack before pruning
    series = [pt for pt in series if pt[0] >= cutoff]
    history[coin] = series

    window_start = now_ts - OI_TREND_LOOKBACK_HOURS * 3600
    in_window = [pt for pt in series if pt[0] >= window_start]
    if not in_window:
        return None
    oldest_ts, oldest_oi = in_window[0]
    span_hours = (now_ts - oldest_ts) / 3600
    if span_hours < OI_TREND_MIN_HISTORY_HOURS or oldest_oi <= 0:
        return None
    return (oi_usd - oldest_oi) / oldest_oi


def _load_log():
    if os.path.exists(LOG_PATH):
        return pd.read_csv(LOG_PATH)
    return pd.DataFrame(columns=LOG_COLS)


def _save_log(log_df):
    """Same single write path + manual-trades mirror as 30_live_executor.py's
    function of the same name (2026-07-22) -- see that file's docstring.
    This script has no "origin" column yet (no self-healing adoption of
    untracked positions here either -- see module docstring's list of
    deliberately-deferred MVP gaps), so the mirror is empty for now; wired
    up identically anyway so it needs no changes once that gap closes."""
    log_df.to_csv(LOG_PATH, index=False)
    manual_path = LOG_PATH.replace(".csv", "_manual.csv")
    manual_df = log_df[log_df.get("origin", pd.Series(dtype=str)) == "adopted"] if "origin" in log_df.columns else log_df.iloc[0:0]
    manual_df.to_csv(manual_path, index=False)


def _append_log(rows):
    if not rows:
        return
    log_df = pd.concat([_load_log(), pd.DataFrame(rows)], ignore_index=True)
    _save_log(log_df)


def _order_errors(response):
    """Identical to 30_live_executor.py's own -- see that file for the
    full two-shapes-of-rejection rationale. Duplicated rather than
    imported so this script never depends on Script 30's internals (own
    log file, own LOG_PATH, own risk tier -- genuinely independent
    processes, see module docstring)."""
    if isinstance(response, dict) and response.get("status") == "err":
        return [str(response.get("response", "unknown top-level rejection"))]
    try:
        statuses = response["response"]["data"]["statuses"]
    except (KeyError, TypeError):
        return []
    return [s["error"] for s in statuses if isinstance(s, dict) and "error" in s]


def _order_oids(response) -> list:
    """Identical to 30_live_executor.py's own -- see that file."""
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


def _retry(fn, attempts=3, delay=2):
    last_exc = None
    for attempt in range(1, attempts + 1):
        try:
            return fn()
        except Exception as e:
            last_exc = e
            if attempt < attempts:
                time.sleep(delay)
    raise last_exc


def resolve_coin(ticker, broker):
    """Script 27's `name` is already the raw ccxt-unified base symbol
    (sym.split('/')[0]) -- same source, same case-mismatch risk as Script
    30's resolve_coin (ccxt's 'KBONK' vs Hyperliquid's native 'kBONK'), so
    it needs the same case-insensitive resolution against Hyperliquid's
    real asset map."""
    try:
        return broker.resolve_native_coin(ticker)
    except KeyError:
        return None


def compute_squeeze_trade_levels(price, cv, direction):
    """
    Deliberately NOT Script 27's own compute_trade_levels() -- see module
    docstring for the live-observed failure mode this replaces. SL formula
    re-based 2026-07-30 (see SQUEEZE_SL_MULT/_HOLD_BARS comments), mirrors
    30_live_executor.py's identical fix. TP stays on raw single-bar cv on
    purpose -- it's a wide backstop, not the intended exit
    (manage_trailing_stops() owns actually capturing a staged move), only
    the SL needed the multi-bar rebasing.
    """
    cv = max(cv, 1e-4)
    multi_bar_cv = cv * np.sqrt(SQUEEZE_SL_HOLD_BARS)
    if direction == "LONG":
        sl = price * (1 - SQUEEZE_SL_MULT * multi_bar_cv)
        tp = price * (1 + SQUEEZE_TP_MULT * cv)
    else:
        sl = price * (1 + SQUEEZE_SL_MULT * multi_bar_cv)
        tp = price * (1 - SQUEEZE_TP_MULT * cv)
    return sl, tp


# ============================================================
# Signal generation -- dual-timeframe confirmation (see module docstring)
# ============================================================
def generate_momentum_signals():
    """
    Runs both of Script 27's profiles fresh (fetch_intraday_parallel
    defaults use_cache=False, so this is never serving stale bars) and
    returns actionable LONG (EXPLOSIVE) / SHORT (EXHAUSTION) plans for
    every coin that clears the score floor on BOTH timeframes at once.
    Entry/SL/TP use the DAY (15m) timeframe's price and volatility --
    finer-grained and closer to live than swing's 4h bars, appropriate
    for actually timing an entry rather than just confirming a setup.
    """
    swing = _r27.scan_once("swing", plot=False)
    day = _r27.scan_once("day", plot=False)
    if swing is None or day is None:
        return []

    # Market regime gate (2026-08-06) -- ONE call for the whole scan, not
    # per-coin (see MARKET_REGIME_TICKER's comment on cost). Crisis/High-Vol
    # blocks every new entry this cycle outright (too volatile/unpredictable
    # for a fast momentum strategy to size safely); Mean-Revert blocks
    # EXPLOSIVE/LONG entries specifically (a breakout is much more likely to
    # be a false one reverting back into the range -- the FARTCOIN/XPL/LIT
    # pattern). Low-Vol Trend adds no restriction beyond what's below.
    regime_id, regime_name = get_market_regime()
    if regime_id == 2:
        print(f"  Market regime: {regime_name} -- skipping ALL new entries this cycle.")
        return []
    elif regime_id == 1:
        print(f"  Market regime: {regime_name} -- EXPLOSIVE/LONG entries blocked this "
              f"cycle, EXHAUSTION/SHORT still eligible.")

    oi_history = _load_oi_history()
    now_dt = datetime.now()

    # Seasonal caution (2026-08-18, see seasonal_bias.py) -- BTC/ETH LONGs
    # only, soft score+conviction dampener during the empirically weak
    # Aug21-Sep25 stretch (backtested against 2018-2026 Binance closes,
    # NOT the alt universe -- SOL/AVAX/LINK/XRP/BNB showed no consistent
    # downside on the same data). Window doesn't vary by ticker so this is
    # computed once per cycle, applied per-ticker below. Never blocks a
    # trade outright, only raises the score floor / trims conviction.
    _btc_seasonal = seasonal_bias.get_dampener("BTC", now_dt)
    _eth_seasonal = seasonal_bias.get_dampener("ETH", now_dt)
    _seasonal_by_ticker = {"BTC": _btc_seasonal, "ETH": _eth_seasonal}
    if _btc_seasonal["active"]:
        print(f"  {_btc_seasonal['reason']}")
        print(f"  {_eth_seasonal['reason']}")

    common = swing.index.intersection(day.index)
    # Cross-sectional median of THIS cycle's own scan universe -- a coin
    # at the median gets vol_scale=1.0 (baseline leverage), a more volatile
    # one gets scaled down proportionally, capped so calmer-than-median
    # coins never get boosted above baseline (same convention as
    # calc_leverage()'s own vol_scale). Recomputed every call, not a fixed
    # constant, so this tracks the market's current volatility level
    # rather than one snapshot going stale over time.
    median_cv = float(day["cv"].median()) if len(day) else 0.0

    def _vol_scale(cv):
        if median_cv <= 0 or cv <= 0:
            return 1.0
        return max(MOMENTUM_VOL_SCALE_FLOOR, min(1.0, median_cv / cv))

    plans = []
    for name in common:
        sw, dy = swing.loc[name], day.loc[name]
        price, cv = float(dy["price"]), float(dy["cv"])
        vol_scale = _vol_scale(cv)
        sufficient_history = _has_sufficient_history(name)

        # Trend veto (2026-07-28, widened to multi-timeframe 2026-08-06):
        # same fix as 30_live_executor.py's own generate_momentum_signals()
        # -- don't chase an EXPLOSIVE breakout LONG against a bearish trend,
        # and don't short an EXHAUSTION "top" while trend is still bullish.
        # See 27_momentum_screener.py's compute_features() for where "trend"
        # comes from (2026-07-28) and the KAITO/LIT/AAVE/BNB incident that
        # motivated it.
        #
        # Originally checked DAY's trend only (entry/SL/TP are priced off
        # DAY). Real cost of that (2026-08-05/06, explicit user diagnosis):
        # LIT got shorted repeatedly over ~18h while DAY's trend was still
        # reading NEUTRAL -- each leg up read as a fresh "exhaustion" pullback
        # on the noisy 15m timeframe even though SWING (4h, far less noisy)
        # was already confirming BULLISH underneath it. DAY alone doesn't
        # catch "one timeframe already disagrees" until DAY itself finally
        # flips, by which point the bigger trend has been running a while.
        # Now requires BOTH timeframes to not contradict the trade -- if
        # EITHER swing or day already reads the opposing trend, that's
        # enough to veto, not just day alone.
        day_trend = dy.get("trend", "NEUTRAL")
        swing_trend = sw.get("trend", "NEUTRAL")
        trend_bearish = "BEARISH" in (day_trend, swing_trend)
        trend_bullish = "BULLISH" in (day_trend, swing_trend)

        # OI trend (2026-08-06) -- see OI_HISTORY_STATE_PATH's comment.
        # Updates history for EVERY coin seen this scan (not just ones that
        # otherwise clear the score floor), so the rolling window keeps
        # building even on cycles where a coin isn't actionable.
        oi_trend_pct = _update_oi_history_and_get_trend(
            oi_history, name, float(dy.get("oi_usd", 0.0)), now_dt)
        oi_falling = oi_trend_pct is not None and oi_trend_pct <= OI_FALLING_VETO_PCT

        already_exhausted = float(dy.get("exhaustion_score", 0.0)) >= MAX_EXHAUSTION_FOR_LONG_ENTRY

        seasonal = _seasonal_by_ticker.get(name, {"score_bump": 0.0, "conviction_mult": 1.0})
        # Macro-event dampener (2026-08-19, see macro_events.py) -- FOMC +
        # known crypto-policy dates (CLARITY Act, etc). Unlike seasonal_bias
        # (one-sided, LONG only -- enough backtested sample to justify a
        # direction), this applies to BOTH directions: an event day's risk
        # is "elevated volatility either way," not a directional bet. Stacks
        # ADDITIVELY with the seasonal score bump (different risk category,
        # both can be true at once) rather than picking the larger of the two.
        event = macro_events.get_event_risk(name, now_dt)
        if event["active"]:
            print(f"  {name}: {event['reason']}")
        explosion_min_eff = EXPLOSION_SCORE_MIN + seasonal["score_bump"] + event["score_bump"]
        exhaustion_min_eff = EXHAUSTION_SCORE_MIN + event["score_bump"]
        event_conviction_mult = event["conviction_mult"]

        # Squeeze-crowding veto (2026-08-19) -- don't ADD a fresh position
        # into a funding regime that's already in the most-crowded tail of
        # today's universe on the side that would get squeezed. See
        # 27_momentum_screener.py's funding_fuel_pctile/crowded_long_pctile
        # comments.
        crowded_short = float(dy.get("funding_fuel_pctile", 0.0)) >= _r27.SQUEEZE_CROWDING_VETO_PCTILE
        crowded_long_funding = float(dy.get("crowded_long_pctile", 0.0)) >= _r27.SQUEEZE_CROWDING_VETO_PCTILE

        # Daily structure veto (2026-08-19, see daily_structure.py) -- 4h/
        # 15m bars have no concept of the actual daily chart. fetch_ohlcv is
        # 12h-cached so this is cheap after the first call per ticker each
        # half-day.
        struct = daily_structure.get_daily_structure(name, price=price)
        near_resistance = (struct["resistance_dist_pct"] is not None
                            and struct["resistance_dist_pct"] <= DAILY_LEVEL_PROXIMITY_PCT)
        near_support = (struct["support_dist_pct"] is not None
                         and struct["support_dist_pct"] <= DAILY_LEVEL_PROXIMITY_PCT)

        # Chase veto (2026-08-21) -- see CHASE_RSI_MAX/_MIN's own comment.
        # Standalone hard check, independent of explosion_score/exhaustion_
        # score's own (diluted) RSI weighting.
        chasing_long = float(sw.get("rsi", 50.0)) >= CHASE_RSI_MAX or float(dy.get("rsi", 50.0)) >= CHASE_RSI_MAX
        chasing_short = float(sw.get("rsi", 50.0)) <= CHASE_RSI_MIN or float(dy.get("rsi", 50.0)) <= CHASE_RSI_MIN

        if (sw["explosion_score"] >= explosion_min_eff and dy["explosion_score"] >= explosion_min_eff
                and not trend_bearish and regime_id != 1 and not oi_falling and not already_exhausted
                and not crowded_long_funding and not near_resistance and not chasing_long):
            conviction = (float(sw["explosion_score"]) + float(dy["explosion_score"])) / 200.0
            conviction *= seasonal["conviction_mult"] * event_conviction_mult
            long_vol_scale = vol_scale if sufficient_history else vol_scale * MOMENTUM_NEW_LISTING_SIZE_SCALE
            sl, tp = compute_squeeze_trade_levels(price, cv, "LONG")
            plans.append({"ticker": name, "direction": "LONG", "entry": price, "sl1": sl, "tp1": tp,
                          "conviction": conviction, "swing_score": float(sw["explosion_score"]),
                          "day_score": float(dy["explosion_score"]), "vol_scale": long_vol_scale})
        elif oi_falling and sw["explosion_score"] >= explosion_min_eff and dy["explosion_score"] >= explosion_min_eff:
            print(f"  {name}: EXPLOSIVE score clears the floor but OI has fallen "
                  f"{oi_trend_pct:+.1%} over {OI_TREND_LOOKBACK_HOURS:.0f}h -- looks like "
                  f"short-covering, not new buying. Skipping LONG entry.")
        elif already_exhausted and sw["explosion_score"] >= explosion_min_eff and dy["explosion_score"] >= explosion_min_eff:
            print(f"  {name}: EXPLOSIVE score clears the floor but day exhaustion_score "
                  f"({float(dy['exhaustion_score']):.0f}) is already at/above "
                  f"{MAX_EXHAUSTION_FOR_LONG_ENTRY:.0f} -- already overextended, looks like "
                  f"chasing the top (ACE/AVAX 2026-08-14 pattern). Skipping LONG entry.")
        elif crowded_long_funding and sw["explosion_score"] >= explosion_min_eff and dy["explosion_score"] >= explosion_min_eff:
            print(f"  {name}: EXPLOSIVE score clears the floor but funding is already in the "
                  f"top {(1 - _r27.SQUEEZE_CROWDING_VETO_PCTILE) * 100:.0f}% most-crowded-long of "
                  f"today's universe -- long-squeeze/flush-down risk. Skipping LONG entry.")
        elif near_resistance and sw["explosion_score"] >= explosion_min_eff and dy["explosion_score"] >= explosion_min_eff:
            print(f"  {name}: EXPLOSIVE score clears the floor but price ({price:.4g}) is within "
                  f"{DAILY_LEVEL_PROXIMITY_PCT:.1%} of daily resistance ({struct['resistance']:.4g}, "
                  f"{struct['lookback_days']}d lookback, {struct['resistance_touches']}x tested) and "
                  f"hasn't cleared it -- would be longing the top. Skipping LONG entry.")
        elif (seasonal["active"] or event["active"]) and sw["explosion_score"] >= EXPLOSION_SCORE_MIN and dy["explosion_score"] >= EXPLOSION_SCORE_MIN:
            print(f"  {name}: EXPLOSIVE score clears the normal floor ({EXPLOSION_SCORE_MIN:.0f}) but "
                  f"not the dampened floor ({explosion_min_eff:.0f}, seasonal+macro-event "
                  f"combined) -- skipping LONG entry.")
        elif chasing_long and sw["explosion_score"] >= explosion_min_eff and dy["explosion_score"] >= explosion_min_eff:
            print(f"  {name}: EXPLOSIVE score clears the floor but RSI (swing={float(sw.get('rsi', 0)):.0f}, "
                  f"day={float(dy.get('rsi', 0)):.0f}) is already at/above {CHASE_RSI_MAX:.0f} -- "
                  f"chasing an already-stretched move (ETH 2026-08-21 pattern). Skipping LONG entry.")

        # No SHORT on insufficient-history listings -- see
        # MOMENTUM_MIN_HISTORY_DAYS' comment. Skipped entirely, not just
        # sized down: an exhaustion/topping read needs a real price history
        # to be topping OUT of, which doesn't exist here regardless of size.
        if (sufficient_history and sw["exhaustion_score"] >= exhaustion_min_eff
                and dy["exhaustion_score"] >= exhaustion_min_eff
                and not trend_bullish and not crowded_short and not near_support and not chasing_short):
            conviction = (float(sw["exhaustion_score"]) + float(dy["exhaustion_score"])) / 200.0
            conviction *= event_conviction_mult
            sl, tp = compute_squeeze_trade_levels(price, cv, "SHORT")
            plans.append({"ticker": name, "direction": "SHORT", "entry": price, "sl1": sl, "tp1": tp,
                          "conviction": conviction, "swing_score": float(sw["exhaustion_score"]),
                          "day_score": float(dy["exhaustion_score"]), "vol_scale": vol_scale})
        elif (sufficient_history and crowded_short and sw["exhaustion_score"] >= exhaustion_min_eff
                and dy["exhaustion_score"] >= exhaustion_min_eff):
            print(f"  {name}: EXHAUSTION score clears the floor but funding is already in the "
                  f"top {(1 - _r27.SQUEEZE_CROWDING_VETO_PCTILE) * 100:.0f}% most-crowded-short of "
                  f"today's universe -- short-squeeze risk (SOL/XRP/UNI/ETH 2026-08-19 pattern). "
                  f"Skipping SHORT entry.")
        elif (sufficient_history and near_support and sw["exhaustion_score"] >= exhaustion_min_eff
                and dy["exhaustion_score"] >= exhaustion_min_eff):
            print(f"  {name}: EXHAUSTION score clears the floor but price ({price:.4g}) is within "
                  f"{DAILY_LEVEL_PROXIMITY_PCT:.1%} of daily support ({struct['support']:.4g}, "
                  f"{struct['lookback_days']}d lookback, {struct['support_touches']}x tested) and "
                  f"hasn't broken it -- would be shorting the bottom. Skipping SHORT entry.")
        elif (sufficient_history and chasing_short and sw["exhaustion_score"] >= exhaustion_min_eff
                and dy["exhaustion_score"] >= exhaustion_min_eff):
            print(f"  {name}: EXHAUSTION score clears the floor but RSI (swing={float(sw.get('rsi', 0)):.0f}, "
                  f"day={float(dy.get('rsi', 0)):.0f}) is already at/below {CHASE_RSI_MIN:.0f} -- "
                  f"chasing an already-oversold dump. Skipping SHORT entry.")
        elif (sufficient_history and event["active"] and sw["exhaustion_score"] >= EXHAUSTION_SCORE_MIN
                and dy["exhaustion_score"] >= EXHAUSTION_SCORE_MIN):
            print(f"  {name}: EXHAUSTION score clears the normal floor ({EXHAUSTION_SCORE_MIN:.0f}) but "
                  f"not the macro-event-dampened floor ({exhaustion_min_eff:.0f}) -- skipping SHORT entry.")

        # Structure-fade entries (2026-08-19, explicit user request: "open
        # shorts and longs at support and resistance") -- independent of
        # the EXPLOSION/EXHAUSTION score system above entirely: trades the
        # daily level itself, not a momentum score. Only one plan per
        # ticker per cycle (skip if EXPLOSION/EXHAUSTION already produced
        # one above -- never stack a second, conflicting order on the same
        # coin same cycle). UNVALIDATED -- see STRUCTURE_FADE_* constants.
        already_planned = any(p["ticker"] == name for p in plans)
        if (not already_planned and near_support and not trend_bearish and regime_id != 1
                and not already_exhausted and float(dy.get("rsi", 50.0)) <= STRUCTURE_FADE_RSI_OVERSOLD):
            conviction = STRUCTURE_FADE_CONVICTION_BASE + 0.15 * min(1.0, struct["support_touches"] / 3.0)
            conviction *= event_conviction_mult
            sl, tp = compute_squeeze_trade_levels(price, cv, "LONG")
            # The vol-based SL alone can land ABOVE support (price is
            # already within DAILY_LEVEL_PROXIMITY_PCT of it, often
            # tighter than the vol multiple) -- that stops this out on
            # ordinary noise before the level is even actually tested,
            # defeating the trade's own thesis ("I'm betting support
            # holds"). Push it to just below support instead, whichever
            # is further (min = lower = wider for a LONG stop).
            sl = min(sl, struct["support"] * (1 - STRUCTURE_FADE_LEVEL_SL_BUFFER_PCT))
            if struct["resistance"] is not None:
                tp = min(tp, struct["resistance"])   # cap at the nearest overhead level if
                                                       # it's closer than the vol-based TP --
                                                       # that's the natural stall point for a
                                                       # bounce off support, not a wider target
                                                       # this trade has no real thesis for
            plans.append({"ticker": name, "direction": "LONG", "entry": price, "sl1": sl, "tp1": tp,
                          "conviction": conviction, "swing_score": float(sw.get("exhaustion_score", 0.0)),
                          "day_score": float(dy.get("rsi", 0.0)), "vol_scale": vol_scale,
                          "signal_type": "structure_fade"})
            print(f"  {name}: structure-fade LONG -- price ({price:.4g}) within "
                  f"{DAILY_LEVEL_PROXIMITY_PCT:.1%} of daily support ({struct['support']:.4g}, "
                  f"{struct['support_touches']}x tested), day RSI {float(dy['rsi']):.0f} "
                  f"(<= {STRUCTURE_FADE_RSI_OVERSOLD:.0f}), trend not bearish. conviction={conviction:.2f}")
        elif (not already_planned and sufficient_history and near_resistance and not trend_bullish
                and float(dy.get("rsi", 50.0)) >= STRUCTURE_FADE_RSI_OVERBOUGHT):
            conviction = STRUCTURE_FADE_CONVICTION_BASE + 0.15 * min(1.0, struct["resistance_touches"] / 3.0)
            conviction *= event_conviction_mult
            sl, tp = compute_squeeze_trade_levels(price, cv, "SHORT")
            sl = max(sl, struct["resistance"] * (1 + STRUCTURE_FADE_LEVEL_SL_BUFFER_PCT))   # mirror of the LONG side's comment above
            if struct["support"] is not None:
                tp = max(tp, struct["support"])   # mirror of the LONG side's cap above
            plans.append({"ticker": name, "direction": "SHORT", "entry": price, "sl1": sl, "tp1": tp,
                          "conviction": conviction, "swing_score": float(sw.get("explosion_score", 0.0)),
                          "day_score": float(dy.get("rsi", 0.0)), "vol_scale": vol_scale,
                          "signal_type": "structure_fade"})
            print(f"  {name}: structure-fade SHORT -- price ({price:.4g}) within "
                  f"{DAILY_LEVEL_PROXIMITY_PCT:.1%} of daily resistance ({struct['resistance']:.4g}, "
                  f"{struct['resistance_touches']}x tested), day RSI {float(dy['rsi']):.0f} "
                  f"(>= {STRUCTURE_FADE_RSI_OVERBOUGHT:.0f}), trend not bullish. conviction={conviction:.2f}")

    _save_oi_history(oi_history)
    return plans


# ============================================================
# Reconciliation
# ============================================================
def reconcile_pending_entries(broker, open_positions=None, resting_coins=None, live=True):
    """
    Same PENDING -> filled (attach TP) / still resting / expired flow as
    30_live_executor.py's function of the same name, minus tranches (this
    strategy doesn't use them) and minus the multi-leg TP split (Script
    27 produces one TP level, not two). ALSO actively cancels a still-
    resting entry once it's older than STALE_ENTRY_MINUTES -- unlike the
    daily bot's GTC brackets, a 15m-bar setup that hasn't filled in 45
    minutes is chasing something that's already moved on, not patiently
    waiting for a fair price.

    live=False (2026-07-29): same fix applied to 30_live_executor.py after
    a dry run there was confirmed to have closed real positions -- --live
    only ever gated NEW entries in this file too, every reconcile/manage
    function still wrote real orders for existing real positions/orders
    regardless of the flag. Every broker WRITE below is skipped (preview
    printed instead) when False.
    """
    log_df = _load_log()
    if log_df.empty:
        return log_df, []
    if "closed" not in log_df.columns:
        log_df["closed"] = False
    log_df["closed"] = log_df["closed"].fillna(False).astype(bool)
    if "tp_oid" not in log_df.columns:
        log_df["tp_oid"] = np.nan

    pending_mask = (log_df["mode"] == "LIVE") & (log_df["status"] == "PENDING")
    if not pending_mask.any():
        return log_df, []

    if open_positions is None:
        open_positions = broker.get_open_positions()
    if resting_coins is None:
        try:
            resting_coins = {o.get("coin") for o in broker.get_open_orders()}
        except Exception:
            resting_coins = set()

    now = datetime.now()
    newly_filled = []
    for idx in log_df[pending_mask].index:
        row = log_df.loc[idx]
        coin = row["coin"]
        is_buy = row["direction"] == "LONG"

        if coin in open_positions:
            if not live:
                print(f"  [DRY RUN] [momentum] {row['ticker']} ({coin}): bracket filled -- would "
                      f"attach TP now, no order sent.")
                continue
            try:
                sz = float(row["size"])
                resp = _retry(lambda: broker.take_profit(coin, not is_buy, sz, float(row["tp1"])))
                errors = _order_errors(resp)
                if errors:
                    raise RuntimeError("; ".join(errors))
                tp_oids = _order_oids(resp)
                log_df.loc[idx, "tp_oid"] = tp_oids[0] if tp_oids else None
                log_df.loc[idx, "status"] = "PLACED"
                log_df.loc[idx, "detail"] = "bracket filled, TP attached"
            except Exception as e:
                log_df.loc[idx, "status"] = "TP_FAILED"
                log_df.loc[idx, "detail"] = f"bracket filled (SL already active), TP failed: {e}"
                send_alert(f"[momentum] {row['ticker']} ({coin}): bracket filled and SL is live, "
                           f"but TP FAILED to attach: {e}")
            newly_filled.append({"ticker": row["ticker"], "coin": coin})
        elif coin in resting_coins:
            age_min = (now - pd.Timestamp(row["timestamp"]).to_pydatetime()).total_seconds() / 60.0
            if age_min >= STALE_ENTRY_MINUTES:
                if not live:
                    print(f"  [DRY RUN] [momentum] {row['ticker']} ({coin}): stale unfilled entry "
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
            continue
        else:
            log_df.loc[idx, "status"] = "EXPIRED"
            log_df.loc[idx, "detail"] = "no longer resting and no position -- cancelled/expired without filling"

    _save_log(log_df)
    return log_df, newly_filled


def reconcile_closed(broker):
    """Same fill-based close reconciliation as 30_live_executor.py's
    reconcile_live_orders -- see that file's docstring for the "at most
    one logical trade per coin" invariant this relies on."""
    log_df = _load_log()
    if log_df.empty:
        return log_df, []
    for col in ("exit_price", "realized_pnl", "exit_time"):
        if col not in log_df.columns:
            log_df[col] = np.nan
    if "closed" not in log_df.columns:
        log_df["closed"] = False
    log_df["closed"] = log_df["closed"].fillna(False).astype(bool)

    open_positions = broker.get_open_positions()
    pending_mask = ((log_df["mode"] == "LIVE") & log_df["status"].isin(["PLACED", "TP_FAILED"])
                     & (~log_df["closed"]))

    newly_closed = []
    for idx in log_df[pending_mask].index:
        row = log_df.loc[idx]
        coin = row["coin"]
        if coin in open_positions:
            continue
        entry_ts_ms = int(pd.Timestamp(row["timestamp"]).timestamp() * 1000)
        try:
            fills = broker.get_fills_since(coin, entry_ts_ms)
        except Exception:
            continue
        closes = [f for f in fills if "Close" in f.get("dir", "")]
        if not closes:
            continue
        total_pnl = sum(float(f["closedPnl"]) for f in closes)
        total_sz = sum(float(f["sz"]) for f in closes)
        exit_px = (sum(float(f["px"]) * float(f["sz"]) for f in closes) / total_sz) if total_sz else None
        exit_time = pd.Timestamp(max(f["time"] for f in closes), unit="ms").isoformat()

        log_df.loc[idx, "exit_price"] = exit_px
        log_df.loc[idx, "realized_pnl"] = total_pnl
        log_df.loc[idx, "exit_time"] = exit_time
        log_df.loc[idx, "closed"] = True
        newly_closed.append({"ticker": row["ticker"], "coin": coin, "pnl": total_pnl, "exit_px": exit_px})

    _save_log(log_df)
    return log_df, newly_closed


def manage_trailing_stops(broker, open_positions=None, live=True):
    """
    live=False (2026-07-29): same fix as reconcile_pending_entries() above
    -- the trailing-ratchet SL replacement below is skipped (preview
    printed) when False. This is the exact mechanism confirmed to have
    closed two real positions in 30_live_executor.py during a "dry run"
    that never passed --live.

    Runs every cycle: once a tracked position's unrealized ROE crosses
    RATCHET_TRIGGER_ROE, its live SL is pulled to breakeven then trailed
    further as price extends, locking in RATCHET_LOCK_FRACTION of the
    peak favorable move seen since entry. See module docstring / compute_
    squeeze_trade_levels() for why this, not the fixed backstop TP, is
    what's meant to actually capture a staged squeeze/dump -- the SL only
    ever moves in the position's favor, so it keeps riding a move that
    keeps extending and only exits once it genuinely reverses, instead of
    capping the win at a fixed distance. Adapted from 30_live_executor.py's
    manage_open_positions() profit ratchet, simplified for this bot's
    single-SL/single-TP tracking (no tranches, no signal-invalidation
    close -- that's a separate concern this MVP doesn't have yet).
    """
    log_df = _load_log()
    if log_df.empty:
        return log_df

    if "peak_price" not in log_df.columns:
        log_df["peak_price"] = np.nan
    if "tp_oid" not in log_df.columns:
        log_df["tp_oid"] = np.nan
    if "closed" not in log_df.columns:
        log_df["closed"] = False
    log_df["closed"] = log_df["closed"].fillna(False).astype(bool)

    tracked_mask = (log_df["mode"] == "LIVE") & (log_df["status"] == "PLACED") & (~log_df["closed"])
    if not tracked_mask.any():
        return log_df

    if open_positions is None:
        open_positions = broker.get_open_positions()

    candidates = log_df[tracked_mask].sort_values("timestamp")
    latest_idx_by_coin = candidates.groupby("coin").tail(1).index

    for idx in latest_idx_by_coin:
        row = log_df.loc[idx]
        coin = row["coin"]
        pos = open_positions.get(coin)
        if pos is None:
            continue   # no live position for this coin -- reconcile_closed() will close this row out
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

        if roe < RATCHET_TRIGGER_ROE:
            continue

        breakeven = entry_px
        ratcheted = (entry_px + RATCHET_LOCK_FRACTION * (peak_px - entry_px) if is_buy
                     else entry_px - RATCHET_LOCK_FRACTION * (entry_px - peak_px))
        target_sl = max(breakeven, ratcheted) if is_buy else min(breakeven, ratcheted)

        current_sl = float(row["sl1"])
        improved = (target_sl > current_sl * (1 + RATCHET_MIN_STEP_PCT) if is_buy
                    else target_sl < current_sl * (1 - RATCHET_MIN_STEP_PCT))
        if not improved:
            continue

        if not live:
            print(f"  [DRY RUN] {row['ticker']} ({coin}): trailing ratchet would move SL to "
                  f"${target_sl:,.6g} (ROE {roe:+.1%}, peak ${peak_px:,.6g}) -- no order sent.")
            continue

        sz = abs(pos["szi"])
        try:
            new_sl_resp = _retry(lambda: broker.stop_loss(coin, not is_buy, sz, target_sl))
            errors = _order_errors(new_sl_resp)
            if errors:
                raise RuntimeError("; ".join(errors))
            try:
                broker.cancel_order(coin, int(row["sl_oid"]))
            except Exception:
                pass   # already gone/triggered -- the new SL is what matters now
            new_oids = _order_oids(new_sl_resp)
            log_df.loc[idx, "sl_oid"] = new_oids[0] if new_oids else row["sl_oid"]
            log_df.loc[idx, "sl1"] = target_sl

            # First ratchet activation: cancel the fixed backstop TP so the
            # trade can ONLY exit via the trailing SL from here on. Without
            # this, the backstop (however wide) still caps the trade at a
            # fixed distance -- the whole point of the ratchet is to let a
            # staged move (20% -> 100%+) keep extending, not hand it a
            # ceiling. Only fires once: tp_oid is cleared to NaN right after,
            # so subsequent ratchet updates (which just move the SL further)
            # don't try to cancel an already-cancelled order every cycle.
            tp_note = ""
            if pd.notna(row.get("tp_oid")):
                try:
                    broker.cancel_order(coin, int(row["tp_oid"]))
                    log_df.loc[idx, "tp_oid"] = np.nan
                    tp_note = " -- backstop TP cancelled, trade now rides on the trailing SL only"
                except Exception as e:
                    tp_note = f" (backstop TP cancel failed, will retry next cycle: {e})"

            log_df.loc[idx, "detail"] = (f"trailing ratchet: SL moved to {target_sl:.6g} "
                                          f"(ROE {roe:.1%}, peak {peak_px:.6g}){tp_note}")
            print(f"  {row['ticker']} ({coin}): trailing ratchet — SL moved to ${target_sl:,.6g} "
                  f"(ROE {roe:+.1%}, peak ${peak_px:,.6g}){tp_note}.")
        except Exception as e:
            print(f"  {row['ticker']} ({coin}): trailing ratchet SL update FAILED "
                  f"(original SL still live): {e}")

    _save_log(log_df)
    return log_df


def adopt_untracked_positions(broker, open_positions=None, open_orders=None, live=True):
    """
    live=False (2026-07-29): same contract as the other functions in this
    file -- the cancel/SL/TP placement below is skipped (preview printed)
    when False.

    Self-healing counterpart to manage_trailing_stops(): that function only
    manages positions with an existing tracked LIVE log row -- it has
    nothing to act on when a position is open on this wallet but was never
    logged at all. Real incident, 2026-07-18: an ACE LONG appeared on the
    momentum wallet with zero log history (opened manually, or by a stale/
    separate process -- root cause never fully pinned down), sized with
    whatever SL/TP it happened to have (if any), invisible to the trailing
    ratchet the whole time it was open.

    Runs every cycle, before manage_trailing_stops() (so a freshly-adopted
    row is already trackable within the same cycle): for every open
    position with no un-closed tracked row, computes fresh SL/TP via
    compute_squeeze_trade_levels() -- the SAME calibration a bot-originated
    trade gets, so a manually-opened position isn't left with weaker
    protection than one this bot placed itself -- using cv computed fresh
    from THAT coin's own 15m bars (not assumed from the last scan, since an
    untracked position might be on a coin outside this cycle's scan
    universe entirely). Cancels ANY existing resting orders for the coin
    first -- a stray manual order isn't assumed to already be at the right
    level, it's replaced with this bot's own computed levels -- then places
    a fresh SL+TP and logs a tracked row so manage_trailing_stops() takes
    over from here exactly as it would for a bot-originated entry.
    """
    log_df = _load_log()
    if not log_df.empty:
        if "closed" not in log_df.columns:
            log_df["closed"] = False
        log_df["closed"] = log_df["closed"].fillna(False).astype(bool)
        tracked_mask = ((log_df["mode"] == "LIVE") & (log_df["status"] == "PLACED")
                         & (~log_df["closed"]))
        tracked_coins = set(log_df.loc[tracked_mask, "coin"].dropna())
    else:
        tracked_coins = set()

    if open_positions is None:
        open_positions = broker.get_open_positions()
    if open_orders is None:
        try:
            open_orders = broker.get_open_orders()
        except Exception:
            open_orders = []

    adopted = []
    new_rows = []
    for coin, pos in open_positions.items():
        if coin in tracked_coins:
            continue

        is_buy = pos["side"] == "LONG"
        entry_px = pos["entry_px"]
        sz = abs(pos["szi"])
        leverage = (round(pos["position_value"] / pos["margin_used"], 2)
                    if pos.get("margin_used") else None)
        direction = "LONG" if is_buy else "SHORT"

        try:
            df = fetch_intraday(f"{coin}/USDC:USDC", interval="15m", limit=60)
            cv = float(df["close"].pct_change().rolling(20).std().iloc[-1])
            if not np.isfinite(cv) or cv <= 0:
                raise ValueError(f"non-finite/non-positive cv: {cv}")
        except Exception as e:
            print(f"  {coin}: untracked position found, but couldn't compute cv to size "
                  f"SL/TP ({e}) -- retrying next cycle.")
            adopted.append({"coin": coin, "action": "sizing-failed"})
            continue

        sl_px, tp_px = compute_squeeze_trade_levels(entry_px, cv, direction)
        sl_px = broker.round_price(coin, sl_px)
        tp_px = broker.round_price(coin, tp_px)

        if not live:
            print(f"  [DRY RUN] {coin}: untracked position -- would place fresh squeeze-calibrated "
                  f"SL ${sl_px:,.6g} / TP ${tp_px:,.6g} now, no order sent.")
            adopted.append({"coin": coin, "action": "dry-run-preview"})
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

        try:
            sl_resp = _retry(lambda: broker.stop_loss(coin, not is_buy, sz, sl_px))
            sl_errors = _order_errors(sl_resp)
            if sl_errors:
                raise RuntimeError("; ".join(sl_errors))
        except Exception as e:
            print(f"  {coin}: untracked position found -- SL placement FAILED: {e}. "
                  f"Still unprotected, will retry next cycle.")
            adopted.append({"coin": coin, "action": "sl-failed"})
            continue
        sl_oids = _order_oids(sl_resp)
        sl_oid = sl_oids[0] if sl_oids else None

        tp_note, tp_oid = "", None
        try:
            tp_resp = _retry(lambda: broker.take_profit(coin, not is_buy, sz, tp_px))
            tp_oids = _order_oids(tp_resp)
            tp_oid = tp_oids[0] if tp_oids else None
        except Exception as e:
            tp_note = f" (TP attach failed, SL is still live: {e})"

        print(f"  {coin}: untracked position adopted -- fresh squeeze-calibrated SL "
              f"${sl_px:,.6g} / TP ${tp_px:,.6g} placed{tp_note}.")
        new_rows.append({
            "timestamp": datetime.now().isoformat(), "mode": "LIVE", "ticker": coin,
            "coin": coin, "direction": direction, "leverage": leverage,
            "entry_price": entry_px, "size": sz, "sl1": sl_px, "tp1": tp_px,
            "status": "TP_FAILED" if tp_note else "PLACED", "closed": False,
            "sl_oid": sl_oid, "tp_oid": tp_oid,
            "detail": f"adopted: untracked position (manual or external), squeeze SL/TP applied{tp_note}",
        })
        adopted.append({"coin": coin, "action": "protected"})

    if new_rows:
        _append_log(new_rows)
    return adopted


# ============================================================
# Entry placement
# ============================================================
def _process_ticker(plan, broker, mode, args, open_positions, resting_coins):
    ticker = plan["ticker"]
    coin = resolve_coin(ticker, broker)
    base_row = {"timestamp": datetime.now().isoformat(), "mode": mode, "ticker": ticker, "coin": coin,
                "direction": plan["direction"], "entry_price": plan["entry"], "sl1": plan["sl1"],
                "tp1": plan["tp1"], "conviction": plan["conviction"],
                "swing_score": plan["swing_score"], "day_score": plan["day_score"]}

    if coin is None:
        return {**base_row, "size": 0, "status": "SKIPPED", "detail": "no coin mapping"}
    if coin in open_positions:
        return {**base_row, "size": 0, "status": "SKIPPED", "detail": "position already open"}
    if coin in resting_coins:
        return {**base_row, "size": 0, "status": "SKIPPED", "detail": "already has a resting entry"}

    is_buy = plan["direction"] == "LONG"
    equity = broker.get_equity()
    # vol_scale (see generate_momentum_signals()) only damps how much ABOVE
    # MIN_LEVERAGE conviction can push -- never lets a volatile coin's
    # leverage fall below MIN_LEVERAGE itself, which exists for its own
    # margin-floor reason (see that constant's comment) unrelated to
    # volatility.
    vol_scale = plan.get("vol_scale", 1.0)
    leverage = round(MIN_LEVERAGE + plan["conviction"] * vol_scale * (MAX_LEVERAGE - MIN_LEVERAGE), 1)
    stop_pct = abs(plan["entry"] - plan["sl1"]) / plan["entry"]
    shares, _ = calc_position_size(equity, plan["entry"], stop_pct, leverage,
                                    max_risk_pct=MAX_RISK_PCT, max_position_pct=MAX_POSITION_PCT)
    sz = broker.round_size(coin, shares)
    if sz <= 0:
        return {**base_row, "size": 0, "status": "SKIPPED", "detail": "size rounds to 0"}

    tolerant_entry_px = plan["entry"] * (1 + ENTRY_PRICE_TOLERANCE if is_buy else 1 - ENTRY_PRICE_TOLERANCE)
    notional = sz * tolerant_entry_px
    if notional < MIN_TRADE_NOTIONAL_FLOOR:
        return {**base_row, "size": 0, "status": "SKIPPED",
                "detail": f"notional ${notional:.2f} below ${MIN_TRADE_NOTIONAL_FLOOR:.0f} floor"}
    margin = notional / leverage
    if margin < MIN_TRADE_MARGIN_FLOOR:
        return {**base_row, "size": 0, "status": "SKIPPED",
                "detail": f"margin ${margin:.2f} below ${MIN_TRADE_MARGIN_FLOOR:.0f} floor"}

    print(f"\n  {ticker} ({coin})  {plan['direction']}  {leverage}x  size={sz}  "
          f"entry~${plan['entry']:,.6g}  sl1=${plan['sl1']:,.6g}  tp1=${plan['tp1']:,.6g}  "
          f"conviction={plan['conviction']:.2f} (swing={plan['swing_score']:.0f} day={plan['day_score']:.0f})")

    status, detail, sl_oid = "DRY_RUN", "no order sent", None
    if args.live:
        try:
            broker.set_leverage(coin, leverage)
            entry_resp = _retry(lambda: broker.bracket_entry(coin, is_buy, sz, tolerant_entry_px, plan["sl1"]))
            errors = _order_errors(entry_resp)
            if errors:
                raise RuntimeError("; ".join(errors))
            # Same sl_oid-capture fix as 30_live_executor.py: the grouped
            # "normalTpsl" response only echoes the entry leg's own status,
            # never the SL's -- recover it from whatever's newly resting
            # for this coin that isn't the entry's own oid (this coin had
            # zero resting orders before this call, checked above).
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
            send_alert(f"[momentum] {ticker} ({coin}): entry+SL bracket FAILED to place: {e}")
        else:
            status, detail = "PENDING", str(entry_resp)
            print(f"  -> GTC entry+SL bracket submitted (cancelled if unfilled after "
                  f"{STALE_ENTRY_MINUTES}min).")
            send_alert(f"[momentum] {ticker} ({coin}): {plan['direction']} opened, {leverage}x, "
                       f"entry~${plan['entry']:,.6g}, sl=${plan['sl1']:,.6g}")

    return {**base_row, "size": sz, "leverage": leverage, "status": status, "detail": detail, "sl_oid": sl_oid}


# ============================================================
# Main cycle
# ============================================================
def run_once(broker, args, mode):
    print("=" * 70)
    print(f"  SCRIPT 48 — MOMENTUM/EXHAUSTION EXECUTOR  [{mode}]")
    print(f"  {datetime.now():%Y-%m-%d %H:%M}")
    if args.live:
        print("  !! LIVE MODE — real orders will be sent to Hyperliquid.")
    else:
        print("  DRY RUN — no orders will be sent. Pass --live to actually trade.")
    print("=" * 70)

    equity = broker.get_equity()
    open_positions = broker.get_open_positions()
    try:
        open_orders = broker.get_open_orders()
    except Exception:
        open_orders = []
    resting_coins = {o.get("coin") for o in open_orders}
    print(f"\n  Account equity: ${equity:,.2f}")
    print(f"  Open positions: {list(open_positions.keys()) or 'none'}")
    print(f"  Resting entries: {list(resting_coins) or 'none'}")

    print("\n  Reconciling pending entries (filled -> attach TP, stale -> cancel)...")
    log_df, newly_filled = reconcile_pending_entries(broker, open_positions, resting_coins, live=args.live)
    for t in newly_filled:
        print(f"  {t['ticker']} ({t['coin']}) bracket filled — TP attached.")

    print("\n  Reconciling closed positions...")
    log_df, newly_closed = reconcile_closed(broker)
    for t in newly_closed:
        print(f"  {t['ticker']} ({t['coin']}) closed — exit~${t['exit_px']:,.6g}  pnl=${t['pnl']:+,.2f}")
    closed = log_df[(log_df["mode"] == "LIVE") & log_df["closed"]] if not log_df.empty else log_df
    if len(closed):
        wins = (closed["realized_pnl"].astype(float) > 0)
        print(f"  Live track record: {wins.mean():.1%} win rate  "
              f"({int(wins.sum())}/{len(closed)} closed trades)  "
              f"total pnl=${closed['realized_pnl'].astype(float).sum():+,.2f}")
    else:
        print("  No closed live trades yet.")

    print("\n  Checking for untracked positions (manual trades or anything else this "
          "wallet didn't log itself)...")
    adopted = adopt_untracked_positions(broker, open_positions, open_orders, live=args.live)
    if adopted:
        # A freshly-adopted coin's new SL/TP orders aren't in the pre-
        # adoption open_orders snapshot yet -- refetch before manage_
        # trailing_stops() runs so it sees them.
        open_positions = broker.get_open_positions()
        try:
            open_orders = broker.get_open_orders()
        except Exception:
            open_orders = []

    print("\n  Managing trailing stops (locking in gains as a move extends)...")
    manage_trailing_stops(broker, open_positions, live=args.live)

    state = _load_state()
    peak_equity = _withdrawal_adjusted_peak(broker, state)
    if peak_equity is None or equity > peak_equity:
        peak_equity = equity
    state["peak_equity"] = peak_equity
    _save_state(state)

    drawdown_pct = (1 - equity / peak_equity) if peak_equity > 0 else 0.0
    print(f"  Peak equity: ${peak_equity:,.2f}  (current drawdown: {drawdown_pct:.1%})")
    if drawdown_pct >= DRAWDOWN_KILL_SWITCH_PCT:
        print(f"\n  !! DRAWDOWN KILL SWITCH — equity ${equity:,.2f} is {drawdown_pct:.1%} below its "
              f"peak of ${peak_equity:,.2f} (>= {DRAWDOWN_KILL_SWITCH_PCT:.0%} threshold). "
              f"No new entries. Existing positions keep their live SL. Resumes automatically "
              f"once equity recovers back above {1-DRAWDOWN_KILL_SWITCH_PCT:.0%} of peak.")
        return

    print("\n  Scanning momentum screener (swing 4h + day 15m, dual-timeframe confirm)...")
    plans = generate_momentum_signals()
    plans = _filter_by_signal_persistence(plans, open_positions)
    if not plans:
        print("\n  No actionable trades this cycle.")
        return

    print(f"\n  {len(plans)} actionable plan(s):")
    log_rows = []
    for plan in sorted(plans, key=lambda x: -x["conviction"]):
        if mode == "LIVE" and plan["conviction"] >= _r30.HIGH_CONVICTION_ALERT_THRESHOLD:
            send_alert(f"HIGH CONVICTION ({plan['conviction']:.0%}) [momentum] {plan['ticker']}: "
                       f"{plan['direction']}  entry~${plan['entry']:,.6g}  "
                       f"sl=${plan['sl1']:,.6g}  tp1=${plan['tp1']:,.6g}")
        try:
            log_rows.append(_process_ticker(plan, broker, mode, args, open_positions, resting_coins))
        except Exception as e:
            print(f"  {plan['ticker']}: unexpected ERROR, skipping this ticker only — {e}")
            log_rows.append({"timestamp": datetime.now().isoformat(), "mode": mode, "ticker": plan["ticker"],
                              "coin": None, "direction": plan.get("direction"), "size": 0,
                              "status": "ERROR", "detail": f"unexpected error: {e}"})

    _append_log(log_rows)
    print(f"\n  Logged {len(log_rows)} row(s) to {LOG_PATH}")
    print("\nMomentum executor run complete.")


def main():
    p = argparse.ArgumentParser(description="Script 48 — Momentum/Exhaustion Live Executor (fast tier)")
    p.add_argument("--live", action="store_true",
                    help="Actually place orders. Without this flag, dry-run only.")
    p.add_argument("--loop", action="store_true", help="Run forever instead of once.")
    p.add_argument("--interval", type=int, default=3, metavar="MINUTES",
                    help="Minutes between checks in --loop mode (default 3 -- was 10, "
                         "tightened since this trades momentum: a setup can fade within "
                         "minutes, and checking only every 10 means missing it entirely. "
                         "Fresh data every call regardless of interval (Script 27's screener "
                         "bypasses its own cache by design), and a full scan only takes "
                         "~12-15s, so 3 min leaves plenty of headroom before the next check. "
                         "Watch for urllib3 'connection pool full' warnings if you push this "
                         "even lower -- that's the practical floor, not the API's own rate "
                         "limit.")
    p.add_argument("--profile", default="momentum", metavar="PROFILE",
                    help="Which wallet to trade (default momentum, its own dedicated "
                         "wallet). Pass e.g. --profile aggressive to run this strategy "
                         "on the aggressive wallet instead -- any profile HyperliquidBroker "
                         "recognizes works. Logs to <profile>_orders_log.csv and tracks "
                         "peak equity in <profile>_momentum_state.json, so no two profiles "
                         "ever share records. NEVER run this against a profile that "
                         "30_live_executor.py is ALSO --live --loop'ing at the same time "
                         "unless you intend two independent strategies racing on one "
                         "account (same risk as two momentum processes on one wallet, see "
                         "2026-07-18's incident) -- that's a deliberate choice, not a "
                         "default one.")
    args = p.parse_args()
    mode = "LIVE" if args.live else "DRY_RUN"

    if args.profile != "momentum":
        global LOG_PATH, STATE_PATH, SIGNAL_STREAK_STATE_PATH
        LOG_PATH = os.path.join(SUITE_DIR, f"{args.profile}_orders_log.csv")
        STATE_PATH = os.path.join(SUITE_DIR, f"{args.profile}_momentum_state.json")
        SIGNAL_STREAK_STATE_PATH = os.path.join(SUITE_DIR, f"{args.profile}_momentum_signal_streak_state.json")

    from hyperliquid_broker import HyperliquidBroker
    broker = HyperliquidBroker(profile=args.profile)

    if not args.loop:
        run_once(broker, args, mode)
        return

    print(f"[48] Continuous mode — checking every {args.interval} minute(s). Ctrl+C to stop.\n")
    while True:
        try:
            run_once(broker, args, mode)
        except Exception:
            print(f"\n[48] Iteration failed, will retry next cycle:\n{traceback.format_exc()}")
        next_run = datetime.now().timestamp() + args.interval * 60
        print(f"\n[48] Sleeping {args.interval} min — next check at "
              f"{datetime.fromtimestamp(next_run):%Y-%m-%d %H:%M}")
        try:
            time.sleep(args.interval * 60)
        except KeyboardInterrupt:
            print("\n[48] Stopped.")
            break


if __name__ == "__main__":
    main()
