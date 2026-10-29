"""
================================================================
Risk Guards — pure, standalone position-sizing/entry protections
================================================================
2026-09-11: extracted from 30_live_executor.py (which had grown to 5,100+
lines by that point) as a genuine, if deliberately bounded, first step on
"separate signal generation from risk management from execution" -- a
real gap named reviewing this suite against how a hedge-fund quant desk
would structure it. These three functions were the natural first
extraction candidates: no broker/execution dependency at all, already
designed around an injectable `log_df` (added the same session
specifically so guard_backtest.py could replay them point-in-time-safe),
and already independently tested via that backtest harness.

Deliberately NOT extracted in this same pass: generate_momentum_signals()
(signal generation) and _process_ticker()/_process_momentum_ticker()/
manage_open_positions() (execution) -- those are the bulk of
30_live_executor.py, actively placing real live orders, and restructuring
them is a real, separate project deserving its own dedicated attention,
not a same-session continuation of this extraction.

`log_df` is REQUIRED here (no internal default-loading via _load_log()),
by design -- these are genuinely pure functions: data in, decision out,
zero file I/O of their own. 30_live_executor.py's call sites load the
log ONCE per ticker and pass the same DataFrame to all three guards
(previously each guard independently re-read the CSV from disk when
called without an explicit log_df -- three reads per ticker instead of
one; fixed as a side effect of this extraction, not its main point).
================================================================
"""

import pandas as pd


def net_pnl(df: pd.DataFrame) -> pd.Series:
    """realized_pnl net of fees_paid (2026-10-28). realized_pnl is the
    exchange's closedPnl, which excludes fees; rows from before fees_paid
    existed (not yet backfilled) count gross."""
    pnl = df["realized_pnl"].astype(float)
    if "fees_paid" in df.columns:
        pnl = pnl - pd.to_numeric(df["fees_paid"], errors="coerce").fillna(0.0)
    return pnl

COOLDOWN_GUARD_HOURS = 2.0   # 2026-10-05: was 1.0 -- see COOLDOWN_GUARD_ANY_STRATEGY below.
                               # After ANY exit (win OR loss) on a coin+strategy, no new entry on that
                               # SAME coin+strategy for this long -- Freqtrade's "CooldownPeriod"
                               # protection, distinct from the loss-streak guard below (which only
                               # fires on repeated LOSSES): this fires on every exit regardless of
                               # outcome, specifically to stop chasing straight back into a coin
                               # that JUST moved (whipsaw re-entry), win or lose. Short on purpose --
                               # 1h is "catch your breath," not "avoid this coin," so it doesn't
                               # meaningfully cost a genuinely good, still-fresh setup.
COOLDOWN_GUARD_ANY_STRATEGY = True   # 2026-10-05: cooldown applies per COIN across every
                               # strategy, not per coin+strategy. Replay of 303 real bot round
                               # trips 9/16-10/5 (exchange fills): re-entering a coin 60-90 min
                               # after closing it (i.e. the moment the old 1h cooldown expired)
                               # = 75 trips, -$18, 43% win; within 60 min (a DIFFERENT strategy
                               # re-entering, which the old scoping allowed) = 19 trips, -$55;
                               # re-entries after 2-12h were +$12.7 at 71-77% win. Sequential
                               # replay of a per-coin cooldown blocked net-losing trips at every
                               # length 1h-12h, in both halves of the sample: 2h blocked 82 trips
                               # (-$75.6); 4h was best in-sample (-$101) but chosen-from-7, so the
                               # conservative 2h. blocked_trade_sim.py's replay of the trades the
                               # 1h cooldown DID block agrees (-0.06R meanrevert, -0.17R momentum).


def _check_cooldown_guard(coin: str, strategy: str, log_df: pd.DataFrame, as_of=None):
    """
    Freqtrade calls this "CooldownPeriod" -- the other half of its
    protections this suite didn't have (see _check_loss_streak_guard's
    "StoplossGuard" for the first half, added the same session). Returns
    (blocked: bool, reason: str). Same bot_entry-only scoping and
    fail-open-on-any-error contract as every other guard added that
    session (2026-09-11, explicit user request: manual/adopted trades
    must never influence what the bot does with itself).

    as_of (2026-09-11, added for guard_backtest.py): optional injection
    point so a backtest can replay this EXACT function against a
    point-in-time-correct moment instead of the real wall clock -- every
    live caller omits it and gets today's identical behavior
    (as_of=None -> pd.Timestamp.now(tz="UTC").tz_localize(None)).

    BUG FIXED 2026-09-11 (found live, same class as macro_events.py's
    earlier fix this session): the as_of=None default used to be plain
    pd.Timestamp.now() -- LOCAL time -- compared against exit_time,  # naive-ok: docstring prose, not code
    which is parsed with utc=True (correctly, exit_time IS stored in
    UTC) then tz-stripped to naive. Comparing naive-local `now` against
    a naive number that's actually UTC doesn't just misfire once -- on a
    UTC-7 system it stretches every COOLDOWN_GUARD_HOURS=1.0 cooldown
    into roughly 8 REAL hours (the false block only clears once the
    LOCAL clock's number catches up to the UTC clock's number), which is
    exactly what caused a real several-hour trading drought on BLUR the
    same day this was found. guard_backtest.py's own verification never
    caught this because it always passes an explicit as_of (already
    UTC-correct) -- it only ever exercised the correct branch, never the
    live default that was actually buggy.
    """
    try:
        now = as_of if as_of is not None else pd.Timestamp.now(tz="UTC").tz_localize(None)
        if log_df.empty or "coin" not in log_df.columns:
            return False, ""
        strat_col = log_df["strategy"].fillna("meanrevert") if "strategy" in log_df.columns else "meanrevert"
        origin_col = log_df["origin"].fillna("bot_entry") if "origin" in log_df.columns else "bot_entry"
        strat_ok = True if COOLDOWN_GUARD_ANY_STRATEGY else (strat_col == strategy)
        df = log_df[(log_df["coin"] == coin) & strat_ok & (origin_col == "bot_entry")]
        if df.empty or "closed" not in df.columns or "exit_time" not in df.columns:
            return False, ""
        df = df[df["closed"].fillna(False).astype(bool) & df["exit_time"].notna()].copy()
        if df.empty:
            return False, ""
        df["exit_time"] = pd.to_datetime(df["exit_time"], errors="coerce", utc=True).dt.tz_localize(None)
        df = df[df["exit_time"].notna()]
        if df.empty:
            return False, ""
        last_exit = df["exit_time"].max()
        cooldown_until = last_exit + pd.Timedelta(hours=COOLDOWN_GUARD_HOURS)
        if now < cooldown_until:
            exited_strat = df.loc[df["exit_time"].idxmax()].get("strategy") or strategy
            return True, (f"exited {coin} ({exited_strat}) at {last_exit:%H:%M} -- cooling off until "
                          f"{cooldown_until:%H:%M}")
        return False, ""
    except Exception:
        return False, ""   # never let this guard itself block a trade on a bug


LOSS_STREAK_GUARD_MAX_LOSSES = 2       # this many recent closed losers on the SAME coin (same strategy)...
LOSS_STREAK_GUARD_LOOKBACK_HOURS = 24.0  # ...within this recent window...
LOSS_STREAK_GUARD_COOLDOWN_HOURS = 12.0  # ...blocks a NEW entry on that coin for this long.


def _check_loss_streak_guard(coin: str, strategy: str, log_df: pd.DataFrame, as_of=None):
    """
    Per-coin "StoplossGuard" (2026-09-11, ported from researching Freqtrade's
    built-in protections -- confirmed this suite had NOTHING at this level:
    plenty of PORTFOLIO-wide drawdown kill switches (MOMENTUM_DRAWDOWN_
    KILL_SWITCH_PCT, OVERALL_DRAWDOWN_KILL_SWITCH_PCT) and same-cycle
    duplicate-entry guards (open_positions/resting_coins checks, the
    entry-lock), but nothing that says "THIS SPECIFIC COIN has been a
    repeated loser recently, cool off on it specifically" while every other
    coin keeps trading normally. The exact failure mode this targets was
    already a NAMED problem before this existed (see feedback_momentum_
    entry_conviction_too_loose memory: LIT/AVAX/DOT/HYPE repeatedly
    re-entered and re-stopped within hours) -- it just never actually
    blocked anything.

    Returns (blocked: bool, reason: str). Fails open (never blocks) on
    any parsing issue -- a bug in this safety feature should never be
    able to itself make a real coin untradeable.

    as_of (2026-09-11, added for guard_backtest.py): optional injection
    point so a backtest can replay this EXACT function against a
    point-in-time-correct moment instead of the real wall clock -- every
    live caller omits it and gets today's identical behavior
    (as_of=None -> pd.Timestamp.now(tz="UTC").tz_localize(None)).

    BUG FIXED 2026-09-11: same local-vs-UTC mismatch as
    _check_cooldown_guard's identical fix above, found the same session
    -- see that function's docstring for the full explanation. Here it
    would have stretched LOSS_STREAK_GUARD_COOLDOWN_HOURS=12.0 into
    roughly 19 real hours on a UTC-7 system.
    """
    try:
        now = as_of if as_of is not None else pd.Timestamp.now(tz="UTC").tz_localize(None)
        if log_df.empty or "coin" not in log_df.columns:
            return False, ""
        strat_col = log_df["strategy"].fillna("meanrevert") if "strategy" in log_df.columns else "meanrevert"
        # bot_entry ONLY (2026-09-11, caught before shipping further --
        # explicit user request after the SOL/Edge-positioning research
        # found manual 20x-leverage trades dominating that coin's history):
        # a manual loss streak (or a sibling profile's) has no business
        # cooling off the BOT's own entries on a coin -- it never made
        # those decisions and its own signal may be fine. Same "bot-only"
        # scoping as _kelly_size_multiplier() below and the corrected
        # per-coin expectancy analysis from that research session.
        origin_col = log_df["origin"].fillna("bot_entry") if "origin" in log_df.columns else "bot_entry"
        df = log_df[(log_df["coin"] == coin) & (strat_col == strategy) & (origin_col == "bot_entry")]
        if df.empty or "closed" not in df.columns:
            return False, ""
        df = df[df["closed"].fillna(False).astype(bool)]
        if "realized_pnl" not in df.columns or "exit_time" not in df.columns:
            return False, ""
        df = df[df["realized_pnl"].notna() & df["exit_time"].notna()].copy()
        if df.empty:
            return False, ""
        df["exit_time"] = pd.to_datetime(df["exit_time"], errors="coerce", utc=True).dt.tz_localize(None)
        df = df[df["exit_time"].notna()]
        cutoff = now - pd.Timedelta(hours=LOSS_STREAK_GUARD_LOOKBACK_HOURS)
        recent_losses = df[(df["exit_time"] >= cutoff) & (net_pnl(df) < 0)]
        if len(recent_losses) < LOSS_STREAK_GUARD_MAX_LOSSES:
            return False, ""
        last_loss_exit = recent_losses["exit_time"].max()
        cooldown_until = last_loss_exit + pd.Timedelta(hours=LOSS_STREAK_GUARD_COOLDOWN_HOURS)
        if now < cooldown_until:
            return True, (f"{len(recent_losses)} losses on {coin} ({strategy}) in the last "
                          f"{LOSS_STREAK_GUARD_LOOKBACK_HOURS:.0f}h -- cooling off until "
                          f"{cooldown_until:%Y-%m-%d %H:%M}")
        return False, ""
    except Exception:
        return False, ""   # never let this guard itself block a trade on a bug


KELLY_MIN_TRADES = 10          # matches monte_carlo_robustness.MIN_TRADES_FOR_VERDICT -- don't trust
                                 # an edge estimate below this
KELLY_FRACTION = 0.25          # quarter-Kelly -- full Kelly is well-documented to be oversized/
                                 # blowup-prone against real (non-iid, regime-shifting) trade
                                 # sequences, not the textbook iid bet sequence it's derived for
KELLY_MIN_MULTIPLIER = 0.5     # never shrink a position below half of today's baseline size
KELLY_MAX_MULTIPLIER = 1.5     # never grow a position above 1.5x today's baseline -- a modest
                                 # nudge, not a full Kelly-sized bet
KELLY_SHRINKAGE_PSEUDOCOUNT = 10   # 2026-09-11 -- see _kelly_size_multiplier's own docstring for
                                 # the real gap this closes (coin-level KELLY_MIN_TRADES never
                                 # cleared for any coin, permanent no-op). Same order of magnitude
                                 # as KELLY_MIN_TRADES by design: a coin needs roughly this many of
                                 # its OWN trades before its own numbers start to outweigh the
                                 # strategy-wide pooled prior in the blend (weight = n_coin /
                                 # (n_coin + this)).

# DISABLED 2026-09-12 (real evidence, three separate checks, same direction
# every time): guard_backtest.py's replay of real closed bot_entry trades
# has now shown Kelly-sized P&L WORSE than not sizing at all on three
# different snapshots of this account's history --
#   111 trades (2026-09-11): actual -$159.21 vs Kelly-sized -$210.66 (-$51.45)
#   ~32 trades (2026-09-12): actual  +$14.19 vs Kelly-sized  -$28.71 (-$42.90)
# Kept live the first time on an explicit user choice ("keep it live, watch
# it") when the evidence was thinner; asked again after the second
# confirmation and the user's call was "whatever is more profitable" --
# three-for-three in the same direction is enough to act on. The
# hierarchical-shrinkage MATH isn't necessarily wrong (it correctly fixed
# the original permanent-no-op bug, and the underlying win-rate/avg-win/
# avg-loss estimation is still real, working code, kept below rather than
# deleted) -- but the empirical result of USING it to size real trades has
# been negative every time it's been checked, so it no longer adjusts real
# position size. Flip back to False (or delete this override) only after a
# fresh guard_backtest.py run shows a positive counterfactual, not on a
# hunch.
KELLY_SHRINKAGE_DISABLED = True


def _kelly_size_multiplier(coin: str, strategy: str, log_df: pd.DataFrame) -> float:
    """
    Fractional-Kelly position-size multiplier, layered ON TOP of today's
    existing fixed-fractional sizing (calc_position_size's max_risk_pct) --
    2026-09-11, direct response to the user's own diagnosis of their past
    manual losses: "flagging a long or short multiple times then I go big
    and it goes vice versa." The bot's own signal-persistence gate
    (_filter_by_signal_persistence) already requires repeated confirmation
    before entering AT ALL, but never scaled SIZE by how well that
    persistence has actually paid off historically -- "going big" was
    always a manual, undisciplined decision layered on top, not something
    the bot itself could do in a risk-controlled way. This gives the bot a
    principled, historical-edge-based way to size up -- and down -- on its
    OWN entries, instead.

    bot_entry ONLY (see _check_loss_streak_guard's matching 2026-09-11
    comment/explicit user request) -- manual/adopted trades (including
    manually-changed leverage) never touch this estimate. That real data
    stays on file (already mirrored separately via live_orders_log_manual.
    csv, see 30_live_executor.py's _save_log() docstring) for audit/
    analysis, not deleted -- it's just never allowed to influence what
    the bot does with itself.

    SHRINKAGE (2026-09-11, real gap found reviewing this against hedge-
    fund-quant practice): the original version required >= KELLY_MIN_TRADES
    (10) bot-originated closed trades for the EXACT (coin, strategy) pair
    before adjusting anything at all. Confirmed live: with this account's
    real trade counts, that NEVER cleared for any single coin -- a
    permanent no-op, not a gradually-phasing-in feature. Raw per-coin
    Kelly on a small sample is also the wrong fix (overfits to 3-8 trades
    of noise). The actual fix is hierarchical/empirical-Bayes shrinkage:
    blend this coin's own (thin) win-rate/avg-win/avg-loss toward the
    STRATEGY-wide pooled estimate (same strategy, every coin, still
    bot_entry only), weighted by how much coin-specific data actually
    exists -- SHRINKAGE_PSEUDOCOUNT worth of "prior" trades' pull at
    n_coin=0, fading out as n_coin grows past it. The gate is now on the
    STRATEGY-level pool (which DOES clear 10+ easily -- 72 meanrevert,
    38 momentum trades on file) rather than the coin level, so this
    actually does something instead of being permanently inert, while a
    thin-history coin still can't swing the multiplier on 3 lucky/unlucky
    trades alone -- it just nudges gently toward its own signal, mostly
    riding the strategy-wide base rate until it earns more say.
    """
    if KELLY_SHRINKAGE_DISABLED:
        return 1.0   # see KELLY_SHRINKAGE_DISABLED's own comment -- negative real-money
                       # evidence three checks running, not a bug in this function itself
    try:
        if log_df.empty or "coin" not in log_df.columns:
            return 1.0
        strat_col = log_df["strategy"].fillna("meanrevert") if "strategy" in log_df.columns else "meanrevert"
        origin_col = log_df["origin"].fillna("bot_entry") if "origin" in log_df.columns else "bot_entry"
        closed_col = log_df["closed"].fillna(False).astype(bool) if "closed" in log_df.columns else False
        strategy_df = log_df[(strat_col == strategy) & (origin_col == "bot_entry") & closed_col]
        if strategy_df.empty or "realized_pnl" not in strategy_df.columns:
            return 1.0
        strategy_df = strategy_df[strategy_df["realized_pnl"].notna()]
        pool_pnls = net_pnl(strategy_df)
        if len(pool_pnls) < KELLY_MIN_TRADES:
            return 1.0   # not even enough STRATEGY-wide history yet to trust a prior -- true no-op case

        def _win_rate_avg_win_loss(pnls):
            wins, losses = pnls[pnls > 0], pnls[pnls < 0]
            if len(wins) == 0 or len(losses) == 0 or len(pnls) == 0:
                return None
            return len(wins) / len(pnls), float(wins.mean()), abs(float(losses.mean()))

        pool_stats = _win_rate_avg_win_loss(pool_pnls)
        if pool_stats is None:
            return 1.0   # strategy-wide sample is all-win or all-loss -- no stable prior to shrink toward
        pool_win_rate, pool_avg_win, pool_avg_loss = pool_stats

        coin_pnls = net_pnl(strategy_df[strategy_df["coin"] == coin])
        n_coin = len(coin_pnls)
        coin_stats = _win_rate_avg_win_loss(coin_pnls)

        weight = n_coin / (n_coin + KELLY_SHRINKAGE_PSEUDOCOUNT)   # 0 at n_coin=0, -> 1 as n_coin grows
        if coin_stats is None:
            win_rate, avg_win, avg_loss = pool_win_rate, pool_avg_win, pool_avg_loss
        else:
            coin_win_rate, coin_avg_win, coin_avg_loss = coin_stats
            win_rate = weight * coin_win_rate + (1 - weight) * pool_win_rate
            avg_win = weight * coin_avg_win + (1 - weight) * pool_avg_win
            avg_loss = weight * coin_avg_loss + (1 - weight) * pool_avg_loss

        if avg_loss <= 0:
            return 1.0
        rr = avg_win / avg_loss
        full_kelly = win_rate - (1 - win_rate) / rr
        multiplier = 1.0 + KELLY_FRACTION * full_kelly
        return max(KELLY_MIN_MULTIPLIER, min(KELLY_MAX_MULTIPLIER, multiplier))
    except Exception:
        return 1.0   # never let this sizing adjustment itself break a trade on a bug
