"""
================================================================
MA Cross — simple moving-average crossover signal (SMA10/SMA30)
================================================================
2026-09-30, explicit user request: "add ma_cross as a trading option
similar to momentum or mean revert". MA_Cross already existed as one of
16_backtesting.py's 7 backtested strategies (strat_ma_crossover(),
fast=10/slow=30 SMA) and was ALREADY partially live -- 62_strategy_
selector.py walk-forward-validates it per ticker and, when it beats the
default, 17_trade_planner.py's generate_plan() silently swaps it in for
that ticker's MEANREVERT signal via a cache-read override. That's a
passive, single-ticker mechanism buried inside another strategy, not a
real live signal generator scanning the universe -- this module is that:
an explicit, universe-wide crossover scanner, wired into the MOMENTUM
execution pipeline (see 30_live_executor.py's own wiring comment) the
same way majors_breakout.py's scan_daily_breakout()/scan_majors_
breakout() already are -- a new signal_type ("ma_cross"), not a new
top-level strategy. Reuses momentum's existing tranche/ratchet/sizing/
cadence/allocator/concentration-cap machinery rather than forking a
second copy of it (see 30_live_executor.py's own _dedupe_cross_strategy_
same_ticker_candidates()/_cap_same_direction_concentration() docstrings
for what duplicating that kind of plumbing has already cost this
codebase, twice).

FAST/SLOW periods (10/30) deliberately match strat_ma_crossover()'s own
defaults exactly, not re-tuned here -- that's the version 62_strategy_
selector.py's walk-forward bootstrap has actually been testing per
ticker (SOL's biggest full-sample return came from it, per that script's
own docstring). Inventing different periods here would make this module
an untested variant wearing the validated one's name.

Daily bars, same as scan_daily_breakout() -- MA_Cross is in
16_backtesting.BAR_AGNOSTIC_STRATEGIES (bar-count windows only, no
time-tuned internals), so daily is a safe, simple, consistent choice.

Only fires on a FRESH cross (fast MA flipped sides vs the prior closed
bar), not "currently on this side" -- continuous re-signaling every
cycle while already crossed would just keep re-proposing the same trade
into whatever "already open"/"already resting" checks catch it
downstream, pure noise, no new information. No minimum-separation filter
beyond that (unlike this module's z-score-based signals) -- the
validated backtest itself has none; whipsaw is a real, known risk of
this style of signal and is deliberately not additionally filtered here,
since doing so would make this an untested variant of what was actually
validated. Revisit with real ma_cross trade data if whipsaw turns out to
be a real live problem.
================================================================
"""

import pandas as pd

from data_loader import fetch_intraday_parallel

MA_CROSS_FAST_PERIOD = 10     # matches 16_backtesting.strat_ma_crossover()'s own default exactly
MA_CROSS_SLOW_PERIOD = 30     # matches 16_backtesting.strat_ma_crossover()'s own default exactly
MA_CROSS_HISTORY_BARS = 120   # comfortably > slow period + freshness buffer -- same convention
                                # as majors_breakout.DAILY_BREAKOUT_HISTORY_BARS
MA_CROSS_VOL_WINDOW = 20       # rolling daily-return-stdev window for stop sizing -- this
                                # signal has no single "triggering return" the way a z-score
                                # breakout does (it's a state flip, not a magnitude), so the
                                # stop is sized off recent realized vol instead
MA_CROSS_STOP_VOL_MULT = 1.5   # stop_pct = clip(vol * this, 1%, 5%) -- same 1-5% cap
                                # convention as majors_breakout.py's other signals
MA_CROSS_TP_MULT = 1.7         # same TP:SL asymmetry convention as majors_breakout.py's
                                # _compute_breakout()/_compute_daily_breakout()
MA_CROSS_CONVICTION_BASE = 0.55   # matches BREAKOUT_CONVICTION_BASE/DAILY_BREAKOUT_
                                    # CONVICTION_BASE's own base level
MA_CROSS_CONVICTION_SEPARATION_SCALE = 20.0   # conviction = base + this * (MA gap as a
                                                # fraction of the slow MA) -- picked by feel
                                                # (this module's usual honesty), not backtested
                                                # separately from the underlying crossover signal


def scan_ma_cross(tickers: dict) -> list:
    """tickers: {name: exchange_symbol}, same shape scan_daily_breakout()
    takes -- pass the full scanned momentum universe. Returns a list of
    plan dicts (one per ticker with a FRESH cross this cycle), same shape
    scan_daily_breakout() returns so 30_live_executor.py's wiring loop
    can treat both identically."""
    intraday = fetch_intraday_parallel(tickers, interval="1d",
                                        limit=MA_CROSS_HISTORY_BARS,
                                        use_cache=True, verbose=False)
    plans = []
    for name, df in intraday.items():
        sig = _compute_ma_cross(name, df)
        if sig is not None:
            plans.append(sig)
    return plans


def _compute_ma_cross(name: str, df: pd.DataFrame):
    close = df["close"]
    if len(close) < MA_CROSS_SLOW_PERIOD + 5:
        return None

    # Exclude today's still-forming bar -- same "only judge finished bars"
    # convention majors_breakout.py's other signals use. closed_close's
    # last value is the most recent bar whose close actually happened;
    # close.iloc[-1] (live/current price) is used only for the entry itself.
    closed_close = close.iloc[:-1]
    if len(closed_close) < MA_CROSS_SLOW_PERIOD + 2:
        return None

    ma_fast = closed_close.rolling(MA_CROSS_FAST_PERIOD).mean()
    ma_slow = closed_close.rolling(MA_CROSS_SLOW_PERIOD).mean()
    if (pd.isna(ma_fast.iloc[-1]) or pd.isna(ma_slow.iloc[-1])
            or pd.isna(ma_fast.iloc[-2]) or pd.isna(ma_slow.iloc[-2])):
        return None

    # Three-state (+1/-1/0), matching 16_backtesting.strat_ma_crossover()'s
    # own signal exactly (sig[i] = +1/-1/0, never just a boolean) -- a
    # naive "fast > slow" boolean can't tell "equal -> below" apart from
    # "below -> below" (both read as False == False, no change), which
    # would silently miss a genuine down-cross whenever the two MAs pass
    # through an exact tie first. Real market data ties are rare but not
    # impossible (thin books, illiquid names); this is correct either way.
    def _cross_state(fast_val, slow_val):
        if fast_val > slow_val:
            return 1
        if fast_val < slow_val:
            return -1
        return 0

    now_state = _cross_state(ma_fast.iloc[-1], ma_slow.iloc[-1])
    prev_state = _cross_state(ma_fast.iloc[-2], ma_slow.iloc[-2])
    if now_state == 0 or now_state == prev_state:
        return None   # no fresh, decisive cross on the last closed bar --
                       # either still tied, or already settled in this state

    direction = "LONG" if now_state == 1 else "SHORT"
    price = float(close.iloc[-1])

    daily_returns = closed_close.pct_change()
    std_val = daily_returns.tail(MA_CROSS_VOL_WINDOW).std()
    vol = float(std_val) if pd.notna(std_val) else 0.0
    stop_pct = min(max(vol * MA_CROSS_STOP_VOL_MULT, 0.01), 0.05)
    if direction == "LONG":
        sl, tp = price * (1 - stop_pct), price * (1 + stop_pct * MA_CROSS_TP_MULT)
    else:
        sl, tp = price * (1 + stop_pct), price * (1 - stop_pct * MA_CROSS_TP_MULT)

    sep_pct = abs(ma_fast.iloc[-1] - ma_slow.iloc[-1]) / ma_slow.iloc[-1]
    conviction = min(1.0, MA_CROSS_CONVICTION_BASE + MA_CROSS_CONVICTION_SEPARATION_SCALE * sep_pct)

    return {"ticker": name, "direction": direction, "entry": price, "sl1": sl, "tp1": tp,
            "conviction": conviction, "swing_score": None, "day_score": None,
            "signal_type": "ma_cross", "ma_fast": float(ma_fast.iloc[-1]), "ma_slow": float(ma_slow.iloc[-1])}
