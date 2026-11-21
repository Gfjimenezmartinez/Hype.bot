"""
================================================================
Majors Breakout — absolute-move signal for BTC/ETH
================================================================
27_momentum_screener.py's EXPLOSIVE/EXHAUSTION scores are built entirely
from CROSS-SECTIONAL percentile ranks -- vol_z, accel, squeeze, funding,
all ranked against whatever ~50 coins get scanned THAT CYCLE, not
against a coin's own history (see that file's score_universe()). That
structurally under-rates BTC/ETH: they're lower-relative-volatility than
the small-caps this screener is full of (MET, CASHCAT, SAGA...), so even
a genuinely large NOMINAL move in BTC/ETH gets diluted to a mediocre
percentile rank the moment some alt moves around more that same cycle.

Confirmed live 2026-09-11 (the real incident this closes): BTC +3.3% /
ETH +6.7% inside about two hours, and NEITHER ever produced a single
EXPLOSIVE row on any scan the whole time -- checked directly against
live_orders_log.csv (zero BTC/ETH rows logged at all), not inferred.

This is a SEPARATE, self-referential check: judges BTC/ETH's OWN recent
N-bar return against their OWN rolling history of N-bar returns, not
against alts. Deliberately narrow-scope (MAJOR_TICKERS only) -- not
meant to replace or compete with the cross-sectional screener for the
rest of the universe, only to give BTC/ETH a fair shot they structurally
can't get there.

Real added risk, stated plainly: this is new exposure to majors'
whipsaws the account had been implicitly avoiding by relying entirely on
the alt-tuned screener. The caller (generate_momentum_signals() in
30_live_executor.py) is expected to run every candidate this module
produces through the SAME trend/chase-RSI/macro vetoes every other
momentum entry already gets -- this module only computes the raw
signal, it deliberately does not apply those itself (it has no access to
that shared veto state, and duplicating it here would risk the two
copies drifting out of sync).

----------------------------------------------------------------
scan_daily_breakout() -- 2026-09-22, the SAME self-referential idea
generalized to the FULL scanned universe, not just BTC/ETH. Real,
confirmed incident this closes: a broad alt rally the same day (BCH
+30%, NIL +26%, MINA +23%, UNI +19%, TIA +16%, ZRO +20%, PENGU +15%, 12+
tickers up double digits together) that the cross-sectional EXPLOSION
score almost entirely missed -- with everything moving together, no
single name stood out enough on the fast (15m) timeframe to clear the
dual-timeframe entry floor (BCH itself scored in the BOTTOM 9% of that
cycle's own day-timeframe ranking despite the +30% day). The fix isn't
"lower the cross-sectional bar" (that's a different, real risk -- see
this file's own BTC/ETH section above for why judging a coin against its
peers is the wrong yardstick during a broad move at all) -- it's this
module's existing answer, applied wider: judge each coin against its OWN
history instead.

Deliberately a SEPARATE function/window from the BTC/ETH signal above,
not a parameter on it: that one's 8-bar/15m (~2h) window is tuned to
catch a SHARP, SHORT-WINDOW spike (BTC's real 2026-09-21 pump). Replayed
directly against the alt-rally day above, NONE of those tickers cleared
BREAKOUT_ZSCORE_MIN on that 2h window (closest was UNI at 1.83) even
though every one of them was a genuine, rare move on its OWN trailing
DAILY-return distribution (BCH z=6.45, MINA z=4.15, TIA z=3.91, ZRO
z=3.42, NIL z=2.68, UNI z=2.55, PENGU z=2.96 -- all clearing
DAILY_BREAKOUT_ZSCORE_MIN, all volume-confirmed except MET, whose vol_z
of 0.10 correctly failed confirmation). A slow multi-hour grind and a
sharp spike are genuinely different shapes, not the same question at two
window lengths -- this is why they're two functions.

Unlike MAJOR_TICKERS, this one takes its ticker set from the caller
(pass the full scanned momentum universe) -- this module has no opinion
on scan scope for the general case, only for BTC/ETH specifically.
================================================================
"""

import numpy as np
import pandas as pd

import data_loader as dl
from data_loader import fetch_intraday_parallel
import factor_library

MAJOR_TICKERS = {"BTC": "BTC/USDC:USDC", "ETH": "ETH/USDC:USDC"}

# 15m bars -- 8 bars = 2h lookback for "how far did it just move".
BREAKOUT_RETURN_WINDOW_BARS = 8
# How far back to look when building "what's normal" for THIS coin's own
# N-bar returns -- 200 15m bars = ~50h, long enough to span a couple of
# real regime changes without being so long it goes stale.
BREAKOUT_HISTORY_BARS = 200
# z-score of the current N-bar return vs this coin's OWN trailing
# distribution of N-bar returns -- 2.5 is a genuinely rare move for a
# major judged against its own realized-vol distribution (not an alt's).
BREAKOUT_ZSCORE_MIN = 2.5
# Volume must also confirm -- a price move with no volume behind it is
# much more likely thin-book slippage than real flow.
BREAKOUT_VOLZ_MIN = 1.0
BREAKOUT_CONVICTION_BASE = 0.55


CASCADE_TICKER = "ETH"
CASCADE_SYMBOL = "ETH/USDC:USDC"
# 2026-09-11, user-requested ("liquidation map" / violent-spike-then-
# reverts question, "what can we do with this"). Backtested two opposite
# hypotheses on 6mo of real hourly bars before building either: FADING a
# statistically extreme (self-referential z-score, same math as the
# breakout scan above but on single 1h bars) move LOSES money on both
# BTC and ETH, every hold period tested (1/2/4/8h) -- the "dump then
# pump" intuition does not hold at this level of violence. The OPPOSITE
# (follow the extreme move, don't fade it) is where the real signal is,
# but ONLY on ETH -- BTC shows the opposite sign for continuation too, no
# cross-asset confirmation this time (unlike the 13:00 UTC fade). ETH
# 1h-hold continuation: n=74 cascades over 6mo, only 7% of bootstrap
# resamples came out net losing -- the strongest, most statistically
# credible NEW signal found this session. Deliberately ETH-only and
# 1h-only -- do NOT extend to BTC or other hold periods without
# separately backtesting each; they were checked and did NOT confirm.
CASCADE_ZSCORE_MIN = 3.0     # deliberately more extreme than BREAKOUT_ZSCORE_MIN
                              # above (2.5) -- a "cascade" is rarer/more violent
                              # than a plain breakout, backtested at this exact bar.
CASCADE_HISTORY_BARS = 60    # 1h bars -- only needs the ZSCORE_WINDOW(30) baseline
                              # plus buffer, far less than the breakout scan's 200.
CASCADE_ZSCORE_WINDOW = 30   # matches the backtest exactly
CASCADE_HOLD_HOURS = 1       # matches the backtested hold period exactly -- see
                              # manage_open_positions()'s matching unconditional
                              # time-stop for signal_type=="cascade_continuation".


def scan_eth_cascade_continuation():
    """Returns a single plan dict (or None) for ETH ONLY: if the last
    FULLY CLOSED hourly bar's own return is a statistical outlier vs
    ETH's own trailing 30-hour distribution (|z| >= CASCADE_ZSCORE_MIN),
    follow that same direction -- see the module-level comment above for
    why continuation, not fade, and why ETH-only. The bot's entry
    pipeline always needs a bracket SL/TP (no native "exit after N hours
    regardless" concept) -- this returns a WIDE SL (so it's not meant to
    be what normally exits the trade) and a TP sized off the backtested
    average edge; the actual, validated exit mechanism is the
    unconditional 1-hour time-stop in manage_open_positions(), not this
    SL/TP bracket, which exists only as a safety net for a move even more
    extreme than the one that triggered entry.
    """
    intraday = fetch_intraday_parallel({CASCADE_TICKER: CASCADE_SYMBOL}, interval="1h",
                                        limit=CASCADE_HISTORY_BARS, verbose=False)
    df = intraday.get(CASCADE_TICKER)
    if df is None or len(df) < CASCADE_ZSCORE_WINDOW + 5:
        return None

    close = df["close"]
    ret = close.pct_change()
    # Last row is the CURRENT, still-forming hour (ccxt includes the
    # in-progress candle) -- the cascade bar to judge is the one before
    # it, the last FULLY CLOSED hour, same convention as
    # daily_structure.check_breakout_confirmation()'s daily-candle logic.
    cascade_ret = ret.iloc[-2]
    baseline = ret.iloc[-(CASCADE_ZSCORE_WINDOW + 2):-2]
    if np.isnan(cascade_ret):
        return None
    # Shared with 27_momentum_screener.py's vol_z and this module's own
    # breakout_zscore via factor_library.py (2026-09-11).
    z = factor_library.zscore(cascade_ret, baseline.mean(), baseline.std())
    if z is None or abs(z) < CASCADE_ZSCORE_MIN:
        return None

    direction = "LONG" if cascade_ret > 0 else "SHORT"
    price = float(close.iloc[-1])   # current (forming-hour) price -- the real live anchor
    # Wide safety-net SL (backtest never used one -- this is a live-only
    # addition), modest TP off the backtested ~0.19%/trade average edge
    # scaled up for a meaningful R:R. Neither is the PRIMARY exit -- the
    # 1h time-stop is.
    sl_pct, tp_pct = 0.03, 0.008
    if direction == "LONG":
        sl, tp = price * (1 - sl_pct), price * (1 + tp_pct)
    else:
        sl, tp = price * (1 + sl_pct), price * (1 - tp_pct)

    return {"ticker": CASCADE_TICKER, "direction": direction, "entry": price, "sl1": sl, "tp1": tp,
            "conviction": 0.6, "swing_score": None, "day_score": None,
            "signal_type": "cascade_continuation", "cascade_zscore": z}


def scan_majors_breakout() -> list:
    """Returns a list of RAW candidate plan dicts (ticker/direction/entry/
    sl1/tp1/conviction/breakout_zscore/breakout_vol_z) for BTC/ETH ONLY,
    wherever the coin's own recent move clears BREAKOUT_ZSCORE_MIN against
    its own history with volume confirmation. No trend/chase/macro vetoes
    applied here -- see module docstring for why that's the caller's job."""
    intraday = fetch_intraday_parallel(MAJOR_TICKERS, interval="15m",
                                        limit=BREAKOUT_HISTORY_BARS, verbose=False)
    plans = []
    for name, df in intraday.items():
        sig = _compute_breakout(name, df)
        if sig is not None:
            plans.append(sig)
    return plans


def _compute_breakout(name: str, df: pd.DataFrame):
    close = df["close"]
    vol = df["volume"]
    if len(close) < BREAKOUT_RETURN_WINDOW_BARS + 20:
        return None

    # This coin's OWN rolling distribution of N-bar returns -- what
    # "normal" actually looks like for BTC/ETH specifically, not for the
    # alt-heavy scanned universe.
    n_bar_returns = close.pct_change(BREAKOUT_RETURN_WINDOW_BARS)
    hist = n_bar_returns.iloc[:-1]   # exclude the current, still-forming one
    current_return = float(n_bar_returns.iloc[-1])
    # Shared with 27_momentum_screener.py's vol_z and this module's own
    # cascade_zscore via factor_library.py (2026-09-11).
    z = factor_library.zscore(current_return, hist.mean(), hist.std())
    if z is None:
        return None

    _vz = factor_library.rolling_zscore_last(vol.iloc[:-1], 20)   # last CLOSED bar -- the forming one's volume is partial
    vol_z = _vz if _vz is not None else 0.0

    if abs(z) < BREAKOUT_ZSCORE_MIN or vol_z < BREAKOUT_VOLZ_MIN:
        return None

    direction = "LONG" if z > 0 else "SHORT"
    price = float(close.iloc[-1])
    # Stop/target scaled off THIS move's own size, capped to a sane 1-5%
    # range -- not reusing 17_trade_planner.py's compute_squeeze_trade_
    # levels() since that wants a "cv" (coefficient of variation) input
    # this module doesn't compute; kept simple and explicit here instead.
    stop_pct = min(max(abs(current_return) * 0.5, 0.01), 0.05)
    if direction == "LONG":
        sl, tp = price * (1 - stop_pct), price * (1 + stop_pct * 1.7)
    else:
        sl, tp = price * (1 + stop_pct), price * (1 - stop_pct * 1.7)

    conviction = min(1.0, BREAKOUT_CONVICTION_BASE + 0.1 * (abs(z) - BREAKOUT_ZSCORE_MIN))
    return {"ticker": name, "direction": direction, "entry": price, "sl1": sl, "tp1": tp,
            "conviction": conviction, "swing_score": None, "day_score": None,
            "signal_type": "major_breakout", "breakout_zscore": z, "breakout_vol_z": vol_z}


# See this module's own docstring ("scan_daily_breakout()") for the real
# 2026-09-22 alt-rally incident this section closes and why it's a
# separate window from the 2h signal above, not a parameter on it.
DAILY_BREAKOUT_HISTORY_BARS = 120   # ~120 days -- long enough to span several real regime
                                     # changes without going stale; this coin's OWN trailing
                                     # distribution the z-score below is judged against.
DAILY_BREAKOUT_ZSCORE_MIN = 2.5     # same convention/value as BREAKOUT_ZSCORE_MIN -- a
                                     # genuinely rare single DAILY move judged against this
                                     # coin's own trailing daily-return distribution.
DAILY_BREAKOUT_VOLZ_MIN = 1.0       # matches BREAKOUT_VOLZ_MIN
DAILY_BREAKOUT_CONVICTION_BASE = 0.55   # matches BREAKOUT_CONVICTION_BASE
DAILY_BREAKOUT_LONG_MIN_CLOSE_LOCATION = 0.7   # 2026-11-09 (user: "stop catching the top",
                                     # NXPC): a LONG breakout bar must close in the top 30% of its
DAILY_BREAKOUT_LONG_MAX_GIVEBACK = 0.05        # own high-low range AND within 5% of its high.
                                     # Replay, 519 daily-breakout longs on 75 Hyperliquid perps
                                     # 2025-01..2026-10 (live stop/1R/5-day rule, fees): the 136 that
                                     # fail either test averaged -0.19R (t=-2.9, negative in both
                                     # halves); the 383 kept +0.07R. NXPC 11/9 closed at 52% of its
                                     # range. Shorts: no consistent pattern, not filtered.
DAILY_BREAKOUT_MIN_KEPT = 0.5       # live price must still hold at least this fraction of
                                     # the breakout bar's move. 2026-10-22: the signal judges
                                     # YESTERDAY's closed bar, so it stayed "live" all day while
                                     # ALT gave back its whole +29% 10/21 breakout; the bot went
                                     # LONG at -22% and -30% from the first entry (and averaged
                                     # down) on a breakout that no longer existed.


DAILY_BREAKOUT_MAX_INTRADAY_RETRACE = 0.5   # see the intraday-reclaim block in _compute_daily_breakout()


def scan_daily_breakout(tickers: dict) -> list:
    """Returns RAW candidate plan dicts (same shape as scan_majors_
    breakout()'s) for every ticker in `tickers` whose most recently
    CLOSED daily bar clears DAILY_BREAKOUT_ZSCORE_MIN against its own
    trailing daily-return history, with volume confirmation. No trend/
    chase/macro vetoes applied here -- see module docstring, same as
    scan_majors_breakout().

    use_cache=True (fetch_intraday_parallel's own default is False,
    tuned for 5m/15m screening freshness where staleness would matter) --
    a daily bar is only stale by definition once every 24h, so fetch_
    intraday's existing 1h cache TTL is more than fresh enough and saves
    refetching ~120 days of daily bars for the whole universe every
    momentum cycle (which can run every few minutes -- see
    --momentum-interval)."""
    intraday = fetch_intraday_parallel(tickers, interval="1d",
                                        limit=DAILY_BREAKOUT_HISTORY_BARS,
                                        use_cache=True, verbose=False)
    # ...but the forming bar's close -- the entry anchor AND the MIN_KEPT
    # giveback test -- must be live (2026-10-30, TRX): with the 1h cache it
    # read 0.3422 while the market was 0.3332, so a breakout that had kept
    # only ~15% of its move passed the 50% test and the bot went long into
    # the fade. One bulk ticker call (90s cache); on failure, bars as-is.
    try:
        live = dl.get_all_tickers()
    except Exception:
        live = {}
    plans = []
    for name, df in intraday.items():
        last = (live.get(tickers.get(name)) or {}).get("last")
        if last and len(df):
            df = df.copy()
            df.iloc[-1, df.columns.get_loc("close")] = float(last)
            # keep today's extremes consistent with the live price (cache can be ~1h old)
            for col, fn in (("high", max), ("low", min)):
                if col in df.columns:
                    df.iloc[-1, df.columns.get_loc(col)] = fn(float(df[col].iloc[-1]), float(last))
        sig = _compute_daily_breakout(name, df)
        if sig is not None:
            plans.append(sig)
    return plans


def _compute_daily_breakout(name: str, df: pd.DataFrame):
    close = df["close"]
    vol = df["volume"]
    # Need real history to judge "rare" against, not just enough to not
    # crash -- 30 is a soft floor (~1 trading month), not a statistically
    # rigorous minimum; revisit if a lot of thin-history tickers turn out
    # to matter in practice.
    if len(close) < 30:
        return None

    # The exchange's own last returned daily bar is ALWAYS still-forming
    # (daily bars are UTC-midnight-aligned; "now" is essentially never
    # exactly midnight) -- same "exclude the current, still-forming one"
    # idea as _compute_breakout() above, just one bar further back here
    # since a daily bar takes a full day to finish forming rather than
    # 15 minutes. iloc[-2] is the most recent bar whose move actually
    # finished happening; iloc[-1] is today's bar, still in progress.
    daily_returns = close.pct_change()
    if len(daily_returns) < 32:
        return None
    latest_closed_return = float(daily_returns.iloc[-2])
    hist = daily_returns.iloc[:-2]
    z = factor_library.zscore(latest_closed_return, hist.mean(), hist.std())
    if z is None:
        return None

    _vz = factor_library.rolling_zscore_last(vol.iloc[:-1], 20)   # same still-forming-bar exclusion
    vol_z = _vz if _vz is not None else 0.0

    if abs(z) < DAILY_BREAKOUT_ZSCORE_MIN or vol_z < DAILY_BREAKOUT_VOLZ_MIN:
        return None

    direction = "LONG" if z > 0 else "SHORT"
    # Entry is the LIVE/current price, not the closed bar's own close --
    # the return that triggered this used the closed bar, but the actual
    # order goes in against wherever the market is right now.
    price = float(close.iloc[-1])
    base, breakout_close = float(close.iloc[-3]), float(close.iloc[-2])
    if breakout_close == base or (price - base) / (breakout_close - base) < DAILY_BREAKOUT_MIN_KEPT:
        return None   # move already given back -- see DAILY_BREAKOUT_MIN_KEPT
    # Intraday reclaim (2026-11-21): MIN_KEPT only compares against YESTERDAY's
    # close, so a move that extended overnight and then fully reversed inside
    # today's bar still looked "95% kept" (ETH 11/21: closed 1621.9, flushed to
    # 1536.7, V'd back; re-shorted at 1628 and stopped). Once today has extended
    # at least one stop-width past yesterday's close, block if price has
    # retraced more than DAILY_BREAKOUT_MAX_INTRADAY_RETRACE of that extension.
    # Hand-set from the 11/21 trades (would block both re-entries at 107%/52%
    # retraced, pass both first entries and ETH at 28%) -- re-check on more data.
    if {"high", "low"} <= set(df.columns):
        prov_stop = min(max(abs(latest_closed_return) * 0.5, 0.01), 0.05)
        if direction == "SHORT":
            ext_px = min(float(df["low"].iloc[-1]), price)
            ext = (breakout_close - ext_px) / breakout_close
            retr = (price - ext_px) / (breakout_close - ext_px) if breakout_close > ext_px else 0.0
        else:
            ext_px = max(float(df["high"].iloc[-1]), price)
            ext = (ext_px - breakout_close) / breakout_close
            retr = (ext_px - price) / (ext_px - breakout_close) if ext_px > breakout_close else 0.0
        if ext >= prov_stop and retr > DAILY_BREAKOUT_MAX_INTRADAY_RETRACE:
            return None   # today's continuation already reclaimed -- see comment above
    if direction == "LONG" and {"high", "low"} <= set(df.columns):
        bar_hi, bar_lo = float(df["high"].iloc[-2]), float(df["low"].iloc[-2])
        if bar_hi > bar_lo:
            close_location = (breakout_close - bar_lo) / (bar_hi - bar_lo)
            giveback = (bar_hi - breakout_close) / breakout_close
            if (close_location < DAILY_BREAKOUT_LONG_MIN_CLOSE_LOCATION
                    or giveback > DAILY_BREAKOUT_LONG_MAX_GIVEBACK):
                return None   # breakout day sold off from its high -- see the constants
    # Same stop/target formula and 1-5% cap as _compute_breakout() above,
    # reused unvalidated rather than guessed at fresh -- revisit with real
    # daily_breakout trade data once there's enough of it to judge by,
    # same as every other constant in this suite that started as a
    # reasonable default and got tuned later against real outcomes.
    stop_pct = min(max(abs(latest_closed_return) * 0.5, 0.01), 0.05)
    if direction == "LONG":
        sl, tp = price * (1 - stop_pct), price * (1 + stop_pct * 1.7)
    else:
        sl, tp = price * (1 + stop_pct), price * (1 - stop_pct * 1.7)

    conviction = min(1.0, DAILY_BREAKOUT_CONVICTION_BASE + 0.1 * (abs(z) - DAILY_BREAKOUT_ZSCORE_MIN))
    return {"ticker": name, "direction": direction, "entry": price, "sl1": sl, "tp1": tp,
            "conviction": conviction, "swing_score": None, "day_score": None,
            "signal_type": "daily_breakout", "breakout_zscore": z, "breakout_vol_z": vol_z,
            "breakout_history_bars": len(hist)}
