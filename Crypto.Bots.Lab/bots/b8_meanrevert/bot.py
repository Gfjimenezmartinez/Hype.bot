"""b8 -- MEAN REVERSION: the parent's own meanrevert entry (17_trade_planner's
quantile-extreme branch + 30_live_executor's 4h trend filter, ratchet and
stale exit), traded on its own without the parent's overlays.

  Signal    daily bars. Fit a Student-t to the last 60 daily log returns
            (parent: best of a distribution set; t is its usual winner on
            crypto). Yesterday's return below the fitted 10th percentile ->
            LONG unless the daily trend is BEARISH; above the 90th -> SHORT
            unless BULLISH (parent's detect_trend, 10/30, 3% strength).
  Filter    4h EMA50 trend filter (parent 11/12: with-trend +0.11R vs
            against -0.18R): no LONG below the 4h EMA50, no SHORT above it.
  Exits     stop at the fitted 2nd/98th percentile daily move, capped at 10%
            (MEANREVERT_MAX_STOP_PCT); target at the fitted median-to-75th
            percentile reversal (>= 0.5R); profit ratchet: once the price
            has moved 2.5% in favour the stop locks 80% of the peak gain
            (parent 11/4 replay +0.34R/trade); 3-day stale exit (parent 11/14).
  Size      1% x optimal-control multiplier, max 5 open, top 40 liquid perps.

Not ported: the Kalman+MRAC forecast branch (switched off in the parent on
11/14: -0.035R over 1,032 replay trades), strategy overrides, LLM, news.
"""
import numpy as np

CONFIG = {"start_equity": 10_000, "cycle": "1d", "cycle_offset_s": 900,
          "top_n": 40, "min_day_vlm": 3_000_000, "lookback": 60, "extreme": 0.90, "stop_q": 0.02,
          "target_q": 0.75, "max_stop": 0.10, "min_stop": 0.01, "min_target_r": 0.5, "ema_4h": 50,
          "ratchet_trigger": 0.025, "ratchet_lock": 0.80, "hold_h": 72, "risk_pct": 0.01, "max_open": 5}


def signal(daily_close, cfg):
    """Pure: (side, last_ret, q_lo, q_hi, stop_pct, target_pct) or None."""
    from scipy import stats
    from core.indicators import detect_trend
    r = np.log(daily_close).diff().dropna()
    if len(r) < cfg["lookback"] + 1:
        return None
    hist = r.iloc[-cfg["lookback"]:].values
    last = float(r.iloc[-1])
    try:
        params = stats.t.fit(hist)
    except Exception:
        return None
    q = lambda p: float(stats.t.ppf(p, *params))
    lo, hi = q(1 - cfg["extreme"]), q(cfg["extreme"])
    trend = detect_trend(daily_close)
    if last < lo and trend != "BEARISH":
        side = 1
    elif last > hi and trend != "BULLISH":
        side = -1
    else:
        return None
    # Signed log-return quantiles -> price moves, per side (fixed 2026-11-26: the
    # first version used 1-e^-|q| for both stops and e^|q|-1 for both targets,
    # which made SHORT stops too tight and SHORT targets too far, and abs() could
    # flip a quantile that sat on the wrong side of zero).
    if side > 0:
        stop_pct = 1 - np.exp(min(q(cfg["stop_q"]), 0.0))            # adverse = down move
        target_pct = np.exp(max(q(cfg["target_q"]), 0.0)) - 1        # favourable = up move
    else:
        stop_pct = np.exp(max(q(1 - cfg["stop_q"]), 0.0)) - 1        # adverse = up move
        target_pct = 1 - np.exp(min(q(1 - cfg["target_q"]), 0.0))    # favourable = down move
    stop_pct = min(max(stop_pct, cfg["min_stop"]), cfg["max_stop"])
    target_pct = max(target_pct, cfg["min_target_r"] * stop_pct)
    return side, last, lo, hi, float(stop_pct), float(target_pct)


def manage(ctx):
    cfg = ctx.cfg
    for bk in ctx.books():
        for p in bk.open_positions():
            gain = (p.best_px / p.entry_px - 1) * p.side
            if gain >= cfg["ratchet_trigger"]:
                bk.set_stop(p, p.entry_px * (1 + p.side * cfg["ratchet_lock"] * gain))


def on_cycle(ctx):
    cfg, book = ctx.cfg, ctx.book
    prices = ctx.hl.mids()
    for coin in ctx.hl.liquid_perps(cfg["min_day_vlm"], cfg["top_n"]):
        main_ok = len(book.positions) < cfg["max_open"] and not book.holds(coin)
        if not main_ok and (ctx.shadow is None or ctx.shadow.holds(coin)):
            continue
        d = ctx.candles(coin, "1d", cfg["lookback"] + 40)
        sig = signal(d["c"], cfg)
        if sig is None:
            continue
        side, last, lo, hi, stop_pct, target_pct = sig
        h4 = ctx.candles(coin, "4h", 2 * cfg["ema_4h"] + 10)
        if len(h4) >= 2 * cfg["ema_4h"]:
            e = float(ctx.ind.ema(h4["c"], cfg["ema_4h"]).iloc[-1])
            c4 = float(h4["c"].iloc[-1])
            if (side > 0 and c4 < e) or (side < 0 and c4 > e):
                ctx.log.info("FILTERED %s %s: against the 4h EMA%d trend", "LONG" if side > 0 else "SHORT", coin, cfg["ema_4h"])
                continue
        px = prices.get(coin)
        if not px:
            continue
        stop, target = px * (1 - side * stop_pct), px * (1 + side * target_pct)
        m, s = ctx.emit(coin, side, px, stop, cfg["risk_pct"], target=target, time_stop_h=cfg["hold_h"],
                        tag="meanrevert", main=main_ok,
                        meta={"last_ret": round(last, 5), "q_lo": round(lo, 5), "q_hi": round(hi, 5)})
        ctx.log.info("SIGNAL %s %s ret=%.4f (q10 %.4f / q90 %.4f) px=%.6g stop=%.6g tgt=%.6g main=%s shadow=%s",
                     "LONG" if side > 0 else "SHORT", coin, last, lo, hi, px, stop, target, bool(m), bool(s))
