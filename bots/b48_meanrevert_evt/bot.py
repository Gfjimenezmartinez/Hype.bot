"""b48 -- b8's mean-reversion signal with EXTREME-VALUE stops (forward test, 2026-11-28).

Everything is b8's -- universe, Student-t signal, trend and 4h EMA50 filters, fitted
reversal target, 80%-lock ratchet at +2.5%, 3-day stale exit, sizing -- imported from b8's
own file, so the two cannot drift apart. Only the STOP differs:

  b8    the fitted Student-t 2nd/98th percentile daily move, capped at 10%
  b48   peaks-over-threshold (ESE 4261 / Carmona): over the 730 days before entry, the
        coin's worst move against this side within 3 days (the holding period); a
        Generalized Pareto fit to the excesses over its 90th percentile; the stop sits at
        the fitted 95th percentile, clipped to 1-35%. Target = b8's, at least 0.5R.
        Fewer than 120 windows of history -> b8's own stop (logged as evt=False).

Why (research/evt/evt_stops.py, b8's replayed shadow trades re-walked; the re-walk matches
the replay's R at corr 0.99): per trade a little less R, but much shallower bad days.
  Binance 2022+ (2,367 trades): daily Sharpe 0.78 -> 1.11, CVaR_95 1.90% -> 1.11%/day,
                                return per unit CVaR +17%; Sharpe gain P(<=0) = 0.17
  Hyperliquid 163d (169 trades): Sharpe 2.64 -> 3.37, return per CVaR +28%; P(<=0) = 0.01
Same test on b21 made it WORSE (its 2.5 ATR stops are already wide), so there is no b21 twin.
Compare b48 to b8 directly: same signals, different stop.
"""
import importlib.util
import os

import numpy as np

_B8 = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "b8_meanrevert", "bot.py")
_spec = importlib.util.spec_from_file_location("b8_for_b48", _B8)
b8 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(b8)

CONFIG = dict(b8.CONFIG, evt_lookback_d=730, evt_h_d=3, evt_u=0.90, evt_q=0.95, evt_band=(0.01, 0.35),
              evt_min_windows=120)
manage = b8.manage                       # b8's ratchet, unchanged


def adverse_sample(daily, side, h):
    """Worst move against `side` within h days of each close, completed windows only."""
    c, hi, lo = daily["c"].values, daily["h"].values, daily["l"].values
    n = len(c) - h
    if n <= 0:
        return np.array([])
    if side < 0:
        m = np.array([hi[i + 1:i + 1 + h].max() for i in range(n)])
        return m / c[:n] - 1
    m = np.array([lo[i + 1:i + 1 + h].min() for i in range(n)])
    return 1 - m / c[:n]


def evt_stop_pct(daily, side, cfg):
    """Fitted GPD tail quantile of the adverse move, or None without enough history."""
    from scipy import stats
    d = daily.iloc[-(cfg["evt_lookback_d"] + cfg["evt_h_d"]):]
    x = adverse_sample(d, side, cfg["evt_h_d"])
    x = x[np.isfinite(x)]
    if len(x) < cfg["evt_min_windows"]:
        return None
    u = np.quantile(x, cfg["evt_u"])
    y = x[x > u] - u
    if len(y) < 20:
        return None
    try:
        xi, _, sc = stats.genpareto.fit(y, floc=0)
    except Exception:
        return None
    q = u + stats.genpareto.ppf((cfg["evt_q"] - cfg["evt_u"]) / (1 - cfg["evt_u"]), xi, 0, sc)
    return float(np.clip(q, *cfg["evt_band"]))


def on_cycle(ctx):
    cfg, book = ctx.cfg, ctx.book
    prices = ctx.hl.mids()
    for coin in ctx.hl.liquid_perps(cfg["min_day_vlm"], cfg["top_n"]):
        main_ok = len(book.positions) < cfg["max_open"] and not book.holds(coin)
        if not main_ok and (ctx.shadow is None or ctx.shadow.holds(coin)):
            continue
        d = ctx.candles(coin, "1d", cfg["evt_lookback_d"] + cfg["evt_h_d"] + 5)
        sig = b8.signal(d["c"].iloc[-(cfg["lookback"] + 40):], cfg)       # b8's signal on b8's window
        if sig is None:
            continue
        side, last, lo, hi, b8_stop, target_pct = sig
        h4 = ctx.candles(coin, "4h", 2 * cfg["ema_4h"] + 10)
        if len(h4) >= 2 * cfg["ema_4h"]:
            e = float(ctx.ind.ema(h4["c"], cfg["ema_4h"]).iloc[-1])
            c4 = float(h4["c"].iloc[-1])
            if (side > 0 and c4 < e) or (side < 0 and c4 > e):
                continue
        px = prices.get(coin)
        if not px:
            continue
        ev = evt_stop_pct(d, side, cfg)
        stop_pct = ev if ev is not None else min(b8_stop, b8.CONFIG["max_stop"])
        target_pct = max(target_pct, cfg["min_target_r"] * stop_pct)
        stop, target = px * (1 - side * stop_pct), px * (1 + side * target_pct)
        m, s = ctx.emit(coin, side, px, stop, cfg["risk_pct"], target=target, time_stop_h=cfg["hold_h"],
                        tag="meanrevert_evt", main=main_ok,
                        meta={"last_ret": round(last, 5), "evt": ev is not None, "stop_pct": round(stop_pct, 4),
                              "b8_stop_pct": round(min(b8_stop, b8.CONFIG["max_stop"]), 4)})
        ctx.log.info("SIGNAL %s %s ret=%.4f stop %.2f%% (b8 %.2f%%, evt=%s) px=%.6g tgt=%.6g main=%s shadow=%s",
                     "LONG" if side > 0 else "SHORT", coin, last, 100 * stop_pct, 100 * b8_stop, ev is not None,
                     px, target, bool(m), bool(s))
