"""b3 -- BTC/ETH self-referential breakout, 15m bars (parent's majors_breakout).

Same signal as the parent's majors_breakout._compute_breakout(), with the
2-scan persistence the 11/12 log replay favoured (scan 2 +0.38R/trade vs
scan 3 +0.01R -- small sample, found on the data it was judged on, so this
bot is the out-of-sample test):

  Signal  8-bar (2h) return z-score vs the coin's OWN prior 200 bars >= 2.5
          in absolute value, AND last closed bar's volume z (20) >= 1.0,
          on 2 consecutive closed 15m bars in the same direction.
  Stop    clamp(0.5 x |2h return|, 1%, 5%); target 1.7 x stop.
  Lock    once the move reaches 1R, the stop trails at 50% of the peak move
          (parent's MOMENTUM_PROFIT_LOCK_ARM_R / _FRACTION).
  Time    8h (parent's 32 x 15m hold horizon). 4h cooldown per coin after exit.
  Size    1% equity risk, one position per coin.

None of the parent's trend/RSI/macro/news vetoes are applied -- this tests
the raw signal.
"""
from datetime import datetime

CONFIG = {"start_equity": 10_000, "cycle": "15m", "cycle_offset_s": 30, "coins": ["BTC", "ETH"],
          "ret_bars": 8, "hist_bars": 200, "z_min": 2.5, "volz_min": 1.0, "vol_n": 20, "persist": 2,
          "stop_mult": 0.5, "stop_min": 0.01, "stop_max": 0.05, "target_r": 1.7,
          "lock_arm_r": 1.0, "lock_keep": 0.5, "hold_h": 8, "cooldown_h": 4, "risk_pct": 0.01}


def bar_signal(df, cfg, end=None):
    """Signal on the bar at position `end` (default last): (side, ret) or None."""
    end = len(df) if end is None else end
    c, v = df["c"].iloc[:end], df["v"].iloc[:end]
    if len(c) < cfg["hist_bars"] + cfg["ret_bars"] + 2:
        return None
    r = c.pct_change(cfg["ret_bars"])
    hist = r.iloc[-cfg["hist_bars"] - 1:-1]
    sd = hist.std()
    if not sd > 0:
        return None
    z = (r.iloc[-1] - hist.mean()) / sd
    vh = v.iloc[-cfg["vol_n"] - 1:-1]
    vz = (v.iloc[-1] - vh.mean()) / vh.std() if vh.std() > 0 else 0.0
    if abs(z) < cfg["z_min"] or vz < cfg["volz_min"]:
        return None
    return (1 if z > 0 else -1), float(r.iloc[-1])


def signal(df, cfg):
    """Persistent signal: the same direction on the last `persist` closed bars."""
    sigs = [bar_signal(df, cfg, len(df) - k) for k in range(cfg["persist"])]
    if any(s is None for s in sigs) or len({s[0] for s in sigs}) != 1:
        return None
    return sigs[0]


def manage(ctx):
    cfg = ctx.cfg
    for bk in ctx.books():
        for p in bk.open_positions():
            r0 = abs(p.entry_px - p.init_stop)
            peak = (p.best_px - p.entry_px) * p.side
            if r0 > 0 and peak >= cfg["lock_arm_r"] * r0:
                bk.set_stop(p, p.entry_px + p.side * cfg["lock_keep"] * peak)


def _free(bk, coin, now, cooldown_h):
    """No open position on the coin and not inside the post-exit cooldown."""
    if bk.holds(coin):
        return False
    last = bk.last_exit.get(coin)
    return not (last and (now - datetime.fromisoformat(last)).total_seconds() < cooldown_h * 3600)


def on_cycle(ctx):
    cfg, book = ctx.cfg, ctx.book
    prices = ctx.hl.mids()
    for coin in cfg["coins"]:
        main_ok = _free(book, coin, ctx.now, cfg["cooldown_h"])
        shadow_ok = ctx.shadow is not None and _free(ctx.shadow, coin, ctx.now, cfg["cooldown_h"])
        if not (main_ok or shadow_ok):
            continue
        df = ctx.hl.candles(coin, "15m", cfg["hist_bars"] + cfg["ret_bars"] + cfg["persist"] + 5)
        sig = signal(df, cfg)
        if sig is None:
            continue
        side, ret = sig
        px = prices.get(coin)
        if not px:
            continue
        stop_pct = min(max(abs(ret) * cfg["stop_mult"], cfg["stop_min"]), cfg["stop_max"])
        stop = px * (1 - side * stop_pct)
        target = px * (1 + side * stop_pct * cfg["target_r"])
        m, s = ctx.emit(coin, side, px, stop, cfg["risk_pct"], target=target, time_stop_h=cfg["hold_h"],
                        tag="majors_breakout", meta={"ret_2h": round(ret, 5)}, main=main_ok, shadow=shadow_ok)
        ctx.log.info("SIGNAL %s %s ret2h=%.4f px=%.6g stop=%.6g tgt=%.6g main=%s shadow=%s",
                     "LONG" if side > 0 else "SHORT", coin, ret, px, stop, target, bool(m), bool(s))
