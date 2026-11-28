"""b33 -- b7's momentum signal, SHORTS ONLY, with the stop, target and slot order fixed
(2026-11-28, research/distribution/b7_timeframes.py).

Same universe, features, scores, persistence, vetoes, profit lock and 12h time stop as b7,
imported from b7's own file. Four changes, each from the replay of b7 over 15m/1h/4h/1d:

  1. Shorts only.   b7's longs lost on every timeframe (15m shadow -0.105R, 1h -0.084R per
                    trade); its shorts made +0.077R on 15m.
  2. Slot order.    b7 fills its 5 main slots in EXPLOSION order (the long score), so shorts
                    are ranked by the wrong score, and a higher score never meant a higher EV.
                    b33 takes the LOWEST qualifying exhaustion first (short EV by exhaustion
                    quartile, 15m: +0.10 / +0.07 / +0.10 / +0.04R; 1h: -0.02 ... -0.06R).
  3. Stop.          b7's vol stop (1.75 x 15m vol x sqrt(32)) hit its 3% cap on 81% of 15m
                    trades (~100% on 1h+), so it was really a flat 3% stop. The cap is now
                    25%, so the stop follows each coin's volatility. Risk per trade is still 1%.
  4. Target.        b7's 85th-percentile target came from 88 overlapping 8h moves (30 hours,
                    ~4 independent samples): price beat it 23-28% of the time instead of 15%.
                    b33 estimates it from the last 720 32-bar moves (7.5 days): 17%.

Replay, 15m, 51 days (as rules, before launch): main book +0.056R/trade (b7 main +0.014R),
shadow +0.066R (b7 shadow +0.056R); 95% CI still includes zero, so this is a test, not a
finding. On 1h/4h/1d bars none of b7's variants was positive -- b33 stays on 15m.
"""
import importlib.util
import os

import numpy as np

_B7 = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "b7_momentum", "bot.py")
_spec = importlib.util.spec_from_file_location("b7_for_b33", _B7)
b7 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(b7)

CONFIG = dict(b7.CONFIG, max_stop=0.25, tp_window=720)
manage = b7.manage                      # same profit lock: arms at 1R, keeps 50% of the peak


def target_pct(close, cfg):
    """85th percentile of the coin's own favourable (short) 32-bar moves over the last
    tp_window moves; None if there isn't that much history yet."""
    r_h = (-close.pct_change(cfg["hold_bars"])).dropna().iloc[-cfg["tp_window"]:]
    return float(r_h.quantile(cfg["tp_q"])) if len(r_h) >= cfg["tp_window"] // 2 else None


def stop_pct(cv, cfg):
    return min(max(cfg["sl_mult"] * cv * np.sqrt(cfg["hold_bars"]), cfg["min_stop"]), cfg["max_stop"])


def candidates(s_now, s_prev, now_rows, cfg):
    """Coins with a short signal on this bar AND the previous one, RSI not below the chase
    limit, lowest exhaustion first."""
    out = []
    for coin in s_now.index:
        if b7.direction(s_now.loc[coin], cfg) != -1 or coin not in s_prev.index \
                or b7.direction(s_prev.loc[coin], cfg) != -1:
            continue
        if now_rows[coin]["rsi"] < cfg["chase_rsi_min"]:
            continue
        out.append(coin)
    return sorted(out, key=lambda c: (s_now.loc[c, "exhaustion"], c))


def on_cycle(ctx):
    cfg, book = ctx.cfg, ctx.book
    perps = ctx.hl.perp_ctx()
    frames, now_rows, prev_rows = {}, {}, {}
    need = cfg["tp_window"] + cfg["hold_bars"] + 1
    for coin in ctx.hl.liquid_perps(cfg["min_day_vlm"], cfg["top_n"]):
        full = ctx.candles(coin, "15m", need)
        df = full.iloc[-cfg["bars"]:]                    # b7's features on b7's own 120-bar window
        f_now = b7.features(df, perps[coin]["funding"], cfg)
        f_prev = b7.features(df, perps[coin]["funding"], cfg, end=len(df) - 1)
        if f_now and f_prev:
            frames[coin], now_rows[coin], prev_rows[coin] = full, f_now, f_prev
    if len(now_rows) < 20:
        ctx.log.warning("only %d coins scored", len(now_rows))
        return
    s_now, s_prev = b7.score(now_rows), b7.score(prev_rows)
    prices = ctx.hl.mids()
    for coin in candidates(s_now, s_prev, now_rows, cfg):
        if ctx.ind.detect_trend(frames[coin]["c"].iloc[-cfg["bars"]:]) == "BULLISH":
            continue
        main_ok = len(book.positions) < cfg["max_open"] and not book.holds(coin)
        if not main_ok and (ctx.shadow is None or ctx.shadow.holds(coin)):
            continue
        px = prices.get(coin)
        if not px:
            continue
        sp = stop_pct(now_rows[coin]["cv"], cfg)
        stop = px * (1 + sp)
        tp = target_pct(frames[coin]["c"], cfg)
        target = px * (1 - tp) if tp is not None and tp >= cfg["min_tp_r"] * sp else None
        sc = s_now.loc[coin]
        m, s = ctx.emit(coin, -1, px, stop, cfg["risk_pct"], target=target, time_stop_h=cfg["hold_h"],
                        tag="momentum_short", main=main_ok,
                        meta={"explosion": round(float(sc.explosion), 1), "exhaustion": round(float(sc.exhaustion), 1),
                              "rsi": round(now_rows[coin]["rsi"], 1), "stop_pct": round(sp, 4),
                              "tp_pct": None if tp is None else round(tp, 4)})
        ctx.log.info("SIGNAL SHORT %s exh=%.0f px=%.6g stop=%.6g (%.2f%%) tgt=%s main=%s shadow=%s", coin,
                     sc.exhaustion, px, stop, 100 * sp, f"{target:.6g}" if target else "none", bool(m), bool(s))
