"""b7 -- MOMENTUM: the parent's own momentum screener (27_momentum_screener.py,
"day" profile), traded on its own without the parent's overlays.

  Universe  liquid perps (>= $2M/day, top 60), 15m bars.
  Features  per coin, on the last closed bar: volume z (20), acceleration
            (3-bar ROC - 12-bar ROC/4), Bollinger squeeze-then-breakout,
            extension z vs the 20-bar mean, RSI(14), funding.
  Scores    rank-normalised ACROSS the universe each bar (parent weights):
            EXPLOSION  = .35 vol surge + .30 accel + .20 squeeze + .15 funding fuel
            EXHAUSTION = .30 extension + .20 overbought + .20 decel + .15 crowded long + .15 fading vol
  Entry     LONG  if explosion >= 65 and exhaustion < 50; SHORT if exhaustion >= 65,
            on 2 consecutive closed bars (parent: 3 scans of a few minutes each).
  Vetoes    parent's trend veto (no LONG into a BEARISH trend, no SHORT into
            BULLISH) and chase-RSI limits (no LONG above RSI 90, no SHORT below 10).
  Exits     stop 1.75 x 15m vol x sqrt(32) (8h horizon), capped at 3%;
            target = the coin's own 85th-percentile 8h move if >= 0.5R
            (parent's quantile TP ladder, top rung); profit lock arms at 1R
            and keeps 50% of the peak; 12h time stop.
  Size      1% x optimal-control multiplier, max 5 open in the main book.

Parent overlays deliberately NOT here: news force-closes, squeeze guard, ML
gate, LLM advice, macro vetoes, the 4h swing-profile cross-check.
"""
import numpy as np
import pandas as pd

CONFIG = {"start_equity": 10_000, "cycle": "15m", "cycle_offset_s": 45,
          "top_n": 60, "min_day_vlm": 2_000_000, "bars": 120, "vol_n": 20, "squeeze_n": 60,
          "explosion_min": 65.0, "exhaustion_min": 65.0, "max_exh_for_long": 50.0, "persist": 2,
          "chase_rsi_max": 90.0, "chase_rsi_min": 10.0, "sl_mult": 1.75, "hold_bars": 32, "max_stop": 0.03,
          "min_stop": 0.005, "tp_q": 0.85, "min_tp_r": 0.5, "lock_arm_r": 1.0, "lock_keep": 0.5,
          "hold_h": 12, "risk_pct": 0.01, "max_open": 5}


def features(df, funding, cfg, end=None):
    """Screener features on the bar at position end-1 (default: last)."""
    from core.indicators import rsi_sma
    d = df.iloc[:end] if end else df
    c, v = d["c"], d["v"]
    if len(c) < cfg["squeeze_n"] + 25:
        return None
    vh = v.iloc[-cfg["vol_n"] - 1:-1]
    vol_z = float((v.iloc[-1] - vh.mean()) / vh.std()) if vh.std() > 0 else 0.0
    accel = float(c.pct_change(3).iloc[-1] - c.pct_change(12).iloc[-1] / 4)
    mid, sd = c.rolling(cfg["vol_n"]).mean(), c.rolling(cfg["vol_n"]).std()
    width = (4 * sd / mid).replace([np.inf, -np.inf], np.nan)
    pct = width.rolling(cfg["squeeze_n"]).rank(pct=True)
    squeeze_bo = bool((pct.iloc[-4:-1] < 0.2).any() and c.iloc[-1] > (mid + 2 * sd).iloc[-1])
    z_ext = float((c.iloc[-1] - mid.iloc[-1]) / sd.iloc[-1]) if sd.iloc[-1] > 0 else 0.0
    rsi = float(rsi_sma(c).iloc[-1])
    cv = float(c.pct_change().rolling(cfg["vol_n"]).std().iloc[-1])
    return {"vol_z": vol_z, "accel": accel, "squeeze_breakout": squeeze_bo, "z_ext": z_ext,
            "rsi": 50.0 if not np.isfinite(rsi) else rsi, "funding": funding, "cv": cv if np.isfinite(cv) else 0.0}


def score(rows):
    """Parent's score_universe on {coin: features} -> DataFrame with both scores."""
    df = pd.DataFrame(rows).T.astype(float)
    df["explosion"] = (0.35 * df.vol_z.rank(pct=True) + 0.30 * df.accel.rank(pct=True)
                       + 0.20 * df.squeeze_breakout + 0.15 * (-df.funding).rank(pct=True)) * 100
    df["exhaustion"] = (0.30 * df.z_ext.rank(pct=True) + 0.20 * df.rsi.rank(pct=True)
                        + 0.20 * (-df.accel).rank(pct=True) + 0.15 * df.funding.rank(pct=True)
                        + 0.15 * (-df.vol_z).rank(pct=True)) * 100
    return df


def direction(row, cfg):
    if row.explosion >= cfg["explosion_min"] and row.exhaustion < cfg["max_exh_for_long"]:
        return 1
    if row.exhaustion >= cfg["exhaustion_min"]:
        return -1
    return 0


def manage(ctx):
    cfg = ctx.cfg
    for bk in ctx.books():
        for p in bk.open_positions():
            r0 = abs(p.entry_px - p.init_stop)
            peak = (p.best_px - p.entry_px) * p.side
            if r0 > 0 and peak >= cfg["lock_arm_r"] * r0:
                bk.set_stop(p, p.entry_px + p.side * cfg["lock_keep"] * peak)


def on_cycle(ctx):
    cfg, book = ctx.cfg, ctx.book
    perps = ctx.hl.perp_ctx()
    frames, now_rows, prev_rows = {}, {}, {}
    for coin in ctx.hl.liquid_perps(cfg["min_day_vlm"], cfg["top_n"]):
        df = ctx.hl.candles(coin, "15m", cfg["bars"])
        f_now = features(df, perps[coin]["funding"], cfg)
        f_prev = features(df, perps[coin]["funding"], cfg, end=len(df) - 1)
        if f_now and f_prev:
            frames[coin], now_rows[coin], prev_rows[coin] = df, f_now, f_prev
    if len(now_rows) < 20:
        ctx.log.warning("only %d coins scored", len(now_rows))
        return
    s_now, s_prev = score(now_rows), score(prev_rows)
    prices = ctx.hl.mids()
    for coin in s_now.sort_values("explosion", ascending=False).index:
        side = direction(s_now.loc[coin], cfg)
        if not side or direction(s_prev.loc[coin], cfg) != side:
            continue
        f = now_rows[coin]
        if (side > 0 and f["rsi"] > cfg["chase_rsi_max"]) or (side < 0 and f["rsi"] < cfg["chase_rsi_min"]):
            continue
        trend = ctx.ind.detect_trend(frames[coin]["c"])
        if (side > 0 and trend == "BEARISH") or (side < 0 and trend == "BULLISH"):
            continue
        main_ok = len(book.positions) < cfg["max_open"] and not book.holds(coin)
        if not main_ok and (ctx.shadow is None or ctx.shadow.holds(coin)):
            continue
        px = prices.get(coin)
        if not px:
            continue
        stop_pct = min(max(cfg["sl_mult"] * f["cv"] * np.sqrt(cfg["hold_bars"]), cfg["min_stop"]), cfg["max_stop"])
        stop = px * (1 - side * stop_pct)
        r_h = frames[coin]["c"].pct_change(cfg["hold_bars"]).dropna() * side
        tp_pct = float(r_h.quantile(cfg["tp_q"])) if len(r_h) > 20 else 0.0
        target = px * (1 + side * tp_pct) if tp_pct >= cfg["min_tp_r"] * stop_pct else None
        sc = s_now.loc[coin]
        m, s = ctx.emit(coin, side, px, stop, cfg["risk_pct"], target=target, time_stop_h=cfg["hold_h"],
                        tag="momentum", main=main_ok,
                        meta={"explosion": round(float(sc.explosion), 1), "exhaustion": round(float(sc.exhaustion), 1),
                              "rsi": round(f["rsi"], 1), "vol_z": round(f["vol_z"], 2), "trend": trend})
        ctx.log.info("SIGNAL %s %s exp=%.0f exh=%.0f px=%.6g stop=%.6g tgt=%s main=%s shadow=%s",
                     "LONG" if side > 0 else "SHORT", coin, sc.explosion, sc.exhaustion, px, stop,
                     f"{target:.6g}" if target else "none", bool(m), bool(s))
