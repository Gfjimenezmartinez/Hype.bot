"""b15 -- God-candle ride: go long when a coin is 2 ATR above today's daily open.

From the 2026-11-25 god-candle event study (parent session, 8 report assets,
Hyperliquid 1d bars ridden on 4h/1h sub-bars, every trigger counted, costs in):
  daily LONG, trigger open + 2 ATR, 1-ATR stop, 1.5-ATR trail, 4 days:
  n=120 over ~2 yrs, +0.46R/trade (t=2.7), 48% win, 7 of 8 coins positive;
  still positive with a late fill (trigger-bar close) and 2x slippage.
  Caveats: best of 54 configs (selection bias); Aug-Nov 2026 gave 39 of the 55R.
  Every SHORT version (1h, 4h, 1d) and every 1h/4h long lost -- crash candles
  reverse -- so this bot is long only. This bot is the out-of-sample test.

  Levels  ATR14 from the last 14 CLOSED daily bars; today's daily open (00:00 UTC).
  Signal  mid >= open + 2 x ATR, checked every 5m; one trigger per coin per day.
          Skipped (logged to skips.csv) if price is already > 1 ATR past the
          trigger (bot started late / gap): the study's late-fill case went up
          to about one 4h bar of chase, not further.
  Stop    entry - 1 ATR; trails 1.5 ATR under the best price (only tightens).
  Time    exits 4 days after the trigger day's open. No fixed target.
  Size    1% equity risk x optimal control, one position per coin.
"""
import csv
import os
from datetime import timedelta

import numpy as np
import pandas as pd

CONFIG = {"start_equity": 10_000, "cycle": "5m", "cycle_offset_s": 20,
          "coins": ["BTC", "ETH", "SOL", "XRP", "HYPE", "ZEC", "PAXG", "PENGU"],
          "atr_n": 14, "trigger_atr": 2.0, "stop_atr": 1.0, "trail_atr": 1.5, "hold_days": 4,
          "max_chase_atr": 1.0, "risk_pct": 0.01}
TAG = "god_candle"
SKIP_COLS = ["time", "coin", "reason", "px", "daily_open", "atr", "trigger", "chase_atr"]


def levels(df, day, cfg):
    """df: daily bars INCLUDING today's forming bar (index = naive-UTC open time).
    Returns {"open", "atr"} for `day` (a Timestamp at 00:00 UTC), or None."""
    if df is None or len(df) < cfg["atr_n"] + 2 or df.index[-1] != day:
        return None
    closed = df.iloc[:-1]
    pc = closed["c"].shift(1)
    tr = pd.concat([closed["h"] - closed["l"], (closed["h"] - pc).abs(), (closed["l"] - pc).abs()], axis=1).max(axis=1)
    atr = float(tr.iloc[-cfg["atr_n"]:].mean())
    if not np.isfinite(atr) or atr <= 0:
        return None
    return {"open": float(df["o"].iloc[-1]), "atr": atr}


def trigger(px, lv, cfg):
    """(None | "enter" | "chase", chase_in_atr)."""
    lvl = lv["open"] + cfg["trigger_atr"] * lv["atr"]
    if px < lvl:
        return None, None
    chase = (px - lvl) / lv["atr"]
    return ("chase" if chase > cfg["max_chase_atr"] else "enter"), chase


def manage(ctx):
    trail = ctx.cfg["trail_atr"]
    for bk in ctx.books():
        for p in bk.open_positions(tag=TAG):
            atr = p.meta.get("atr")
            if atr and p.best_px:
                bk.set_stop(p, p.best_px - p.side * trail * atr)


def _skip(ctx, coin, reason, px, lv, chase):
    path = os.path.join(ctx.bot.data_dir, "skips.csv")
    new = not os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=SKIP_COLS)
        if new:
            w.writeheader()
        w.writerow({"time": ctx.now.strftime("%Y-%m-%dT%H:%M:%S"), "coin": coin, "reason": reason, "px": px,
                    "daily_open": lv["open"], "atr": round(lv["atr"], 8),
                    "trigger": lv["open"] + ctx.cfg["trigger_atr"] * lv["atr"],
                    "chase_atr": "" if chase is None else round(chase, 3)})
    ctx.log.info("SKIP %s %s px=%.6g chase=%s", coin, reason, px, chase)


def on_cycle(ctx):
    cfg = ctx.cfg
    day = pd.Timestamp(ctx.now.date())
    st = ctx.state.get("day")
    if not st or st.get("date") != str(day.date()):
        st = ctx.state["day"] = {"date": str(day.date()), "levels": {}, "fired": []}
    for coin in cfg["coins"]:
        if coin not in st["levels"]:
            lv = levels(ctx.candles(coin, "1d", cfg["atr_n"] + 3, include_forming=True), day, cfg)
            if lv:
                st["levels"][coin] = lv
    prices = ctx.hl.mids()
    for coin, lv in st["levels"].items():
        px = prices.get(coin)
        if coin in st["fired"] or not px:
            continue
        what, chase = trigger(px, lv, cfg)
        if what is None:
            continue
        st["fired"].append(coin)
        if what == "chase":
            _skip(ctx, coin, f"price already {chase:.2f} ATR past the trigger", px, lv, chase)
            continue
        main_ok = not ctx.book.holds(coin)
        if not main_ok and (ctx.shadow is None or ctx.shadow.holds(coin)):
            _skip(ctx, coin, "already holding the coin (previous trigger still open)", px, lv, chase)
            continue
        stop = px - cfg["stop_atr"] * lv["atr"]
        exit_at = day + timedelta(days=cfg["hold_days"])
        hold_h = max(1.0, (exit_at - pd.Timestamp(ctx.now)).total_seconds() / 3600)
        meta = {"atr": lv["atr"], "daily_open": lv["open"], "chase_atr": round(chase, 3),
                "move_atr": round((px - lv["open"]) / lv["atr"], 3), "atr_pct": round(lv["atr"] / lv["open"], 5)}
        m, s = ctx.emit(coin, 1, px, stop, cfg["risk_pct"], time_stop_h=hold_h, tag=TAG, meta=meta, main=main_ok)
        if main_ok and m is None:
            _skip(ctx, coin, "main book did not open (breaker, gross cap or < $10)", px, lv, chase)
        ctx.log.info("SIGNAL LONG %s px=%.6g open=%.6g atr=%.6g stop=%.6g hold=%.1fh main=%s shadow=%s",
                     coin, px, lv["open"], lv["atr"], stop, hold_h, bool(m), bool(s))
