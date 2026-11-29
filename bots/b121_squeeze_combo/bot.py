"""b121 -- SQUEEZE = COMPRESSION + CROWDING breakout (port of the main bot's squeeze_compression_study,
2026-11-29). Hourly.

Rules exactly as that study's COMP+CROWD group (built on short_squeeze_study):
  crowded    the coin's 24h mean hourly funding is among the 15% most extreme of the universe this
             hour with the right sign: most NEGATIVE (shorts crowded) -> long setups; most POSITIVE
             (longs crowded) -> short setups. The bot records funding every hour from the exchange's
             asset contexts (no extra API calls) and needs >= 20 hours of it.
  compressed 24-bar realised vol (std of 1h log returns) <= the 20th percentile of the coin's own
             trailing 720 bars, lagged one bar.
  trigger    close beyond the previous 24 bars' range (up for the long, down for the short).
  exits      stop at the range midpoint, target 2R, 48h time stop; 1% risk x control, max 6 open.
  universe   34 most liquid perps (>= $3M/day).
The main bot's study (1h, ~208 days, 34 coins) found this combination LOST: long -0.097R (120 trades),
short -0.064R (124), vs ~0 for ordinary breakouts. Lab replay (research/ports/batch2_replay.py b121,
Binance 1h 2022+ with Binance funding, 2,103 trades): +0.06R (t 0.48); shorts +0.10R, longs -0.02R;
halves +0.12R / 0.00R. Not significant -- a data-collection bot.
"""
import numpy as np
import pandas as pd

TAG = "squeeze_combo"
CONFIG = {"start_equity": 10_000, "cycle": "1h", "cycle_offset_s": 195, "top_n": 34, "min_day_vlm": 3_000_000,
          "fund_h": 24, "min_fund_obs": 20, "crowd_q": 0.15, "rv_bars": 24, "rv_hist": 720, "rv_q": 0.20,
          "range_bars": 24, "tp_r": 2.0, "hold_h": 48, "risk_pct": 0.01, "max_open": 6}


def compressed(close, cfg):
    r = np.diff(np.log(np.asarray(close, float)))
    prev = pd.Series(r).rolling(cfg["rv_bars"]).std().shift(1)          # lagged one bar
    hist = prev.iloc[-cfg["rv_hist"]:]
    if hist.notna().sum() < cfg["rv_hist"] // 2:
        return False
    return bool(prev.iloc[-1] <= hist.quantile(cfg["rv_q"]))


def crowd_sets(mean_funding, q):
    """(shorts_crowded, longs_crowded) coin sets from {coin: 24h mean funding}."""
    s = pd.Series(mean_funding, dtype=float).dropna()
    if len(s) < 10:
        return set(), set()
    lo, hi = s.quantile(q), s.quantile(1 - q)
    return set(s[(s <= lo) & (s < 0)].index), set(s[(s >= hi) & (s > 0)].index)


def breakout(df, n):
    prior = df.iloc[-n - 1:-1]
    hi, lo, c = float(prior["h"].max()), float(prior["l"].min()), float(df["c"].iloc[-1])
    return (1 if c > hi else -1 if c < lo else 0), hi, lo


def on_cycle(ctx):
    cfg, book, st = ctx.cfg, ctx.book, ctx.state
    universe = ctx.hl.liquid_perps(cfg["min_day_vlm"], cfg["top_n"])
    pc = ctx.hl.perp_ctx()
    hour = pd.Timestamp(ctx.now).floor("h").isoformat()
    fund = st.setdefault("funding", {})
    fund[hour] = {c: float(pc[c]["funding"]) for c in universe if pc.get(c, {}).get("funding") not in (None, "")}
    for k in sorted(fund)[:-(cfg["fund_h"] + 6)]:
        del fund[k]
    recent = [fund[k] for k in sorted(fund)[-cfg["fund_h"]:]]
    if len(recent) < cfg["min_fund_obs"]:
        ctx.log.info("collecting funding history (%d/%d hours)", len(recent), cfg["min_fund_obs"])
        return
    means = pd.DataFrame(recent).mean().to_dict()
    shorts_crowded, longs_crowded = crowd_sets(means, cfg["crowd_q"])
    prices = ctx.hl.mids()
    for coin in sorted(shorts_crowded | longs_crowded):
        main_ok = len(book.positions) < cfg["max_open"] and not book.holds(coin)
        if not main_ok and (ctx.shadow is None or ctx.shadow.holds(coin)):
            continue
        df = ctx.candles(coin, "1h", cfg["rv_hist"] + cfg["rv_bars"] + 30)
        if len(df) < cfg["rv_hist"] or not compressed(df["c"].values, cfg):
            continue
        side, hi, lo = breakout(df, cfg["range_bars"])
        want = 1 if coin in shorts_crowded else -1
        px = prices.get(coin)
        if side != want or not px:
            continue
        stop = (hi + lo) / 2
        if (px - stop) * side <= 0:
            continue
        risk = abs(px - stop)
        ctx.emit(coin, side, px, stop, cfg["risk_pct"], target=px + side * cfg["tp_r"] * risk,
                 time_stop_h=cfg["hold_h"], tag=TAG, main=main_ok, meta={"funding_24h": round(means.get(coin, 0.0), 8)})
        ctx.log.info("SIGNAL %s %s squeeze (24h funding %.2e)", "LONG" if side > 0 else "SHORT", coin, means.get(coin, 0))
