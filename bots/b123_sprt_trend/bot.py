"""b123 -- SEQUENTIAL DETECTION of a trend (Wald's SPRT; the main bot's 43/45 detection-theory scripts as
a trade; rules fixed 2026-11-29 before any replay). Hourly.

Per coin (20 most liquid perps), two running log-likelihood ratios on hourly log returns r_t:
  H0 mean 0   vs   H1+ mean +mu   and   H1- mean -mu   (Gaussian; sigma = std of the 720 hours before)
  mu = 0.25 sigma (a quarter-standard-deviation drift per hour = a strong trend).
  LLR+ += (mu / sigma^2)(r - mu/2);   LLR- += (mu / sigma^2)(-r - mu/2)
  Wald's thresholds for a 1% false-alarm and 10% miss rate: A = ln(0.90/0.01) = 4.50,
  B = ln(0.10/0.99) = -2.29. Falling below B accepts H0 and resets that ratio to 0; reaching A
  DETECTS the trend -> LONG (H1+) or SHORT (H1-) at the next price, and both ratios reset.
  Trade: hold 24h, stop 2 x ATR(14, 1h), no target; 1% risk x control; max 6 open.
The ratios are rebuilt each cycle from the last 72 hours (they reset often), so restarts are safe.
Replay (research/ports/batch2_replay.py b123, Binance 1h, 20 coins, 583 trades): -0.02R per trade;
longs +0.21R, shorts -0.31R; halves -0.20R / +0.15R. No edge -- a data-collection bot.
"""
import numpy as np
import pandas as pd

TAG = "sprt_trend"
CONFIG = {"start_equity": 10_000, "cycle": "1h", "cycle_offset_s": 225, "top_n": 20, "min_day_vlm": 3_000_000,
          "sigma_h": 720, "mu_sd": 0.25, "alpha": 0.01, "beta": 0.10, "rebuild_h": 72, "hold_h": 24,
          "atr_n": 14, "atr_mult": 2.0, "risk_pct": 0.01, "max_open": 6}


def thresholds(cfg):
    return np.log((1 - cfg["beta"]) / cfg["alpha"]), np.log(cfg["beta"] / (1 - cfg["alpha"]))


def sprt_path(r, sigma, cfg):
    """Run both SPRTs over returns r (oldest first); returns [(index, side)] detections."""
    A, B = thresholds(cfg)
    mu = cfg["mu_sd"] * sigma
    k = mu / sigma ** 2
    up = dn = 0.0
    hits = []
    for i, x in enumerate(r):
        up += k * (x - mu / 2)
        dn += k * (-x - mu / 2)
        if up >= A or dn >= A:
            hits.append((i, 1 if up >= A else -1))
            up = dn = 0.0
            continue
        up = 0.0 if up <= B else up
        dn = 0.0 if dn <= B else dn
    return hits


def detect_last(close, cfg):
    """+1 / -1 if a trend is detected ON the last closed bar, else 0."""
    r = np.diff(np.log(np.asarray(close, float)))
    n = cfg["rebuild_h"]
    if len(r) < cfg["sigma_h"] + n:
        return 0
    sigma = float(np.std(r[-cfg["sigma_h"] - n:-n], ddof=1))
    if sigma <= 0:
        return 0
    hits = sprt_path(r[-n:], sigma, cfg)
    return hits[-1][1] if hits and hits[-1][0] == n - 1 else 0


def on_cycle(ctx):
    cfg, book = ctx.cfg, ctx.book
    prices = ctx.hl.mids()
    for coin in ctx.hl.liquid_perps(cfg["min_day_vlm"], cfg["top_n"]):
        main_ok = len(book.positions) < cfg["max_open"] and not book.holds(coin)
        if not main_ok and (ctx.shadow is None or ctx.shadow.holds(coin)):
            continue
        df = ctx.candles(coin, "1h", cfg["sigma_h"] + cfg["rebuild_h"] + 5)
        side = detect_last(df["c"].values, cfg) if len(df) else 0
        px = prices.get(coin)
        if not side or not px:
            continue
        tr = pd.concat([df["h"] - df["l"], (df["h"] - df["c"].shift()).abs(), (df["l"] - df["c"].shift()).abs()], axis=1).max(axis=1)
        atr = float(tr.rolling(cfg["atr_n"]).mean().iloc[-1])
        ctx.emit(coin, side, px, px - side * cfg["atr_mult"] * atr, cfg["risk_pct"], time_stop_h=cfg["hold_h"],
                 tag=TAG, main=main_ok)
        ctx.log.info("SIGNAL %s %s trend detected (SPRT)", "LONG" if side > 0 else "SHORT", coin)
