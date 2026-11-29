"""b101 -- HAWKES CASCADE: trade a self-exciting run of jumps (port of the main bot's
51_hawkes_cascade_model, 2026-11-29).

Per coin (15 most liquid perps), once a day at 00:xx UTC, on the last 60 days of 1h bars:
  Jumps     hourly log returns beyond +/- 3 x their trailing 1-week std (min 8 bars), split
            into UP and DOWN event times (main bot's detect_jump_events).
  Model     an exponential-kernel Hawkes process per direction, lambda(t) = mu + alpha sum
            exp(-beta (t - t_i)), fit by maximum likelihood (Ozaki recursion, L-BFGS-B), >= 8
            events needed (main bot's fit_hawkes / current_intensity, unchanged).
  Signal    the intensity ratio lambda(now)/mu >= 3 in ONE direction and < 3 in the other:
            UP cascade -> LONG, DOWN cascade -> SHORT (the cascade keeps going).
  Trade     hold 5 days (the main bot's validation horizon); disaster stop 2 x ATR(14, daily);
            1% risk x control; max 6 open.
The main bot only validated this (4/8 tickers "significant" raw, 0/8 after correction) and never
traded it; the trade rule above is this bot's own. Replay (research/ports/hawkes_replay.py, Binance
1h 2023+, 10 coins, 656 trades): +0.077R per trade (t 1.28, not significant); up-cascade longs +0.21R,
down-cascade shorts -0.07R; halves -0.01R / +0.16R. A lead at best.
"""
import numpy as np
import pandas as pd
from scipy.optimize import minimize

TAG = "hawkes"
CONFIG = {"start_equity": 10_000, "cycle": "1d", "cycle_offset_s": 780, "top_n": 15, "min_day_vlm": 3_000_000,
          "fit_hours": 1440, "jump_sigma": 3.0, "vol_window": 168, "min_vol_periods": 8, "min_events": 8,
          "ratio": 3.0, "hold_h": 120, "atr_mult": 2.0, "risk_pct": 0.01, "max_open": 6}


def detect_jump_events(returns, sigma_mult=3.0, vol_window=168, min_periods=8):
    r = pd.Series(returns)
    sd = r.rolling(vol_window, min_periods=min_periods).std()
    return np.where((r > sigma_mult * sd).values)[0], np.where((r < -sigma_mult * sd).values)[0]


def _nll(params, ev, T):
    mu, alpha, beta = params
    if mu <= 0 or alpha < 0 or beta <= 0:
        return 1e10
    n = len(ev)
    if n == 0:
        return mu * T
    A = np.zeros(n)
    for i in range(1, n):
        A[i] = np.exp(-beta * (ev[i] - ev[i - 1])) * (A[i - 1] + 1.0)
    lam = mu + alpha * A
    if np.any(lam <= 0):
        return 1e10
    return -(np.sum(np.log(lam)) - (mu * T + (alpha / beta) * np.sum(1.0 - np.exp(-beta * (T - ev)))))


def fit_hawkes(ev, T, min_events=8):
    ev = np.asarray(ev, float)
    n = len(ev)
    if n < min_events:
        return None
    g = T / n
    res = minimize(_nll, [n / T * 0.5, 0.3 / g, 1.0 / g], args=(ev, T), method="L-BFGS-B",
                   bounds=[(1e-6, 10.0 / g), (0.0, 50.0), (1e-6, 50.0 / g)])
    if not res.success:
        return None
    mu, a, b = res.x
    return {"mu": float(mu), "alpha": float(a), "beta": float(b)}


def intensity_ratio(fit, ev, t_now):
    if fit is None:
        return None
    past = np.asarray(ev, float)[np.asarray(ev, float) < t_now]
    lam = fit["mu"] + (fit["alpha"] * np.exp(-fit["beta"] * (t_now - past)).sum() if len(past) else 0.0)
    return lam / fit["mu"]


def cascade_side(close_1h, cfg):
    """+1 up cascade, -1 down cascade, 0 neither/both; plus the two ratios. close_1h: closed 1h closes."""
    c = np.asarray(close_1h, float)[-(cfg["fit_hours"] + 1):]
    r = np.diff(np.log(c))
    T = float(len(r))
    up, dn = detect_jump_events(r, cfg["jump_sigma"], cfg["vol_window"], cfg["min_vol_periods"])
    ru = intensity_ratio(fit_hawkes(up + 0.5, T, cfg["min_events"]), up + 0.5, T)
    rd = intensity_ratio(fit_hawkes(dn + 0.5, T, cfg["min_events"]), dn + 0.5, T)
    hu, hd = ru is not None and ru >= cfg["ratio"], rd is not None and rd >= cfg["ratio"]
    return (1 if hu and not hd else -1 if hd and not hu else 0), ru, rd


def on_cycle(ctx):
    cfg, book = ctx.cfg, ctx.book
    prices = ctx.hl.mids()
    for coin in ctx.hl.liquid_perps(cfg["min_day_vlm"], cfg["top_n"]):
        main_ok = len(book.positions) < cfg["max_open"] and not book.holds(coin)
        if not main_ok and (ctx.shadow is None or ctx.shadow.holds(coin)):
            continue
        h1 = ctx.candles(coin, "1h", cfg["fit_hours"] + 5)
        if len(h1) < cfg["fit_hours"]:
            continue
        side, ru, rd = cascade_side(h1["c"].values, cfg)
        px = prices.get(coin)
        if not side or not px:
            continue
        d = ctx.candles(coin, "1d", 30)
        tr = pd.concat([d["h"] - d["l"], (d["h"] - d["c"].shift()).abs(), (d["l"] - d["c"].shift()).abs()], axis=1).max(axis=1)
        atr = float(tr.rolling(14).mean().iloc[-1])
        ctx.emit(coin, side, px, px - side * cfg["atr_mult"] * atr, cfg["risk_pct"], time_stop_h=cfg["hold_h"], tag=TAG,
                 main=main_ok, meta={"ratio_up": None if ru is None else round(ru, 2),
                                     "ratio_down": None if rd is None else round(rd, 2)})
        ctx.log.info("SIGNAL %s %s cascade ratio up %s down %s", "LONG" if side > 0 else "SHORT", coin, ru, rd)
