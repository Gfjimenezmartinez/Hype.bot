"""b97 -- KALMAN-HEDGE COINTEGRATION PAIRS (port of the main bot's 64_pairs_stat_arb 'kalman_spread',
with 28_pairs_trading's cointegration gate; 2026-11-29). Portfolio bot, hourly.

  Pairs   ETH/BTC, SOL/ETH, SOL/BTC, BNB/BTC, AVAX/SOL, LINK/ETH (the main bot's curated list).
  Gate    30-day (720h) correlation of hourly log returns >= 0.75 AND Engle-Granger p < 0.10 on
          the formation window (current bar excluded) -- re-tested every hour.
  Hedge   Kalman filter on log A = alpha + beta log B (random-walk state, delta 1e-5) over the last
          1,000 bars; beta = the prior state at the last bar.
  Signal  spread LEVEL log A - beta log B over the last 720 bars; Student-t fit (current bar
          excluded). Beyond the 10th percentile -> long the spread (long A, short beta x B);
          beyond the 90th -> short it. Skip if already past the 1st/99th (a broken relationship).
  Exits   spread back to the fitted median (target), beyond the 1st/99th (stop), or 168h.
  Size    A leg = 1% of equity / |entry spread - stop spread| (capped at 50% of equity), B leg =
          beta x A; packages are netted per coin; 25% disaster stop per leg.
The main bot's record for this exact signal: 13 shadow signals, 0 wins, -2.11% each (it was
switched off). Replay (research/ports/pairs_kalman_replay.py, Binance 1h 2022+, 408 packages):
-0.46% per package (day-clustered t -1.78), 27% wins, 68% stopped out, every pair negative, both
halves negative -- stretched spreads kept stretching. Data-collection bot; its mirror is b114.
"""
import numpy as np
import pandas as pd

TAG = "pairs_kalman"
CONFIG = {"start_equity": 10_000, "cycle": "1h", "cycle_offset_s": 330, "shadow": False, "score_by": "equity",
          "pairs": [["ETH", "BTC"], ["SOL", "ETH"], ["SOL", "BTC"], ["BNB", "BTC"], ["AVAX", "SOL"], ["LINK", "ETH"]],
          "form_bars": 720, "kalman_bars": 1000, "min_corr": 0.75, "max_coint_p": 0.10, "delta": 1e-5,
          "entry_q": 0.10, "stop_q": 0.01, "max_hold_h": 168, "risk_pct": 0.01, "max_leg_pct": 0.50,
          "band": 0.35, "disaster_stop": 0.25}


def kalman_beta(y, x, delta):
    """Prior-state hedge ratio at the last bar (main bot's kalman_hedge, last value)."""
    q = delta / (1 - delta) * np.eye(2)
    st, P = np.array([1.0, 0.0]), np.eye(2)
    r = np.var(np.diff(y)) if len(y) > 2 else 1e-4
    beta = st[0]
    for t in range(len(y)):
        P = P + q
        h = np.array([x[t], 1.0])
        e = y[t] - h @ st
        s = h @ P @ h + r
        k = P @ h / s
        beta = st[0]
        st = st + k * e
        P = P - np.outer(k, h) @ P
    return float(beta)


def evaluate(la, lb, cfg):
    """Pure: package dict (dir, beta, stop, target, entry) or None, from aligned log closes."""
    from scipy import stats
    from statsmodels.tsa.stattools import coint
    F = cfg["form_bars"]
    if len(la) < max(F + 50, cfg["kalman_bars"]):
        return None
    corr = float(np.corrcoef(np.diff(la[-F:]), np.diff(lb[-F:]))[0, 1])
    if corr < cfg["min_corr"]:
        return None
    try:
        p = float(coint(la[-F - 1:-1], lb[-F - 1:-1])[1])
    except Exception:
        p = 1.0
    if p >= cfg["max_coint_p"]:
        return None
    beta = kalman_beta(la[-cfg["kalman_bars"]:], lb[-cfg["kalman_bars"]:], cfg["delta"])
    if beta <= 0:
        return None
    spread = la[-F - 1:] - beta * lb[-F - 1:]
    df_, loc, sc = stats.t.fit(spread[:-1])
    lo, hi = stats.t.ppf([cfg["entry_q"], 1 - cfg["entry_q"]], df_, loc, sc)
    slo, shi = stats.t.ppf([cfg["stop_q"], 1 - cfg["stop_q"]], df_, loc, sc)
    cur = float(spread[-1])
    if cur <= slo or cur >= shi or lo < cur < hi:
        return None
    d = 1 if cur <= lo else -1
    return {"dir": d, "beta": beta, "stop": float(slo if d > 0 else shi), "target": float(loc), "entry": cur,
            "corr": round(corr, 3), "coint_p": round(p, 4)}


def net_targets(pkgs, equity, cfg):
    out = {}
    for p in pkgs.values():
        leg = min(cfg["max_leg_pct"] * equity, cfg["risk_pct"] * equity / max(abs(p["entry"] - p["stop"]), 1e-6))
        out[p["a"]] = out.get(p["a"], 0.0) + p["dir"] * leg
        out[p["b"]] = out.get(p["b"], 0.0) - p["dir"] * p["beta"] * leg
    return {c: v for c, v in out.items() if abs(v) > 1e-9}


def on_cycle(ctx):
    cfg = ctx.cfg
    pkgs = ctx.state.setdefault("packages", {})
    prices = ctx.hl.mids()
    now = pd.Timestamp(ctx.now)
    for key, p in list(pkgs.items()):
        pa, pb = prices.get(p["a"]), prices.get(p["b"])
        if not (pa and pb):
            continue
        s = np.log(pa) - p["beta"] * np.log(pb)
        age = (now - pd.Timestamp(p["opened"])).total_seconds() / 3600
        why = ("stop" if (s - p["stop"]) * p["dir"] <= 0 else "target" if (s - p["target"]) * p["dir"] >= 0
               else "time" if age >= cfg["max_hold_h"] else None)
        if why:
            ctx.log.info("close %s (%s) after %.0fh, spread %.4f", key, why, age, s)
            del pkgs[key]
    for a, b in cfg["pairs"]:
        key = f"{a}/{b}"
        if key in pkgs:
            continue
        da = ctx.hl.candles(a, "1h", cfg["kalman_bars"] + 20)
        db = ctx.hl.candles(b, "1h", cfg["kalman_bars"] + 20)
        both = pd.concat([da["c"], db["c"]], axis=1, keys=["a", "b"]).dropna()
        sig = evaluate(np.log(both["a"].values), np.log(both["b"].values), cfg)
        if sig is None or not (prices.get(a) and prices.get(b)):
            continue
        pkgs[key] = dict(sig, a=a, b=b, opened=str(now))
        ctx.log.info("open %s: %s spread (beta %.3f, corr %.2f, coint p %.3f) entry %.4f stop %.4f target %.4f",
                     key, "LONG" if sig["dir"] > 0 else "SHORT", sig["beta"], sig["corr"], sig["coint_p"],
                     sig["entry"], sig["stop"], sig["target"])
    tg = net_targets(pkgs, ctx.book.equity(), cfg)
    ctx.portfolio.rebalance(ctx, tg, band=cfg["band"], stop_pct=cfg["disaster_stop"], tag=TAG,
                            meta={c: {"packages": [k for k, p in pkgs.items() if c in (p["a"], p["b"])]} for c in tg})
