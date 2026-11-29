"""b99 -- ML DIRECTION: confidence-gated logistic regression on daily bars (port of the main bot's
23/24/25 ML scripts, 2026-11-29).

Per coin (20 most liquid perps), once a day at the daily close:
  Features  RSI(14), 20d return vol, volume / 20d average, log-return lags 1/2/3/5/10, volume lags
            1/2/3/5/10, 50d percentile of today's return, 50d percentile of Bollinger width --
            the main bot's add_features() minus (a) its regime / Bayesian / Kalman ensemble columns
            (costly to refit causally; the Kalman forecast had out-of-sample R^2 -67% in the main
            bot) and (b) funding (years of hourly funding per coin is dozens of API calls a day).
  Target    sign of the next day's log return.
  Model     standardised logistic regression. Chronological 70/30 split of the history:
            the confidence threshold (0.55-0.75) is picked by 5-fold TimeSeriesSplit CV on the 70%
            (needs >= 15% coverage); the 30% must show held-out confident accuracy beating 2,000
            label permutations at p < 0.10 -- otherwise FLAT. Then refit on everything for the call.
  Trade     LONG if P(up) >= threshold, SHORT if <= 1 - threshold; hold 24h; disaster stop
            2 x ATR(14); 1% risk x control; max 6 open; refit monthly (cached in state).
Walk-forward replay (research/ports/ml_direction_replay.py, Binance daily, 20 coins, monthly refits):
the gate passed in 11% of coin-months; 527 trades, -0.02% per trade net (t -0.4), 53% hit rate.
No edge -- a data-collection bot.
"""
import numpy as np
import pandas as pd

TAG = "ml_direction"
CONFIG = {"start_equity": 10_000, "cycle": "1d", "cycle_offset_s": 660, "top_n": 20, "min_day_vlm": 3_000_000,
          "history_d": 1500, "min_rows": 365, "thresholds": [0.55, 0.60, 0.65, 0.70, 0.75], "min_cov": 0.15,
          "perm_n": 2000, "perm_alpha": 0.10, "perm_min_n": 15, "hold_h": 24, "atr_n": 14, "atr_mult": 2.0,
          "risk_pct": 0.01, "max_open": 6}


def _rsi(c, n=14):
    d = c.diff()
    up, dn = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean(), (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))


def features(daily, funding=None):
    """daily: o/h/l/c/v on CLOSED days. Returns (X, y) aligned; y = sign of next day's log return
    (NaN on the last row, which is the row the live call predicts from)."""
    c, v = daily["c"].astype(float), daily["v"].astype(float)
    r = np.log(c).diff()
    f = pd.DataFrame(index=daily.index)
    f["rsi"] = _rsi(c)
    f["vol_20"] = r.rolling(20).std()
    f["vol_ratio"] = v / v.rolling(20).mean()
    for k in (1, 2, 3, 5, 10):
        f[f"r_lag{k}"] = r.shift(k - 1)            # lag1 = today's return (known at today's close)
        f[f"v_lag{k}"] = np.log1p(v.shift(k - 1))
    f["roll_q"] = r.rolling(50).rank(pct=True)
    mid, sd = c.rolling(20).mean(), c.rolling(20).std()
    f["bb_pctile"] = (4 * sd / mid).rolling(50).rank(pct=True)
    if funding is not None:
        fr = funding.reindex(daily.index).ffill()
        f["funding"] = fr
        f["funding_extreme"] = fr.abs().rolling(30).rank(pct=True)
    y = np.sign(r.shift(-1))
    keep = f.notna().all(axis=1)
    return f[keep], y[keep]


def _fit(X, y):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    m = Pipeline([("s", StandardScaler()), ("lr", LogisticRegression(max_iter=1000))])
    m.fit(X, y)
    return m


def _p_up(m, X):
    return m.predict_proba(X)[:, list(m.classes_).index(1)]


def calibrate(X, y, cfg):
    from sklearn.model_selection import TimeSeriesSplit
    ok = {t: [0, 0, 0] for t in cfg["thresholds"]}      # correct, confident, seen
    for tr, va in TimeSeriesSplit(5).split(X):
        m = _fit(X.iloc[tr], y.iloc[tr])
        p, yv = _p_up(m, X.iloc[va]), y.iloc[va].values
        for t in cfg["thresholds"]:
            conf = (p >= t) | (p <= 1 - t)
            ok[t][2] += len(yv); ok[t][1] += int(conf.sum())
            ok[t][0] += int((np.where(p[conf] >= 0.5, 1, -1) == yv[conf]).sum())
    best, acc = None, -1
    for t, (cr, cf, n) in ok.items():
        if cf / max(n, 1) >= cfg["min_cov"] and cf and cr / cf > acc:
            best, acc = t, cr / cf
    return best


def train(X, y, cfg, rng=None):
    """Main bot's get_ml_signal() gate: returns (model fit on all, threshold) or None if not significant."""
    X, y = X[y != 0], y[y != 0]
    if len(X) < cfg["min_rows"]:
        return None
    n_tr = int(0.7 * len(X))
    t = calibrate(X.iloc[:n_tr], y.iloc[:n_tr], cfg)
    if t is None:
        return None
    m = _fit(X.iloc[:n_tr], y.iloc[:n_tr])
    p, yt = _p_up(m, X.iloc[n_tr:]), y.iloc[n_tr:].values
    conf = (p >= t) | (p <= 1 - t)
    if conf.sum() < cfg["perm_min_n"]:
        return None
    pred, yc = np.where(p[conf] >= 0.5, 1, -1), yt[conf]
    acc = (pred == yc).mean()
    rng = rng or np.random.default_rng(42)
    perm = np.array([(pred == rng.permutation(yc)).mean() for _ in range(cfg["perm_n"])])
    if (perm >= acc).mean() >= cfg["perm_alpha"]:
        return None
    return _fit(X, y), t


_MODELS = {}                                           # (coin, month) -> (model, threshold) or None


def on_cycle(ctx):
    cfg, book = ctx.cfg, ctx.book
    month = str(pd.Timestamp(ctx.now).to_period("M"))
    prices = ctx.hl.mids()
    for coin in ctx.hl.liquid_perps(cfg["min_day_vlm"], cfg["top_n"]):
        main_ok = len(book.positions) < cfg["max_open"] and not book.holds(coin)
        if not main_ok and (ctx.shadow is None or ctx.shadow.holds(coin)):
            continue
        d = ctx.candles(coin, "1d", cfg["history_d"])
        if len(d) < cfg["min_rows"] + 60:
            continue
        X, y = features(d)
        key = (coin, month)
        if key not in _MODELS:                              # refit once a month (and after a restart)
            _MODELS[key] = train(X.iloc[:-1], y.iloc[:-1], cfg)
            ctx.log.info("ML %s %s: %s", coin, month, "FLAT (not significant)" if _MODELS[key] is None
                         else f"trading, threshold {_MODELS[key][1]:.2f}")
        if _MODELS[key] is None:
            continue
        m, t = _MODELS[key]
        p = float(_p_up(m, X.iloc[[-1]])[0])
        side = 1 if p >= t else -1 if p <= 1 - t else 0
        px = prices.get(coin)
        if not side or not px:
            continue
        tr = pd.concat([d["h"] - d["l"], (d["h"] - d["c"].shift()).abs(), (d["l"] - d["c"].shift()).abs()], axis=1).max(axis=1)
        atr = float(tr.rolling(cfg["atr_n"]).mean().iloc[-1])
        stop = px - side * cfg["atr_mult"] * atr
        m_, s_ = ctx.emit(coin, side, px, stop, cfg["risk_pct"], time_stop_h=cfg["hold_h"], tag=TAG, main=main_ok,
                          meta={"p_up": round(p, 3), "threshold": t})
        ctx.log.info("SIGNAL %s %s p_up %.3f (threshold %.2f) main=%s shadow=%s", "LONG" if side > 0 else "SHORT",
                     coin, p, t, bool(m_), bool(s_))
