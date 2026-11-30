"""b140 -- Random-forest direction classifier, daily bars (Crypto.Quant.AI.Bot.Auto/
24_classification_signals.py fit_random_forest; a different learner from b99's logistic
regression, which replayed at -0.02%/trade).

  Data    pooled daily bars of the 20 largest coins (b1's list), features per coin-day:
          returns over 1/3/7/14/30 days, 14-day RSI, 20-day vol, distance from the 50-day
          average, and BTC's 1/7-day returns. Label: next 3 days' return > 0.
  Train   a random forest (300 trees, depth 4, min 50 per leaf) on the 500 days before the
          most recent 3 (no label leakage), refitted every Monday (and on the first run).
          It only TRADES if its accuracy on the last 100 training days, predicted
          out-of-fold by a time split, beats 52%; otherwise it sits out that week.
  Signal  P(up) >= 0.58 -> LONG, <= 0.42 -> SHORT. 3-day time stop, 2 ATR stop.
  Size    1% risk, max 6 open.
"""
import numpy as np
import pandas as pd

from core import ta

CONFIG = {"start_equity": 10_000, "cycle": "1d", "cycle_offset_s": 430,
          "universe": ["BTC", "ETH", "SOL", "XRP", "BNB", "DOGE", "ADA", "AVAX", "LINK", "LTC", "BCH", "SUI",
                       "HYPE", "TRX", "DOT", "NEAR", "AAVE", "UNI", "TON", "APT"],
          "train_days": 500, "horizon_d": 3, "test_days": 100, "min_acc": 0.52, "p_long": 0.58, "p_short": 0.42,
          "atr_n": 14, "min_atr": 2.0, "max_atr": 2.0, "risk_pct": 0.01, "max_open": 6, "hold_h": 72,
          "min_bars": 120}
_state = {"model": None, "trained_on": None, "ok": False}


def features(df, btc):
    c = df["c"].astype(float)
    r = np.log(c).diff()
    f = pd.DataFrame(index=df.index)
    for n in (1, 3, 7, 14, 30):
        f[f"r{n}"] = np.log(c / c.shift(n))
    d = c.diff()
    g, l = d.clip(lower=0).rolling(14).mean(), (-d.clip(upper=0)).rolling(14).mean()
    f["rsi"] = 100 - 100 / (1 + g / l.replace(0, np.nan))
    f["vol20"] = r.rolling(20).std()
    f["dist50"] = c / c.rolling(50).mean() - 1
    bc = btc["c"].astype(float).reindex(df.index)
    f["btc1"], f["btc7"] = np.log(bc / bc.shift(1)), np.log(bc / bc.shift(7))
    return f


def train(frames, cfg):
    """frames: {coin: (features DataFrame, close Series)}. Returns (model, holdout accuracy)."""
    from sklearn.ensemble import RandomForestClassifier
    X, y, t = [], [], []
    h = cfg["horizon_d"]
    for f, c in frames.values():
        fwd = np.log(c.shift(-h) / c)
        d = f.assign(y=(fwd > 0).astype(float), fwd=fwd).dropna()
        d = d.iloc[:-h] if len(d) > h else d.iloc[:0]          # the last h days have no label yet
        d = d.iloc[-cfg["train_days"]:]
        X.append(d.drop(columns=["y", "fwd"]).values)
        y.append(d["y"].values)
        t.append(d.index.values)
    if not X:
        return None, 0.0
    X, y, t = np.vstack(X), np.concatenate(y), np.concatenate(t)
    order = np.argsort(t)
    X, y, t = X[order], y[order], t[order]
    cut = np.sort(np.unique(t))[-cfg["test_days"]] if len(np.unique(t)) > cfg["test_days"] + 50 else None
    if cut is None:
        return None, 0.0
    kw = dict(n_estimators=300, max_depth=4, min_samples_leaf=50, random_state=42, n_jobs=1)
    tr = t < cut - np.timedelta64(cfg["horizon_d"], "D")             # gap: no overlapping labels
    te = t >= cut
    if tr.sum() < 500 or te.sum() < 100:
        return None, 0.0
    acc = float((RandomForestClassifier(**kw).fit(X[tr], y[tr]).predict(X[te]) == y[te]).mean())
    return RandomForestClassifier(**kw).fit(X, y), acc


def on_cycle(ctx):
    cfg = ctx.cfg
    btc = ctx.hl.candles("BTC", "1d", cfg["train_days"] + 80)
    if len(btc) < cfg["min_bars"]:
        return
    if _state["model"] is None or ctx.now.weekday() == 0 and _state["trained_on"] != ctx.now.date():
        frames = {}
        for coin in cfg["universe"]:
            d = ctx.hl.candles(coin, "1d", cfg["train_days"] + 80)
            if len(d) >= cfg["min_bars"]:
                frames[coin] = (features(d, btc), d["c"].astype(float))
        model, acc = train(frames, cfg)
        _state.update(model=model, trained_on=ctx.now.date(), ok=model is not None and acc > cfg["min_acc"], acc=acc)
        ctx.log.info("RF retrained: holdout accuracy %.3f -> %s", acc, "TRADING" if _state["ok"] else "SITTING OUT")

    def signal(df, cfg):
        if not _state["ok"]:
            return None
        f = features(df, btc).iloc[[-1]]
        if f.isna().any(axis=None):
            return None
        p = float(_state["model"].predict_proba(f.values)[0, 1])
        if p >= cfg["p_long"]:
            return {"side": 1, "stop_level": None, "meta": {"p_up": round(p, 3), "acc": round(_state["acc"], 3)}}
        if p <= cfg["p_short"]:
            return {"side": -1, "stop_level": None, "meta": {"p_up": round(p, 3), "acc": round(_state["acc"], 3)}}
        return None
    ta.run_scan(ctx, "1d", cfg["train_days"] + 80, signal, None, coins=cfg["universe"], tag="rf_direction")
