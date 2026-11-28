"""Features for the leader-imitation model (b46; research/copytrade/imitate_study.py).

One function, used by BOTH the training script and the live bot, so the model sees the
same numbers in both places. raw_features(df) row t uses bars up to and including bar t;
a decision made during hour T must use the row of the last CLOSED bar (T-1):
  live:     raw_features(closed 1h bars).iloc[-1]
  training: raw_features(df).shift(1) stamped at bar open T  (same thing)
"""
import numpy as np
import pandas as pd

FEATS = ["r1", "r4", "r24", "r72", "r168", "vol24", "vol168", "z24", "rsi14", "range_pos", "vlm_z",
         "btc_r4", "btc_r24", "btc_vol168"]
MIN_BARS = 340            # 168h range/vol windows + 168h returns, with room


def _rsi(c, n=14):
    d = c.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))


def raw_features(df):
    """DataFrame of coin features (no BTC columns) indexed like df (1h bars: o h l c v)."""
    c = df["c"].astype(float)
    lc = np.log(c)
    r = lc.diff()
    x = pd.DataFrame(index=df.index)
    for h in (1, 4, 24, 72, 168):
        x[f"r{h}"] = lc - lc.shift(h)
    x["vol24"] = r.rolling(24).std()
    x["vol168"] = r.rolling(168).std()
    x["z24"] = x["r24"] / (x["vol168"] * np.sqrt(24))
    x["rsi14"] = _rsi(c)
    hi, lo = df["h"].astype(float).rolling(168).max(), df["l"].astype(float).rolling(168).min()
    x["range_pos"] = (c - lo) / (hi - lo).replace(0, np.nan)
    v = df["v"].astype(float)
    x["vlm_z"] = np.log((v.rolling(24).sum() / (v.rolling(168).sum() / 7)).replace(0, np.nan))
    return x


def add_btc(x, btc_x):
    x = x.copy()
    b = btc_x.reindex(x.index)
    x["btc_r4"], x["btc_r24"], x["btc_vol168"] = b["r4"], b["r24"], b["vol168"]
    return x


def live_row(coin_df, btc_df):
    """Feature dict for a decision now, from CLOSED 1h bars; None if history is short or NaN."""
    if len(coin_df) < MIN_BARS or len(btc_df) < MIN_BARS:
        return None
    x = add_btc(raw_features(coin_df), raw_features(btc_df)).iloc[-1]
    if x[FEATS].isna().any():
        return None
    return {k: float(x[k]) for k in FEATS}
