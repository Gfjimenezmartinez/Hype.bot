"""Small, dependency-free indicators on pandas Series/DataFrames (h/l/c columns)."""
import numpy as np
import pandas as pd


def ema(s, n):
    return s.ewm(span=n, adjust=False, min_periods=n).mean()


def atr(df, n=14):
    prev = df["c"].shift(1)
    tr = pd.concat([df["h"] - df["l"], (df["h"] - prev).abs(), (df["l"] - prev).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()


def zscore_last(series, window):
    """z of the last value vs the `window` values BEFORE it."""
    hist = series.iloc[-window - 1:-1]
    sd = hist.std()
    if len(hist) < window or not np.isfinite(sd) or sd == 0:
        return None
    return float((series.iloc[-1] - hist.mean()) / sd)
