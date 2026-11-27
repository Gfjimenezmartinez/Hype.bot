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


def detect_trend(close, fast=10, slow=30, min_strength=0.03):
    """Parent's 17_trade_planner.detect_trend: BULLISH if close > fast > slow MA
    and (close - slow)/slow >= min_strength; BEARISH mirrored; else NEUTRAL.
    The parent smooths with a causal Butterworth low-pass; EMAs are used here
    (same idea: causal smoothing at the fast/slow periods)."""
    if len(close) < slow:
        return "NEUTRAL"
    f, s, c = float(ema(close, fast).iloc[-1]), float(ema(close, slow).iloc[-1]), float(close.iloc[-1])
    if c > f > s and (c - s) / s >= min_strength:
        return "BULLISH"
    if c < f < s and (s - c) / s >= min_strength:
        return "BEARISH"
    return "NEUTRAL"


def rsi_sma(close, n=14):
    """RSI with simple rolling means (the parent screener's compute_rsi)."""
    d = close.diff()
    g, l = d.clip(lower=0).rolling(n).mean(), (-d.clip(upper=0)).rolling(n).mean()
    return 100 - 100 / (1 + g / l.replace(0, np.nan))
