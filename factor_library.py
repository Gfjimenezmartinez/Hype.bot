"""Shared statistical-feature primitives.

Origin: while reviewing quant-finance repos for portable ideas (2026-09-11,
prompted by Microsoft Qlib's Alpha158/360 factor-library pattern -- one
canonical, reusable feature implementation instead of each model re-deriving
its own), audited this suite for the analogous scattering. On inspection
most of the momentum feature set (RSI, accel, bb_pctile, z_ext, funding_fuel)
is NOT actually duplicated -- it all already lives in one place,
27_momentum_screener.py's compute_features(). Building a large new factor
library on top of that would be adding structure the codebase doesn't need.

The one thing that WAS genuinely duplicated: the plain rolling z-score
formula `(current - mean) / std`, independently hand-written three times --
27_momentum_screener.py's vol_z, majors_breakout.py's breakout_zscore, and
majors_breakout.py's cascade_zscore -- each with its own slightly different
NaN/zero-std guard. That's the real risk (a formula fix in one place quietly
not reaching the other two) and the only thing extracted here.
"""

import numpy as np
import pandas as pd


def zscore(current: float, mean: float, std: float):
    """Standard (current - mean) / std.

    Returns None -- not 0.0 -- when std is zero, NaN, or missing. Callers
    decide what "can't evaluate" means for them: 27_momentum_screener.py's
    vol_z treats it as neutral (falls back to 0.0), majors_breakout.py's
    breakout/cascade signals treat it as "skip this signal entirely" (bail
    out of the function). Keeping that decision at the call site preserves
    each signal's original behavior exactly.
    """
    if std is None:
        return None
    std = float(std)
    if not std or np.isnan(std):
        return None
    return (float(current) - float(mean)) / std


def rolling_zscore_last(series: pd.Series, window: int):
    """Z-score of `series`'s last value against its own trailing `window`-bar
    mean/std, both computed INCLUDING the last value -- the convention
    27_momentum_screener.py's vol_z and majors_breakout.py's per-bar vol_z
    both already use (as opposed to the baseline-slice convention
    majors_breakout's breakout/cascade z-scores use, which excludes the
    current bar -- those compute zscore() directly on a pre-sliced baseline
    instead of calling this helper).

    Returns None if there isn't enough history or std is degenerate.
    """
    if series is None or len(series) < window:
        return None
    mean = series.rolling(window).mean().iloc[-1]
    std = series.rolling(window).std().iloc[-1]
    return zscore(series.iloc[-1], mean, std)


def efficiency_ratio(closes: pd.Series, n: int):
    """Kaufman efficiency ratio over the last `n` bar-to-bar changes:
    |close[-1] - close[-1-n]| / sum(|close[t] - close[t-1]|), in [0, 1].
    ~1 = clean one-way trend (every bar moved the same way), ~0 = chop
    (lots of movement, no net progress).

    Added 2026-10-05: replay of 290 bot-only round trips since 9/16 found
    entries at LOW 1h ER (n=10, < 0.2) lost -$1.27/trade vs -$0.03 for the
    rest, in both halves of the sample -- but tail-driven and one of ~15
    configs tried, so it's SHADOW-LOGGED only (30_live_executor's
    _log_shadow_efficiency_ratio), not a live veto.

    Pass only CLOSED bars (drop a still-forming last bar first). Returns
    None if there isn't enough history or the window never moved.
    """
    if closes is None or n < 1 or len(closes) < n + 1:
        return None
    w = np.asarray(closes.iloc[-(n + 1):], dtype=float)
    if not np.all(np.isfinite(w)):
        return None
    path = np.abs(np.diff(w)).sum()
    if path <= 0:
        return None
    return float(abs(w[-1] - w[0]) / path)
