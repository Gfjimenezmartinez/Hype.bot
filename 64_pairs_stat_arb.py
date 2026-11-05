"""
Script 64 -- Pairs / stat-arb with a Kalman-filtered hedge ratio, 2026-10-20.
Signals go to 67_alt_strategy_router.py's shadow log. Traded live by
alt_executor.py 10/20-10/29, then switched off there (LIVE_ENABLED) and
replaced by 69_peer_pairs.py -- see that module and alt_executor.

Two signal types per curated pair (A/B):
  - "kalman_spread": a Kalman filter tracks the live hedge ratio
    (log A = alpha + beta * log B, both random walks -- Chan, "Algorithmic
    Trading" ch.3), estimated without the current bar. The spread is the
    LEVEL log A - beta * log B over the last 30d under that ratio. A
    Student-t is fitted (scipy.stats) to it: entry beyond the
    fitted 10th/90th percentile, target the fitted median, stop beyond the
    1st/99th.
  - "relative_move": A outran B by >= 2.5% over 24h -> fade it for 5 days
    (the user's 10/16 ETH/BTC trade). 2020-2026 daily history: next-day
    CONTINUATION on average, a not-significant +0.55% at 5 days (CI
    -0.24..+1.32, better in 2025-26) -- graded here to find out.

Regime gate ("Correlated"): 30d correlation of hourly returns >= 0.75,
plus, for kalman_spread, an Engle-Granger p < 0.10 on the same 30d --
re-tested every scan so a pair whose relationship breaks stops trading.

Why curated pairs and not a scan: the 10/20 walk-forward study
(pairs_study.py) found cointegration-selected pairs from all 276 did no
better than random pairs out of sample -- scanning mostly finds noise.
"""
import numpy as np
from scipy import stats

import alt_strategy_data as data

PAIRS = [("ETH", "BTC"), ("SOL", "ETH"), ("SOL", "BTC"), ("BNB", "BTC"), ("AVAX", "SOL"), ("LINK", "ETH")]
FORM_BARS = 720
MIN_CORR = 0.75
MAX_COINT_P = 0.10             # live Engle-Granger gate for kalman_spread; looser than 0.05
                               # since only 6 curated pairs are tested (not a 276-pair scan)
ENTRY_Q, STOP_Q = 0.10, 0.01
KALMAN_DELTA = 1e-5            # state drift: small = slowly varying hedge ratio
REL_MOVE_MIN, REL_MOVE_HOLD_H = 0.025, 120


def kalman_hedge(y, x, delta=KALMAN_DELTA):
    """Returns (beta, alpha, spread) arrays. spread[t] = y[t] - (alpha+beta*x[t])
    using the state BEFORE seeing bar t (prior), i.e. the innovation."""
    n = len(y)
    q = delta / (1 - delta) * np.eye(2)
    state, P = np.array([1.0, 0.0]), np.eye(2)
    r = np.var(np.diff(y)) if n > 2 else 1e-4
    beta, alpha, spread = np.empty(n), np.empty(n), np.empty(n)
    for t in range(n):
        P = P + q
        h = np.array([x[t], 1.0])
        e = y[t] - h @ state
        s = h @ P @ h + r
        k = P @ h / s
        beta[t], alpha[t], spread[t] = state[0], state[1], e
        state = state + k * e
        P = P - np.outer(k, h) @ P
    return beta, alpha, spread


def coint_pvalue(logA, logB):
    """Engle-Granger p-value on the formation window, current bar excluded.
    Re-run every scan, so a pair whose relationship broke stops trading."""
    from statsmodels.tsa.stattools import coint
    try:
        return float(coint(logA[-FORM_BARS - 1:-1], logB[-FORM_BARS - 1:-1])[1])
    except Exception:
        return 1.0


def evaluate_spread(a, b, logA, logB, rets_corr, coint_p=None):
    """Pure logic on aligned log-price arrays. Returns a signal dict or None.
    coint_p: when given, the spread signal also requires p < MAX_COINT_P."""
    if rets_corr < MIN_CORR or len(logA) < FORM_BARS + 50:
        return None
    if coint_p is not None and coint_p >= MAX_COINT_P:
        return None
    beta, _, _ = kalman_hedge(logA, logB)
    b_now = beta[-1]   # prior state: estimated without the current bar
    # Spread LEVEL under today's hedge ratio across the formation window --
    # not the Kalman innovation, which with a free intercept is just one-bar
    # noise (+/-0.26% on ETH/BTC, found 10/20) and would trade hourly wiggles.
    spread = logA[-FORM_BARS - 1:] - b_now * logB[-FORM_BARS - 1:]
    df_, loc, scale = stats.t.fit(spread[:-1])   # exclude the current bar from its own fit
    lo, hi = stats.t.ppf([ENTRY_Q, 1 - ENTRY_Q], df_, loc, scale)
    stop_lo, stop_hi = stats.t.ppf([STOP_Q, 1 - STOP_Q], df_, loc, scale)
    cur = spread[-1]
    if b_now <= 0:
        return None
    if cur <= stop_lo or cur >= stop_hi:
        return None   # already past its own stop: a broken relationship, not a reversion setup
    if cur <= lo:
        direction, stop = "LONG_SPREAD", stop_lo      # long A, short beta*B
    elif cur >= hi:
        direction, stop = "SHORT_SPREAD", stop_hi     # short A, long beta*B
    else:
        return None
    side_a, side_b = ("BUY", "SELL") if direction == "LONG_SPREAD" else ("SELL", "BUY")
    return {"strategy": "pairs", "signal_type": "kalman_spread", "key": f"{a}/{b}", "direction": direction,
            "legs": [{"market": a, "side": side_a, "weight": 1.0}, {"market": b, "side": side_b, "weight": float(b_now)}],
            "entry": float(cur), "sl": float(stop), "tp": float(loc), "beta": float(b_now),
            "q_lo": float(lo), "q_hi": float(hi), "t_df": float(df_), "corr": float(rets_corr)}


def evaluate_relative_move(a, b, closeA, closeB, rets_corr):
    """A outran/lagged B by >= REL_MOVE_MIN over the last 24 closed bars."""
    if rets_corr < MIN_CORR or len(closeA) < 25:
        return None
    gap = np.log(closeA[-1] / closeA[-25]) - np.log(closeB[-1] / closeB[-25])
    if abs(gap) < REL_MOVE_MIN:
        return None
    direction = "SHORT_SPREAD" if gap > 0 else "LONG_SPREAD"
    side_a, side_b = ("SELL", "BUY") if gap > 0 else ("BUY", "SELL")
    return {"strategy": "pairs", "signal_type": "relative_move", "key": f"{a}/{b}", "direction": direction,
            "legs": [{"market": a, "side": side_a, "weight": 1.0}, {"market": b, "side": side_b, "weight": 1.0}],
            "entry": float(gap), "gap_24h_pct": float(gap * 100), "hold_h": REL_MOVE_HOLD_H,
            "sl": float(gap + np.sign(gap) * REL_MOVE_MIN), "corr": float(rets_corr)}


def scan():
    signals = []
    for a, b in PAIRS:
        ca, cb = data.candles(a, "1h", 1000), data.candles(b, "1h", 1000)
        both = ca[["c"]].join(cb[["c"]], lsuffix="_a", rsuffix="_b", how="inner").dropna()
        if len(both) < FORM_BARS + 50:
            continue
        logs = np.log(both.values)
        corr = float(np.corrcoef(np.diff(logs[-FORM_BARS:, 0]), np.diff(logs[-FORM_BARS:, 1]))[0, 1])
        p = coint_pvalue(logs[:, 0], logs[:, 1]) if corr >= MIN_CORR else 1.0
        for sig in (evaluate_spread(a, b, logs[:, 0], logs[:, 1], corr, coint_p=p),
                    evaluate_relative_move(a, b, both.values[:, 0], both.values[:, 1], corr)):
            if sig:
                sig["bar_time"] = str(both.index[-1])
                sig["coint_p"] = p   # recorded on relative_move too, not gated (it's a fade, not a spread)
                signals.append(sig)
    return signals


if __name__ == "__main__":
    for s in scan():
        print(s)
