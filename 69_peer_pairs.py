"""
Script 69 -- Peer-pairs divergence, 2026-10-29. Signals go through
67_alt_strategy_router.py to the shadow log AND to alt_executor.py, which
trades them LIVE at alt-book size (0.5% equity risk per package; user's call
10/29 despite the negative pooled study -- the shadow grade decides whether
it stays). alt_executor sizes from `stop_dist` and exits on `live_z()`.

Why it exists: pairs_peers_study.py (10/29) tested 8 fixed, economically
linked pairs (beta-hedged residual spread, fresh |z| >= 2 cross, exit at
z = 0, stop |z| >= 4, 72h time stop). Pooled it lost -0.40%/trade net, so
it is NOT a strategy. Two after-the-fact leads were worth fresh data:
  - "revert" ETH/SOL: the only pair with a positive net mean (+0.06%,
    edge +0.35% vs random, CI -0.09..+0.75 -- not significant).
  - "follow" SOL/AVAX, SUI/APT: reversion was significantly NEGATIVE
    (edge -0.87% / -1.28%), i.e. the divergence kept going. Logged here as
    the opposite side with the same exits, so a fade's stop is a follow's
    target.
Both were found by looking at the same data they'd be judged on, so only
the shadow log written from today on counts as evidence. Grade with
alt_strategy_report.py.

Rule = the study's, unchanged (the grader replays the same z series):
  beta  = OLS slope of A's hourly log returns on B's, trailing 720 bars,
          refit every 24 bars, clipped [0.3, 3]
  spread= cumsum(r_A - beta*r_B); z vs its 168-bar mean/std, lagged a bar
"""
import numpy as np
import pandas as pd

import alt_strategy_data as data

REVERT = [("ETH", "SOL")]
FOLLOW = [("SOL", "AVAX"), ("SUI", "APT")]
BETA_BARS, REFIT, Z_BARS = 720, 24, 168
ENTRY_Z, STOP_Z, HOLD_H = 2.0, 4.0, 72
CROSS_LOOKBACK = 2      # accept a cross on either of the last 2 closed bars (a skipped hourly cycle)


def zscores(close_a, close_b):
    """Aligned closes -> DataFrame(r_a, r_b, beta, z, sd), past data only.
    sd = the spread std the z is measured in (log-return units)."""
    px = pd.concat([close_a, close_b], axis=1, keys=["a", "b"]).dropna()
    r = np.log(px).diff()
    beta = pd.Series(np.nan, index=r.index)
    for i in range(BETA_BARS, len(r), REFIT):
        a, b = r.a.iloc[i - BETA_BARS:i], r.b.iloc[i - BETA_BARS:i]
        ok = a.notna() & b.notna()
        if ok.sum() >= BETA_BARS // 2:
            beta.iloc[i] = np.clip(np.cov(a[ok], b[ok])[0, 1] / b[ok].var(), 0.3, 3.0)
    beta = beta.ffill()
    spread = (r.a - beta * r.b).fillna(0.0).cumsum()
    sd = spread.rolling(Z_BARS).std().shift(1)
    z = (spread - spread.rolling(Z_BARS).mean().shift(1)) / sd
    return pd.DataFrame({"r_a": r.a, "r_b": r.b, "beta": beta, "z": z, "sd": sd})


def evaluate(a, b, zs, mode):
    """Signal dict if |z| freshly crossed ENTRY_Z within CROSS_LOOKBACK bars
    and hasn't reached STOP_Z or come back inside. Pure logic."""
    z = zs.z.values
    if len(z) < CROSS_LOOKBACK + 2 or np.isnan(z[-1]) or np.isnan(zs.beta.iloc[-1]):
        return None
    if not (ENTRY_Z <= abs(z[-1]) < STOP_Z):
        return None
    if not any(abs(z[-k - 1]) >= ENTRY_Z > abs(z[-k - 2]) and np.sign(z[-k - 1]) == np.sign(z[-1])
               for k in range(CROSS_LOOKBACK)):
        return None
    fade = -np.sign(z[-1])                         # z > 0: A rich vs B -> short the spread
    sign = fade if mode == "revert" else -fade
    direction = "LONG_SPREAD" if sign > 0 else "SHORT_SPREAD"
    side_a, side_b = ("BUY", "SELL") if sign > 0 else ("SELL", "BUY")
    beta, sd = float(zs.beta.iloc[-1]), float(zs.sd.iloc[-1])
    stop_z = np.sign(z[-1]) * STOP_Z if mode == "revert" else 0.0   # follow is stopped by a reversion
    return {"strategy": "peer_pairs", "signal_type": mode, "key": f"{a}/{b}", "direction": direction,
            "legs": [{"market": a, "side": side_a, "weight": 1.0}, {"market": b, "side": side_b, "weight": beta}],
            "entry": float(z[-1]), "sl": float(stop_z), "beta": beta, "z": float(z[-1]), "spread_sd": sd,
            # spread distance to the stop, per $1 of leg A -> alt_executor's risk sizing
            "stop_dist": float(abs(stop_z - z[-1]) * sd), "hold_h": HOLD_H}


def scan():
    signals = []
    for mode, pairs in (("revert", REVERT), ("follow", FOLLOW)):
        for a, b in pairs:
            ca, cb = data.candles(a, "1h", 1000), data.candles(b, "1h", 1000)
            zs = zscores(ca.c, cb.c)
            sig = evaluate(a, b, zs, mode)
            if sig:
                sig["bar_time"] = str(zs.index[-1])
                signals.append(sig)
    return signals


def live_z(a, b):
    """z of the last closed bar, for alt_executor's exits."""
    return float(zscores(data.candles(a, "1h", 1000).c, data.candles(b, "1h", 1000).c).z.iloc[-1])


def exit_reason(mode, z_entry, z_now):
    """The study's exits on the current z. Same z rule both modes; which one
    is the target and which the stop flips with the mode."""
    back = np.sign(z_now) != np.sign(z_entry)
    beyond = abs(z_now) >= STOP_Z
    if mode == "revert":
        return "spread reverted through z=0 (target)" if back else "divergence hit |z|=4 (stop)" if beyond else None
    return "divergence reached |z|=4 (target)" if beyond else "spread reverted through z=0 (stop)" if back else None


def replay(zs, bar_time, sign, beta):
    """Walk forward from the bar after bar_time with the study's exits.
    Returns (gross return per $ gross, outcome, bars held) or (None, "open", None)."""
    w = zs[zs.index > pd.Timestamp(bar_time)]
    z0 = zs.z[zs.index <= pd.Timestamp(bar_time)].iloc[-1]
    acc = 0.0
    for k in range(min(HOLD_H, len(w))):
        acc += w.r_a.iloc[k] - beta * w.r_b.iloc[k]
        zk = w.z.iloc[k]
        if np.sign(zk) != np.sign(z0):
            return sign * acc / (1 + beta), "z_cross_0", k + 1
        if abs(zk) >= STOP_Z:
            return sign * acc / (1 + beta), "z_beyond_4", k + 1
    if len(w) < HOLD_H:
        return None, "open", None
    return sign * acc / (1 + beta), "time", HOLD_H


if __name__ == "__main__":
    for s in scan():
        print(s)
