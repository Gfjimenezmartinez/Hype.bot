"""
Volatility-band study (2026-11-04) -- read-only research, public Hyperliquid
info API, no orders.

Question (user): do volatility bands (Bollinger, Keltner) give a tradeable
signal -- either fading a close outside the band, or following it as a
breakout -- net of costs?

Prior evidence says be skeptical: z-score fades ~0 (10/29), compression
breakouts worse than baseline (10/20). Squeeze (BB inside KC) is not
re-tested here; squeeze_compression_study.py already covered it.

Pre-declared design (fixed before looking at results):
  Bands: Bollinger = SMA20 +- 2 sd(close, 20). Keltner = EMA20 +- 2 ATR20.
  Signal: a close outside the band whose previous close was inside it.
    fade      trade AGAINST the break   stop 1.5 ATR14, target 1R
    breakout  trade WITH the break      stop 1.5 ATR14, target 2R
  Timeframes:
    1h   ~208 days (API limit), hold 24 bars fade / 48 breakout, stop 0.5-8%
    1d   full listing history, hold 10 bars fade / 20 breakout, stop 1-25%
    (Keltner only on 1h -- on daily it mostly duplicates Bollinger.)
  Universe: every perp with >= $3M 24h volume now (the bot's entry floor).
    Survivorship caveat: today's liquid set.
  Trade: enter at the next bar's open, stop checked before target inside a
    bar, cost 0.065% per side in R, one open trade per coin per rule.
  Baseline: for every event, 5 random bars on the same coin, same direction,
    same stop %, same target/hold. Edge = event R - mean of its baselines.
  Hypotheses: 1h {BB,KC} x {fade,breakout} x {LONG,SHORT} = 8, plus 1d BB
    x {fade,breakout} x {LONG,SHORT} = 4 -> 12. Bonferroni: an edge counts
    only if its day-clustered bootstrap CI clears zero at 0.05/12.

Usage: python vol_bands_study.py [--cache-dir DIR]
"""
import argparse
import os
import tempfile
import time

import numpy as np
import pandas as pd

import chart_pattern_study as cps

N_BAND, K_BAND, ATR_N, STOP_ATR = 20, 2.0, 14, 1.5
COST_PER_SIDE = cps.COST_PER_SIDE
N_BASELINE = 5
HYPOTHESES = 12
TF = {"1h": {"hold": {"fade": 24, "breakout": 48}, "risk": (0.005, 0.08), "bands": ("BB", "KC")},
      "1d": {"hold": {"fade": 10, "breakout": 20}, "risk": (0.01, 0.25), "bands": ("BB",)}}
TARGET_R = {"fade": 1.0, "breakout": 2.0}
WARMUP = 50


def load_daily(coin, cache_dir):
    path = os.path.join(cache_dir, f"vb_{coin}_1d.pkl")
    if os.path.exists(path) and time.time() - os.path.getmtime(path) < 12 * 3600:
        return pd.read_pickle(path)
    end = int(time.time() * 1000)
    raw = cps._post({"type": "candleSnapshot", "req": {"coin": coin, "interval": "1d",
                                                       "startTime": end - 5000 * 86400_000, "endTime": end}})
    df = pd.DataFrame(raw)
    df = df.assign(t=pd.to_datetime(df.t, unit="ms"), **{c: df[c].astype(float) for c in "ohlcv"}).set_index("t")
    df = df[["o", "h", "l", "c", "v"]].iloc[:-1]
    df.to_pickle(path)
    return df


def _atr(df, n):
    pc = df.c.shift()
    tr = pd.concat([df.h - df.l, (df.h - pc).abs(), (df.l - pc).abs()], axis=1).max(axis=1)
    return tr.rolling(n).mean()


def bands(df, kind):
    if kind == "BB":
        mid = df.c.rolling(N_BAND).mean()
        w = K_BAND * df.c.rolling(N_BAND).std()
    else:
        mid = df.c.ewm(span=N_BAND, adjust=False).mean()
        w = K_BAND * _atr(df, N_BAND)
    return (mid + w).values, (mid - w).values


def signals(df, kind):
    """Yields (t, side_of_break) at the bar whose close first leaves the band."""
    up, lo = bands(df, kind)
    c = df.c.values
    for t in range(WARMUP, len(c)):
        if np.isnan(up[t - 1]):
            continue
        if c[t] > up[t] and c[t - 1] <= up[t - 1]:
            yield t, "UP"
        elif c[t] < lo[t] and c[t - 1] >= lo[t - 1]:
            yield t, "DOWN"


def simulate(o, h, l, c, t, side, stop_pct, target_r, hold):
    if t + 2 >= len(c):
        return None, None
    e = o[t + 1]
    sl, tp = e * (1 - side * stop_pct), e * (1 + side * target_r * stop_pct)
    cost_r = 2 * COST_PER_SIDE / stop_pct
    end = min(t + 1 + hold, len(c) - 1)
    for j in range(t + 1, end + 1):
        if (side == 1 and l[j] <= sl) or (side == -1 and h[j] >= sl):
            return -1.0 - cost_r, j
        if (side == 1 and h[j] >= tp) or (side == -1 and l[j] <= tp):
            return target_r - cost_r, j
    return side * (c[end] / e - 1) / stop_pct - cost_r, end


def run_coin(coin, df, tf, rng):
    cfg = TF[tf]
    o, h, l, c = df.o.values, df.h.values, df.l.values, df.c.values
    atr = _atr(df, ATR_N).values
    rows = []
    for kind in cfg["bands"]:
        for style in ("fade", "breakout"):
            hold, tr = cfg["hold"][style], TARGET_R[style]
            busy = {1: -1, -1: -1}
            for t, brk in signals(df, kind):
                side = (1 if brk == "UP" else -1) * (1 if style == "breakout" else -1)
                if t <= busy[side] or t + 1 >= len(o) or np.isnan(atr[t]):
                    continue
                stop_pct = STOP_ATR * atr[t] / o[t + 1]
                if not (cfg["risk"][0] <= stop_pct <= cfg["risk"][1]):
                    continue
                R, j = simulate(o, h, l, c, t, side, stop_pct, tr, hold)
                if R is None:
                    continue
                busy[side] = j
                if len(c) - hold - 2 <= WARMUP:
                    continue
                base = [simulate(o, h, l, c, int(b), side, stop_pct, tr, hold)[0]
                        for b in rng.integers(WARMUP, len(c) - hold - 2, N_BASELINE)]
                base = [x for x in base if x is not None]
                rows.append({"coin": coin, "t": df.index[t], "tf": tf, "band": kind, "style": style,
                             "dir": "LONG" if side == 1 else "SHORT", "R": R,
                             "base_R": float(np.mean(base)) if base else np.nan, "stop_pct": stop_pct})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", default=os.path.join(tempfile.gettempdir(), "pattern_study_cache"))
    args = ap.parse_args()
    os.makedirs(args.cache_dir, exist_ok=True)
    coins = cps.universe()
    print(f"universe: {len(coins)} perps with >= ${cps.MIN_DAY_VLM / 1e6:.0f}M/day")
    rng = np.random.default_rng(0)
    rows = []
    for coin in coins:
        for tf, loader in (("1h", cps.load), ("1d", load_daily)):
            try:
                df = loader(coin, args.cache_dir)
            except Exception as e:
                print(f"  {coin} {tf}: skipped ({e})")
                continue
            if len(df) >= (500 if tf == "1h" else 120):
                rows += run_coin(coin, df, tf, rng)
    ev = pd.DataFrame(rows).dropna(subset=["base_R"])
    if ev.empty:
        print("no events"); return
    ev["edge"] = ev.R - ev.base_R
    print(f"\n{len(ev)} events. R net of costs; edge = R minus same-coin/same-stop random entries. "
          f"Bonferroni over {HYPOTHESES} hypotheses.")
    print(f"{'tf':3s} {'band':4s} {'style':8s} {'dir':5s} {'n':>5s} {'meanR':>7s} {'win%':>5s} {'baseR':>7s} "
          f"{'edge':>7s} {'95% CI':>17s} {'Bonf CI':>17s} {'1st half':>8s} {'2nd half':>8s}")
    for (tf, b, s, d), g in ev.groupby(["tf", "band", "style", "dir"]):
        ci, bci = cps.boot(g, "edge"), cps.boot(g, "edge", alpha=0.05 / HYPOTHESES)
        mid = g.t.sort_values().iloc[len(g) // 2]
        h1, h2 = g[g.t < mid].edge.mean(), g[g.t >= mid].edge.mean()
        flag = "  PASS" if bci[0] > 0 else ("  NEG" if bci[1] < 0 else "")
        print(f"{tf:3s} {b:4s} {s:8s} {d:5s} {len(g):5d} {g.R.mean():+7.3f} {100 * (g.R > 0).mean():5.0f} "
              f"{g.base_R.mean():+7.3f} {g.edge.mean():+7.3f} [{ci[0]:+.3f},{ci[1]:+.3f}] "
              f"[{bci[0]:+.3f},{bci[1]:+.3f}] {h1:+8.3f} {h2:+8.3f}{flag}")
    out = os.path.join(args.cache_dir, "vol_bands_events.csv")
    ev.to_csv(out, index=False)
    print(f"\nevents written to {out}")


if __name__ == "__main__":
    main()
