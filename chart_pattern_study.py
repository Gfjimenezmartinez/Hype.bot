"""
Chart-pattern study (2026-10-23) -- read-only research, public Hyperliquid
info API, no orders.

Question (user, after REZ 10/24): do classic chart patterns -- triangles,
wedges, head & shoulders -- and a "base after a drop, then reclaim" setup
predict the breakout direction well enough to trade, net of costs?

Prior evidence says be skeptical: the 10/20 vol-breakout study found
compression breakouts did WORSE than baseline (66% false breakouts).

Pre-declared design (fixed before looking at results, to avoid forking):
  Data: 1h bars, ~208 days (API limit), every perp with >= $3M 24h volume
    now (the bot's own entry floor). Survivorship caveat: today's liquid set.
  Pivots: fractal swing high/low, K=3 bars each side. A pivot at bar i is
    only usable from bar i+K on (no look-ahead).
  Two-line patterns (last two confirmed swing highs H1->H2 and lows L1->L2,
    all within the last 96 bars, the two lines converging, price inside
    them on the previous bar). "Flat" = the two points within 1%.
      symmetric triangle   H2 < H1, L2 > L1           trade the break, either way
      ascending triangle   highs flat, L2 > L1        classic: LONG on break up
      descending triangle  lows flat, H2 < H1         classic: SHORT on break down
      rising wedge         H2 > H1, L2 > L1           classic: SHORT on break down
      falling wedge        H2 < H1, L2 < L1           classic: LONG on break up
    Signal: close crosses the line (previous close inside). Stop: L2 for a
    long, H2 for a short.
  Head & shoulders: last three confirmed swing highs a<b<c in 120 bars,
    head >= 2% above both shoulders, shoulders within 3% of each other;
    neckline through the two troughs between them. SHORT on a close below
    the neckline; stop = right shoulder. Inverse H&S mirrored -> LONG.
  Base reclaim (the REZ idea): a >= 8% drop over 24 bars ending where an
    8-bar base starts; the base's range <= 6% and its average volume >= 2x
    the coin's trailing 30-day average. LONG on the first close above the
    base high; stop = base low.
  Trade: enter at the next bar's open. Stop as above, rejected if the stop
    is < 0.5% or > 8% away. Target 2R, time stop 48 bars, stop checked
    before target inside a bar. Cost 0.065% per side (taker + slippage),
    in R. One open trade per coin at a time.
  Baseline: for every event, 5 random bars on the same coin with the same
    direction and the same stop distance, same 2R/48h rules. The edge is
    event R minus the mean of its own 5 baselines.
  Stats: mean R, win rate, edge vs baseline with a day-clustered bootstrap
    CI, first half vs second half. 9 pre-declared hypotheses (the 5 classic
    two-line rows, symmetric both ways, H&S, inverse H&S, base reclaim) ->
    Bonferroni: an edge counts only if its CI clears zero at 0.05/9.

Usage: python chart_pattern_study.py [--cache-dir DIR]
"""
import argparse
import os
import tempfile
import time

import numpy as np
import pandas as pd
import requests

INFO_URL = "https://api.hyperliquid.xyz/info"
MIN_DAY_VLM = 3_000_000
K, LOOKBACK, HS_LOOKBACK = 3, 96, 120
FLAT, HS_HEAD, HS_SHOULDERS = 0.01, 0.02, 0.03
BASE_DROP, BASE_BARS, BASE_RANGE, BASE_VOL_X = -0.08, 8, 0.06, 2.0
MIN_RISK, MAX_RISK, TP_R, HOLD = 0.005, 0.08, 2.0, 48
COST_PER_SIDE = 0.00045 + 0.0002
N_BASELINE = 5
HYPOTHESES = 9
CLASSIC = {("ascending_triangle", "LONG"), ("descending_triangle", "SHORT"), ("rising_wedge", "SHORT"),
           ("falling_wedge", "LONG"), ("symmetric_triangle", "LONG"), ("symmetric_triangle", "SHORT"),
           ("head_shoulders", "SHORT"), ("inv_head_shoulders", "LONG"), ("base_reclaim", "LONG")}


def _post(body, attempts=8):
    for i in range(attempts):
        try:
            r = requests.post(INFO_URL, json=body, timeout=30)
        except requests.exceptions.RequestException:
            time.sleep(min(60, 5 * 2 ** i))
            continue
        if r.status_code != 429:
            r.raise_for_status()
            time.sleep(0.6)
            return r.json()
        time.sleep(min(60, 5 * 2 ** i))
    raise RuntimeError("rate limited")


def universe():
    meta, ctxs = _post({"type": "metaAndAssetCtxs"})
    return sorted(u["name"] for u, c in zip(meta["universe"], ctxs)
                  if not u.get("isDelisted") and float(c.get("dayNtlVlm") or 0) >= MIN_DAY_VLM)


def load(coin, cache_dir):
    path = os.path.join(cache_dir, f"pat_{coin}_1h.pkl")
    if os.path.exists(path) and time.time() - os.path.getmtime(path) < 6 * 3600:
        return pd.read_pickle(path)
    end = int(time.time() * 1000)
    raw = _post({"type": "candleSnapshot", "req": {"coin": coin, "interval": "1h",
                                                   "startTime": end - 5000 * 3600_000, "endTime": end}})
    df = pd.DataFrame(raw)
    df = df.assign(t=pd.to_datetime(df.t, unit="ms"), **{c: df[c].astype(float) for c in "ohlcv"}).set_index("t")
    df = df[["o", "h", "l", "c", "v"]].iloc[:-1]   # drop the still-forming bar
    df.to_pickle(path)
    return df


def pivots(h, l):
    n = len(h)
    hi, lo = np.zeros(n, bool), np.zeros(n, bool)
    for i in range(K, n - K):
        hi[i] = h[i] == h[i - K:i + K + 1].max()
        lo[i] = l[i] == l[i - K:i + K + 1].min()
    return np.flatnonzero(hi), np.flatnonzero(lo)


def _line(i1, p1, i2, p2, t):
    return p2 + (p2 - p1) / (i2 - i1) * (t - i2)


def detect(df):
    """Yields (t, pattern, direction, stop) at the bar whose CLOSE confirms the
    signal; only pivots confirmed by t are used."""
    h, l, c, v = df.h.values, df.l.values, df.c.values, df.v.values
    ph, pl = pivots(h, l)
    vol_avg = pd.Series(v).rolling(720, min_periods=240).mean().values
    for t in range(300, len(c)):
        usable_h = ph[(ph <= t - K) & (ph >= t - LOOKBACK)]
        usable_l = pl[(pl <= t - K) & (pl >= t - LOOKBACK)]
        if len(usable_h) >= 2 and len(usable_l) >= 2:
            i1, i2 = usable_h[-2], usable_h[-1]
            j1, j2 = usable_l[-2], usable_l[-1]
            H1, H2, L1, L2 = h[i1], h[i2], l[j1], l[j2]
            su, sl = (H2 - H1) / (i2 - i1), (L2 - L1) / (j2 - j1)
            up_t, up_p = _line(i1, H1, i2, H2, t), _line(i1, H1, i2, H2, t - 1)
            lo_t, lo_p = _line(j1, L1, j2, L2, t), _line(j1, L1, j2, L2, t - 1)
            if su < sl and lo_p <= c[t - 1] <= up_p and up_t > lo_t:
                hf, lf = abs(H2 / H1 - 1) <= FLAT, abs(L2 / L1 - 1) <= FLAT
                hd, hu = H2 < H1 * (1 - FLAT), H2 > H1 * (1 + FLAT)
                ld, lu = L2 < L1 * (1 - FLAT), L2 > L1 * (1 + FLAT)
                name = ("ascending_triangle" if hf and lu else
                        "descending_triangle" if lf and hd else
                        "symmetric_triangle" if hd and lu else
                        "rising_wedge" if hu and lu else
                        "falling_wedge" if hd and ld else None)
                if name:
                    if c[t] > up_t:
                        yield t, name, "LONG", L2
                    elif c[t] < lo_t:
                        yield t, name, "SHORT", H2
        hs_h = ph[(ph <= t - K) & (ph >= t - HS_LOOKBACK)]
        hs_l = pl[(pl <= t - K) & (pl >= t - HS_LOOKBACK)]
        for highs, lows, inv in ((hs_h, None, False), (hs_l, None, True)):
            if len(highs) < 3:
                continue
            a, b, cc = highs[-3:]
            if inv:
                A, B, C = l[a], l[b], l[cc]
                ok = B <= min(A, C) * (1 - HS_HEAD) and abs(A / C - 1) <= HS_SHOULDERS
                if not ok:
                    continue
                n1, n2 = a + int(np.argmax(h[a:b + 1])), b + int(np.argmax(h[b:cc + 1]))
                if n2 != n1:
                    neck_t, neck_p = _line(n1, h[n1], n2, h[n2], t), _line(n1, h[n1], n2, h[n2], t - 1)
                    if c[t] > neck_t and c[t - 1] <= neck_p:
                        yield t, "inv_head_shoulders", "LONG", C
            else:
                A, B, C = h[a], h[b], h[cc]
                ok = B >= max(A, C) * (1 + HS_HEAD) and abs(A / C - 1) <= HS_SHOULDERS
                if not ok:
                    continue
                n1, n2 = a + int(np.argmin(l[a:b + 1])), b + int(np.argmin(l[b:cc + 1]))
                if n2 != n1:
                    neck_t, neck_p = _line(n1, l[n1], n2, l[n2], t), _line(n1, l[n1], n2, l[n2], t - 1)
                    if c[t] < neck_t and c[t - 1] >= neck_p:
                        yield t, "head_shoulders", "SHORT", C
        s = t - BASE_BARS                      # base = bars s..t-1, signal on bar t
        if s - 24 >= 0 and not np.isnan(vol_avg[s - 1]):
            bh, bl = h[s:t].max(), l[s:t].min()
            if (c[s] / c[s - 24] - 1 <= BASE_DROP and bh / bl - 1 <= BASE_RANGE
                    and v[s:t].mean() >= BASE_VOL_X * vol_avg[s - 1]
                    and c[t] > bh and c[t - 1] <= bh):
                yield t, "base_reclaim", "LONG", bl


def simulate(df, t, direction, stop_pct):
    """R of a trade entered at bar t+1's open with a stop stop_pct away."""
    o, h, l, c = df.o.values, df.h.values, df.l.values, df.c.values
    if t + 2 >= len(c):
        return None, None
    e = o[t + 1]
    side = 1 if direction == "LONG" else -1
    sl, tp = e * (1 - side * stop_pct), e * (1 + side * TP_R * stop_pct)
    cost_r = 2 * COST_PER_SIDE / stop_pct
    end = min(t + 1 + HOLD, len(c) - 1)
    for j in range(t + 1, end + 1):
        if (side == 1 and l[j] <= sl) or (side == -1 and h[j] >= sl):
            return -1.0 - cost_r, j
        if (side == 1 and h[j] >= tp) or (side == -1 and l[j] <= tp):
            return TP_R - cost_r, j
    return side * (c[end] / e - 1) / stop_pct - cost_r, end


def run(coins, cache_dir):
    rng = np.random.default_rng(0)
    rows = []
    for coin in coins:
        try:
            df = load(coin, cache_dir)
        except Exception as e:
            print(f"  {coin}: skipped ({e})")
            continue
        if len(df) < 1000:
            continue
        busy_until = -1
        for t, name, direction, stop in detect(df):
            if t <= busy_until:
                continue
            e = df.o.values[t + 1] if t + 1 < len(df) else None
            if e is None:
                continue
            stop_pct = abs(e - stop) / e
            if not (MIN_RISK <= stop_pct <= MAX_RISK) or (direction == "LONG") != (stop < e):
                continue
            R, exit_j = simulate(df, t, direction, stop_pct)
            if R is None:
                continue
            busy_until = exit_j
            base = [simulate(df, int(b), direction, stop_pct)[0] for b in rng.integers(300, len(df) - HOLD - 2, N_BASELINE)]
            rows.append({"coin": coin, "t": df.index[t], "pattern": name, "dir": direction, "R": R,
                         "base_R": float(np.nanmean([x for x in base if x is not None])), "stop_pct": stop_pct})
    return pd.DataFrame(rows)


def boot(df, col, n=2000, seed=0, alpha=0.05):
    rng = np.random.default_rng(seed)
    groups = [g[col].values for _, g in df.groupby(df.t.dt.floor("D"))]
    if len(groups) < 5:
        return (np.nan, np.nan)
    means = [np.concatenate([groups[j] for j in rng.integers(0, len(groups), len(groups))]).mean() for _ in range(n)]
    return tuple(np.percentile(means, [100 * alpha / 2, 100 * (1 - alpha / 2)]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", default=os.path.join(tempfile.gettempdir(), "pattern_study_cache"))
    args = ap.parse_args()
    os.makedirs(args.cache_dir, exist_ok=True)
    coins = universe()
    print(f"universe: {len(coins)} perps with >= ${MIN_DAY_VLM / 1e6:.0f}M/day")
    ev = run(coins, args.cache_dir)
    if ev.empty:
        print("no events"); return
    ev["edge"] = ev.R - ev.base_R
    mid = ev.t.sort_values().iloc[len(ev) // 2]
    print(f"\n{len(ev)} events, {ev.t.min():%Y-%m-%d} -> {ev.t.max():%Y-%m-%d}; R net of costs; "
          f"edge = R minus same-coin/same-stop random entries. * = pre-declared hypothesis")
    print(f"{'pattern':22s} {'dir':5s} {'n':>4s} {'meanR':>7s} {'win%':>5s} {'baseR':>7s} {'edge':>7s} "
          f"{'95% CI':>17s} {'Bonf CI':>17s} {'1st half':>8s} {'2nd half':>8s}")
    for (p, d), g in ev.groupby(["pattern", "dir"]):
        ci = boot(g, "edge"); bci = boot(g, "edge", alpha=0.05 / HYPOTHESES)
        h1, h2 = g[g.t < mid].edge.mean(), g[g.t >= mid].edge.mean()
        print(f"{p:22s} {d:5s} {len(g):4d} {g.R.mean():+7.3f} {100 * (g.R > 0).mean():5.0f} {g.base_R.mean():+7.3f} "
              f"{g.edge.mean():+7.3f} [{ci[0]:+.3f},{ci[1]:+.3f}] [{bci[0]:+.3f},{bci[1]:+.3f}] {h1:+8.3f} {h2:+8.3f}"
              f"{' *' if (p, d) in CLASSIC else ''}")
    out = os.path.join(args.cache_dir, "chart_pattern_events.csv")
    ev.to_csv(out, index=False)
    print(f"\nevents written to {out}")


if __name__ == "__main__":
    main()
