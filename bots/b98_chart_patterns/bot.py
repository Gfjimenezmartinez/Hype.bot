"""b98 -- CLASSIC CHART PATTERNS on 1h bars (port of the main bot's chart_pattern_study, 2026-11-29).

The "lines" trader, mechanised exactly as the main bot's pre-registered study defined it:
  Pivots     fractal swing high/low, K = 3 bars each side, usable only from bar i+K (no look-ahead).
  Two-line   the last two confirmed swing highs H1->H2 and lows L1->L2 within 96 bars, the lines
             converging, the previous close inside them ("flat" = within 1%):
               ascending triangle (flat highs, rising lows)   LONG on a close above the upper line
               descending triangle (flat lows, falling highs) SHORT on a close below the lower line
               symmetric triangle (falling highs, rising lows) either way, the break's direction
               rising wedge (both rising)                     SHORT on a break down
               falling wedge (both falling)                   LONG on a break up
             stop: L2 for a long, H2 for a short.
  H&S        three swing highs in 120 bars, head >= 2% above both shoulders, shoulders within 3%;
             SHORT on the first close below the neckline, stop the right shoulder. Inverse -> LONG.
  Base       a >= 8% drop over 24 bars, then an 8-bar base with range <= 6% on >= 2x the 30-day
  reclaim    average volume; LONG on the first close above the base high, stop the base low.
  Trade      at the next price; skip if the stop is < 0.5% or > 8% away; target 2R; 48h time stop;
             1% risk x control; one position per coin; 40 most liquid perps.
Only the CLASSIC direction of each pattern is traded (9 pattern/direction pairs); each trade is
tagged with its pattern, so every pattern gets its own record.
Replay (research/ports/chart_patterns_replay.py, Binance 1h 2022+, 40 coins, 15,433 trades): -0.048R per
trade net of costs; vs 5 random same-coin entries +0.018R. Ascending-triangle longs -0.10R (t -4.8),
falling-wedge longs -0.09R; only rising-wedge shorts beat random (t 3.0) and even they are ~0 in R.
Data-collection bot; its mirror is b112.
"""
import numpy as np
import pandas as pd

TAG = "chart_pattern"
K, LOOKBACK, HS_LOOKBACK = 3, 96, 120
FLAT, HS_HEAD, HS_SHOULDERS = 0.01, 0.02, 0.03
BASE_DROP, BASE_BARS, BASE_RANGE, BASE_VOL_X = -0.08, 8, 0.06, 2.0
CLASSIC = {("ascending_triangle", 1), ("descending_triangle", -1), ("rising_wedge", -1), ("falling_wedge", 1),
           ("symmetric_triangle", 1), ("symmetric_triangle", -1), ("head_shoulders", -1),
           ("inv_head_shoulders", 1), ("base_reclaim", 1)}
CONFIG = {"start_equity": 10_000, "cycle": "1h", "cycle_offset_s": 165, "top_n": 40, "min_day_vlm": 3_000_000,
          "bars": 1000, "min_risk": 0.005, "max_risk": 0.08, "tp_r": 2.0, "hold_h": 48, "risk_pct": 0.01,
          "max_open": 6}


def pivots(h, l):
    n = len(h)
    hi, lo = np.zeros(n, bool), np.zeros(n, bool)
    for i in range(K, n - K):
        hi[i] = h[i] == h[i - K:i + K + 1].max()
        lo[i] = l[i] == l[i - K:i + K + 1].min()
    return np.flatnonzero(hi), np.flatnonzero(lo)


def _line(i1, p1, i2, p2, t):
    return p2 + (p2 - p1) / (i2 - i1) * (t - i2)


def detect_at(h, l, c, v, t, ph, pl, vol_avg):
    """All (pattern, side, stop) signals confirmed by bar t's close (main bot's detect(), one bar)."""
    out = []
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
            name = ("ascending_triangle" if hf and lu else "descending_triangle" if lf and hd else
                    "symmetric_triangle" if hd and lu else "rising_wedge" if hu and lu else
                    "falling_wedge" if hd and ld else None)
            if name:
                if c[t] > up_t:
                    out.append((name, 1, L2))
                elif c[t] < lo_t:
                    out.append((name, -1, H2))
    hs_h = ph[(ph <= t - K) & (ph >= t - HS_LOOKBACK)]
    hs_l = pl[(pl <= t - K) & (pl >= t - HS_LOOKBACK)]
    for highs, inv in ((hs_h, False), (hs_l, True)):
        if len(highs) < 3:
            continue
        a, b, cc = highs[-3:]
        if inv:
            A, B, C = l[a], l[b], l[cc]
            if not (B <= min(A, C) * (1 - HS_HEAD) and abs(A / C - 1) <= HS_SHOULDERS):
                continue
            n1, n2 = a + int(np.argmax(h[a:b + 1])), b + int(np.argmax(h[b:cc + 1]))
            if n2 != n1 and c[t] > _line(n1, h[n1], n2, h[n2], t) and c[t - 1] <= _line(n1, h[n1], n2, h[n2], t - 1):
                out.append(("inv_head_shoulders", 1, C))
        else:
            A, B, C = h[a], h[b], h[cc]
            if not (B >= max(A, C) * (1 + HS_HEAD) and abs(A / C - 1) <= HS_SHOULDERS):
                continue
            n1, n2 = a + int(np.argmin(l[a:b + 1])), b + int(np.argmin(l[b:cc + 1]))
            if n2 != n1 and c[t] < _line(n1, l[n1], n2, l[n2], t) and c[t - 1] >= _line(n1, l[n1], n2, l[n2], t - 1):
                out.append(("head_shoulders", -1, C))
    s = t - BASE_BARS
    if s - 24 >= 0 and not np.isnan(vol_avg[s - 1]):
        bh, bl = h[s:t].max(), l[s:t].min()
        if (c[s] / c[s - 24] - 1 <= BASE_DROP and bh / bl - 1 <= BASE_RANGE
                and v[s:t].mean() >= BASE_VOL_X * vol_avg[s - 1] and c[t] > bh and c[t - 1] <= bh):
            out.append(("base_reclaim", 1, bl))
    return [x for x in out if (x[0], x[1]) in CLASSIC]


def signals_last(df):
    """Signals on the LAST closed bar of df (h/l/c/v)."""
    h, l, c, v = (df[k].values.astype(float) for k in ("h", "l", "c", "v"))
    if len(c) < 300:
        return []
    ph, pl = pivots(h, l)
    vol_avg = pd.Series(v).rolling(720, min_periods=240).mean().values
    return detect_at(h, l, c, v, len(c) - 1, ph, pl, vol_avg)


def on_cycle(ctx):
    cfg, book = ctx.cfg, ctx.book
    prices = ctx.hl.mids()
    for coin in ctx.hl.liquid_perps(cfg["min_day_vlm"], cfg["top_n"]):
        main_ok = len(book.positions) < cfg["max_open"] and not book.holds(coin)
        if not main_ok and (ctx.shadow is None or ctx.shadow.holds(coin)):
            continue
        df = ctx.candles(coin, "1h", cfg["bars"])
        px = prices.get(coin)
        if df.empty or not px:
            continue
        for name, side, stop in signals_last(df):
            sp = abs(px - stop) / px
            if not (cfg["min_risk"] <= sp <= cfg["max_risk"]) or (side > 0) != (stop < px):
                continue
            m, s = ctx.emit(coin, side, px, stop, cfg["risk_pct"], target=px * (1 + side * cfg["tp_r"] * sp),
                            time_stop_h=cfg["hold_h"], tag=f"{TAG}_{name}", main=main_ok, meta={"pattern": name})
            ctx.log.info("SIGNAL %s %s %s stop %.2f%% main=%s shadow=%s", name, "LONG" if side > 0 else "SHORT",
                         coin, 100 * sp, bool(m), bool(s))
            break                                    # one pattern per coin per bar
