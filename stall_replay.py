"""
Stall replay (2026-11-01) -- read-only research, public Binance futures data
(one Hyperliquid call to rank coins), no orders.

Question (user): XPL rallied to a new high, stalled on huge volume, then fell
~18% in a minute on 11/1. Does that stall predict drops on other alts?

Pre-declared design (fixed before looking at results, to avoid forking).
Thresholds were fitted to one event, so XPL is EXCLUDED from all statistics and
only reported as a check that the detector sees it. The draft "no new high for
5+ min" rule was loosened to 2 min before this ran, because XPL's own stall made
its last high 2-3 min before the break.

  Data: top 30 Hyperliquid perps by 24h volume that also list on Binance USD-M,
    excluding BTC, ETH (survivorship caveat: today's liquid set). 365 days.
    Minute bars only around hours with a new 24h high on >= 3x volume. Cost
    0.065% per side. Stops fill at the stop price, which flatters fast drops.

  Stall at minute t, over the last 9 bars W:
    - W's high exceeds the highest high of the prior 24 complete hours
    - W's high-low range < 1% of its low
    - W's mean dollar volume >= 10x the mean of the 60 bars before W
    - no new high in the last 2 bars
    One event per coin per 4h.

  Trades, all short, stop = W's high + 0.1%, exit after 4h:
    P  pre-break: enter at the next bar's open
    A  after break: within 30 bars, first close below W's low, enter next open;
       cancelled if a close reaches the stop first
    P_f, A_f  same, only if the last Binance funding print was > 0.01%/8h

  Baseline: 5 random minutes in the same coin's new-high/high-volume hours, same
  stop %, same hold, so edge = what the stall adds over shorting any breakout.
  Hypotheses: 4 -> Bonferroni. An edge counts only if the day-clustered CI of
  (trade minus baseline) clears zero at 0.05/4 and both halves agree in sign.

Usage: python -u stall_replay.py [--cache-dir DIR]
"""
import argparse
import os
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import requests

from chart_pattern_study import boot

FAPI = "https://fapi.binance.com/fapi/v1"
COST = 0.00045 + 0.0002
DAYS, TOP_N = 365, 30
W, PRE, RANGE_MAX, VOL_X, QUIET = 9, 60, 0.01, 10.0, 2
HOLD, BREAK_WINDOW, COOLDOWN, STOP_PAD = 240, 30, 240, 1.001
N_BASELINE = 5
ALPHA_B = 0.05 / 4
FUND_MIN = 0.0001
HOUR_MS, MIN_MS = 3600_000, 60_000
WORKERS = 6


def get(path, params, attempts=6):
    for i in range(attempts):
        try:
            r = requests.get(f"{FAPI}/{path}", params=params, timeout=30)
        except requests.exceptions.RequestException:
            time.sleep(5 * 2 ** i)
            continue
        if r.status_code in (418, 429):
            time.sleep(int(r.headers.get("Retry-After", 30)))
            continue
        r.raise_for_status()
        time.sleep(0.08)
        return r.json()
    raise RuntimeError("binance request failed")


def klines(sym, interval, start, end, step_ms, limit):
    rows, t = [], start
    while t < end:
        page = get("klines", {"symbol": sym, "interval": interval, "startTime": t, "endTime": end, "limit": limit})
        if not page:
            break
        rows += page
        t = page[-1][0] + step_ms
        if len(page) < limit:
            break
    df = pd.DataFrame(rows, columns=list("tohlcv") + ["ct", "qv", "n", "tbv", "tqv", "ign"])
    if df.empty:
        return df
    df = df[["t", "o", "h", "l", "c", "qv"]].astype(float).drop_duplicates("t")
    df["t"] = pd.to_datetime(df.t, unit="ms")
    return df.set_index("t")


def funding(sym, start, end):
    rows, t = [], start
    while t < end:
        page = get("fundingRate", {"symbol": sym, "startTime": t, "endTime": end, "limit": 1000})
        if not page:
            break
        rows += page
        t = page[-1]["fundingTime"] + 1
        if len(page) < 1000:
            break
    if not rows:
        return pd.Series(dtype=float)
    s = pd.Series({pd.Timestamp(r["fundingTime"], unit="ms"): float(r["fundingRate"]) for r in rows})
    return s.sort_index()


def load_coin(sym, cache_dir):
    path = os.path.join(cache_dir, f"stall_{sym}.pkl")
    if os.path.exists(path) and time.time() - os.path.getmtime(path) < 24 * 3600:
        return pd.read_pickle(path)
    end = int(time.time() * 1000)
    start = end - DAYS * 86400_000
    hourly = klines(sym, "1h", start, end, HOUR_MS, 1500).iloc[:-1]
    prior_high = hourly.h.rolling(24).max().shift(1)
    cand = hourly.index[(hourly.h > prior_high) & (hourly.qv >= 3 * hourly.qv.rolling(24).mean().shift(1))]
    spans = []
    for t in cand:
        a, b = t - pd.Timedelta(hours=2), t + pd.Timedelta(hours=7)
        if spans and a <= spans[-1][1]:
            spans[-1][1] = b
        else:
            spans.append([a, b])
    with ThreadPoolExecutor(WORKERS) as ex:
        fetched = ex.map(lambda s: klines(sym, "1m", int(s[0].timestamp() * 1000), int(s[1].timestamp() * 1000), MIN_MS, 500), spans)
        parts = [m for m in fetched if not m.empty]
    out = {"hourly": hourly, "prior_high": prior_high, "cand": cand, "segments": parts, "funding": funding(sym, start, end)}
    pd.to_pickle(out, path)
    return out


def short_trade(o, h, l, c, entry_i, stop_px):
    """Net short return from o[entry_i] held HOLD bars; None if out of data or stop already through."""
    if entry_i + HOLD >= len(c):
        return None
    entry = o[entry_i]
    if stop_px <= entry:
        return None
    dropped = bool(l[entry_i:entry_i + HOLD].min() <= entry * 0.90)     # counted whether or not the stop hit first
    for j in range(entry_i, entry_i + HOLD):
        if h[j] >= stop_px:
            return 1 - stop_px / entry - 2 * COST, dropped
    return 1 - c[entry_i + HOLD - 1] / entry - 2 * COST, dropped


def scan(data, rng):
    """Events for one coin: one row per trade type."""
    rows, cand_set = [], set(data["cand"])
    hh = data["prior_high"]
    fund = data["funding"]
    for seg in data["segments"]:
        seg = seg.loc[:, ~seg.columns.duplicated()]    # caches written before the column-name fix
        n = len(seg)
        if n < W + PRE + HOLD + BREAK_WINDOW:
            continue
        o, h, l, c, q = (seg[k].values for k in ("o", "h", "l", "c", "qv"))
        idx = seg.index
        pool = np.flatnonzero(idx.floor("h").isin(cand_set))
        pool = pool[pool + 1 + HOLD < n]
        prior = hh.reindex(idx.floor("h")).values
        last_event = -10 ** 9
        for t in range(W + PRE, n - 1):
            if t - last_event < COOLDOWN or np.isnan(prior[t]):
                continue
            a = t - W + 1
            wh, wl = h[a:t + 1].max(), l[a:t + 1].min()
            if wh <= prior[t] or (wh - wl) / wl >= RANGE_MAX:
                continue
            if h[t - QUIET + 1:t + 1].max() >= wh:
                continue
            pre_vol = q[a - PRE:a].mean()
            if pre_vol <= 0 or q[a:t + 1].mean() < VOL_X * pre_vol:
                continue
            last_event = t
            stop = wh * STOP_PAD
            f = fund[fund.index <= idx[t]]
            hot = bool(len(f) and f.iloc[-1] > FUND_MIN)
            entries = {"P": t + 1}
            for j in range(t + 1, min(t + 1 + BREAK_WINDOW, n - 1)):
                if c[j] >= stop:
                    break
                if c[j] < wl:
                    entries["A"] = j + 1
                    break
            for name, e in entries.items():
                res = short_trade(o, h, l, c, e, stop)
                if res is None:
                    continue
                stop_frac = stop / o[e] - 1
                base = []
                for b in rng.choice(pool, min(N_BASELINE, len(pool)), replace=False) if len(pool) else []:
                    br = short_trade(o, h, l, c, int(b), o[b] * (1 + stop_frac))
                    if br is not None:
                        base.append(br)
                if not base:
                    continue
                rows.append({"t": idx[t], "type": name, "hot": hot, "x": res[0], "drop10": res[1], "stop_pct": stop_frac,
                             "base": float(np.mean([b[0] for b in base])),
                             "base_drop10": float(np.mean([b[1] for b in base]))})
    return rows


def report(name, df):
    if df.empty:
        print(f"{name}: no events")
        return
    df = df.sort_values("t").copy()
    df["edge"] = df.x - df.base
    mid = len(df) // 2
    lo, hi = boot(df, "edge", alpha=ALPHA_B)
    h1, h2 = df.edge[:mid].mean(), df.edge[mid:].mean()
    ok = lo > 0 and h1 > 0 and h2 > 0
    print(f"{name:4s} n={len(df):4d} net {100 * df.x.mean():+.3f}% baseline {100 * df.base.mean():+.3f}% edge {100 * df.edge.mean():+.3f}% "
          f"bonf CI [{100 * lo:+.3f}, {100 * hi:+.3f}] h1 {100 * h1:+.3f} h2 {100 * h2:+.3f} win {100 * (df.x > 0).mean():.0f}% "
          f"avg stop {100 * df.stop_pct.mean():.2f}% >=10% drop {100 * df.drop10.mean():.1f}% vs base {100 * df.base_drop10.mean():.1f}% "
          f"{'PASS' if ok else 'fail'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", default=os.path.join(tempfile.gettempdir(), "stall_replay_cache"))
    args = ap.parse_args()
    os.makedirs(args.cache_dir, exist_ok=True)
    meta, ctxs = requests.post("https://api.hyperliquid.xyz/info", json={"type": "metaAndAssetCtxs"}, timeout=30).json()
    ranked = sorted(((float(c.get("dayNtlVlm") or 0), u["name"]) for u, c in zip(meta["universe"], ctxs)
                     if not u.get("isDelisted")), reverse=True)
    listed = {s["symbol"] for s in get("exchangeInfo", {})["symbols"] if s.get("contractType") == "PERPETUAL"}
    coins = []
    for _, name in ranked:
        sym = ("1000" + name[1:] if name.startswith("k") else name) + "USDT"
        if name not in ("BTC", "ETH", "XPL") and sym in listed:
            coins.append((name, sym))
        if len(coins) == TOP_N:
            break
    rng = np.random.default_rng(4)
    rows = []
    for k, (name, sym) in enumerate(coins, 1):
        try:
            data = load_coin(sym, args.cache_dir)
        except Exception as e:
            print(f"  {name}: skipped ({e})", flush=True)
            continue
        got = scan(data, rng)
        rows += [{**r, "coin": name} for r in got]
        print(f"  [{k}/{len(coins)}] {name}: {len(data['cand'])} candidate hours, {len(got)} trades", flush=True)
    df = pd.DataFrame(rows)
    print(f"\n{df.coin.nunique()} coins, {df.t.min():%Y-%m-%d} -> {df.t.max():%Y-%m-%d}")
    for name, sub in (("P", df[df.type == "P"]), ("A", df[df.type == "A"]),
                      ("P_f", df[(df.type == "P") & df.hot]), ("A_f", df[(df.type == "A") & df.hot])):
        report(name, sub)
    pd.set_option("display.width", 200)
    print("\nlargest wins, type P:")
    print(df[df.type == "P"].nlargest(10, "x")[["t", "coin", "x", "stop_pct", "hot"]].round(4).to_string(index=False))
    xpl = pd.DataFrame(scan(load_coin("XPLUSDT", args.cache_dir), np.random.default_rng(5)))
    print("\nXPL check (not in statistics), last 8 events:")
    print("none" if xpl.empty else xpl.sort_values("t").tail(8)[["t", "type", "x", "drop10", "stop_pct", "hot"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
