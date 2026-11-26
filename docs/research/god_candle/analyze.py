"""God-candle event study on the 8 report assets (research only, no bot code).

Definition (volatility-scaled): a bar whose intrabar move from its open reaches
k x ATR14 (ATR from PRIOR bars only). Up = (high-open)/ATR, down = (open-low)/ATR.

1. Catalog: counts per coin / TF / direction for k = 3, 4, 5.
2. Ride test: inside each event-TF bar, walk the lower-TF sub-bars; a trigger
   fires the first time price reaches open +/- m x ATR. Entry at that level (or the
   sub-bar open if it gapped through) + slippage; 1-ATR stop; three exit variants.
   This is run on EVERY trigger, not just the bars that became god candles.
3. Precursors: event rate and trade R by quintile of setup features known at the
   prior bar's close.
"""
import os, numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
D = os.path.join(HERE, "data")
ASSETS = ["BTC", "ETH", "SOL", "XRP", "HYPE", "ZEC", "PAXG", "PENGU"]
MS = {"15m": 900_000, "1h": 3_600_000, "4h": 14_400_000, "1d": 86_400_000}
PAIRS = [("1h", "15m"), ("4h", "1h"), ("1d", "4h")]
SLIP = {"BTC": .0005, "ETH": .0005, "PAXG": .0005, "SOL": .001, "XRP": .001, "HYPE": .001, "ZEC": .002, "PENGU": .002}
FEE, STOP_SLIP = .00045, .002
TRAIL_ATR, EXTRA_BARS = 1.5, 3
ENTRY_MODE, SLIP_MULT = "level", 1.0
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500)


def load(coin, tf):
    d = pd.read_csv(os.path.join(D, f"{coin}_{tf}.csv"))
    d["t"] = d["t"].astype("int64")
    pc = d.c.shift(1)
    tr = pd.concat([d.h - d.l, (d.h - pc).abs(), (d.l - pc).abs()], axis=1).max(axis=1)
    d["atr"] = tr.rolling(14).mean().shift(1)
    d["atr5"] = tr.rolling(5).mean().shift(1)
    d["atr50"] = tr.rolling(50).mean().shift(1)
    d["upk"] = (d.h - d.o) / d.atr
    d["dnk"] = (d.o - d.l) / d.atr
    d["up%"] = d.h / d.o - 1
    d["dn%"] = 1 - d.l / d.o
    # setup features known at the previous bar's close
    d["comp"] = d.atr5 / d.atr50
    d["mom"] = (d.c.shift(1) - d.c.shift(7)) / d.atr
    d["vratio"] = d.v.shift(1) / d.v.rolling(20).mean().shift(1)
    d["dist_hi"] = (d.c.shift(1) - d.h.rolling(20).max().shift(1)) / d.atr
    d["dist_lo"] = (d.l.rolling(20).min().shift(1) - d.c.shift(1)) / d.atr
    return d.dropna(subset=["atr", "atr50"]).reset_index(drop=True)


def funding(coin):
    f = pd.read_csv(os.path.join(D, f"{coin}_funding.csv")).sort_values("time")
    return f


# ---------------------------------------------------------------- 1. catalog
cat = []
bars = {}
for coin in ASSETS:
    for tf in MS:
        if tf == "15m":
            continue
        d = load(coin, tf); bars[(coin, tf)] = d
        days = (d.t.iloc[-1] - d.t.iloc[0]) / 86_400_000
        r = {"tf": tf, "coin": coin, "days": int(days)}
        for k in (3, 4, 5):
            r[f"up{k}"] = int((d.upk >= k).sum()); r[f"dn{k}"] = int((d.dnk >= k).sum())
        r["up4_med%"] = round(d.loc[d.upk >= 4, "up%"].median() * 100, 1)
        r["up30%"] = int((d["up%"] >= .30).sum())
        cat.append(r)
cat = pd.DataFrame(cat)
print("=" * 100); print("1. EVENT CATALOG  (counts of bars reaching k x ATR from the open)"); print("=" * 100)
print(cat.to_string(index=False))

# ---------------------------------------------------------------- 2. ride test
def simulate(coin, tf, sub_tf, m, side, variant):
    """side +1 long (ride a pump), -1 short (ride a breakdown, never buy a dip)."""
    d = bars[(coin, tf)]; s = load_sub(coin, sub_tf)
    ms = MS[tf]; slip = SLIP[coin]
    d = d[d.t >= s.t.iloc[0]].reset_index(drop=True)
    st = s.t.values; sh, sl, so, sc = s.h.values, s.l.values, s.o.values, s.c.values
    out, busy_until = [], -1
    for _, b in d.iterrows():
        if b.t < busy_until:
            continue
        lvl = b.o + side * m * b.atr
        i0, i1 = np.searchsorted(st, b.t), np.searchsorted(st, b.t + ms)
        if i1 - i0 < 2:
            continue
        hit = None
        for i in range(i0, i1):
            if (side > 0 and sh[i] >= lvl) or (side < 0 and sl[i] <= lvl):
                hit = i; break
        if hit is None:
            continue
        raw = max(lvl, so[hit]) if side > 0 else min(lvl, so[hit])
        if ENTRY_MODE == "close":      # pessimistic: only act once the trigger sub-bar has closed
            raw = sc[hit]
            if side * (raw - lvl) < 0:
                continue
        slip = SLIP[coin] * SLIP_MULT
        entry = raw * (1 + side * slip)
        atr = b.atr
        stop = raw - side * atr
        peak = sc[hit]
        end_t = b.t + ms * (1 + (EXTRA_BARS if variant != "bar_close" else 0))
        iend = min(np.searchsorted(st, end_t), len(st))
        half_done, half_px = False, None
        exit_px, why = None, "time"
        # trigger sub-bar: we don't know the order inside it, judge on its close only
        if side * (sc[hit] - stop) <= 0:
            exit_px, why, last = stop, "stop", hit
        else:
            last = hit
            for i in range(hit + 1, iend):
                last = i
                lo, hi = (sl[i], sh[i]) if side > 0 else (sh[i], sl[i])
                if side * (lo - stop) <= 0:
                    exit_px, why = min(stop, so[i]) if side > 0 else max(stop, so[i]), "stop"; break
                peak = max(peak, hi) if side > 0 else min(peak, hi)
                if variant == "half2R" and not half_done and side * (hi - (raw + side * 2 * atr)) >= 0:
                    half_done, half_px = True, raw + side * 2 * atr
                if variant != "bar_close":
                    stop = max(stop, peak - TRAIL_ATR * atr) if side > 0 else min(stop, peak + TRAIL_ATR * atr)
            if exit_px is None:
                exit_px = sc[last]
        busy_until = st[last] + MS[sub_tf]
        def net(px, stopped):
            eff = px * (1 - side * (slip + (STOP_SLIP if stopped else 0)))
            return side * (eff / entry - 1) - 2 * FEE
        rr = net(exit_px, why == "stop")
        if half_done:
            rr = 0.5 * net(half_px, False) + 0.5 * rr
        out.append({"coin": coin, "t": b.t, "ret": rr, "R": rr * entry / atr, "why": why,
                    "reach4": (b.upk if side > 0 else b.dnk) >= 4,
                    "big%": (b["up%"] if side > 0 else b["dn%"]),
                    "comp": b.comp, "mom": side * b.mom, "vratio": b.vratio,
                    "dist": b.dist_hi if side > 0 else b.dist_lo})
    return out


_sub = {}
def load_sub(coin, tf):
    if (coin, tf) not in _sub:
        _sub[(coin, tf)] = load(coin, tf) if tf != "15m" else pd.read_csv(os.path.join(D, f"{coin}_15m.csv")).astype({"t": "int64"})
    return _sub[(coin, tf)]


def stats(df):
    if len(df) == 0:
        return {}
    R = df.R.values
    tot = R.sum(); top5 = np.sort(R)[-5:].sum()
    half = len(df) // 2
    srt = df.sort_values("t")
    return {"n": len(R), "win%": round((R > 0).mean() * 100), "avgR": round(R.mean(), 3),
            "t": round(R.mean() / (R.std(ddof=1) / np.sqrt(len(R))), 2) if len(R) > 2 else np.nan,
            "medR": round(np.median(R), 2), "totR": round(tot, 1), "top5R": round(top5, 1),
            "avg%": round(df.ret.mean() * 100, 2),
            "1st_half": round(srt.R.iloc[:half].mean(), 3), "2nd_half": round(srt.R.iloc[half:].mean(), 3),
            "reach4%": round(df.reach4.mean() * 100)}


rows, allt = [], {}
for tf, sub in PAIRS:
    for side in (1, -1):
        for m in (1.0, 1.5, 2.0):
            for variant in ("bar_close", "trail", "half2R"):
                tr = []
                for coin in ASSETS:
                    tr += simulate(coin, tf, sub, m, side, variant)
                df = pd.DataFrame(tr); allt[(tf, side, m, variant)] = df
                rows.append({"tf": tf, "side": "LONG" if side > 0 else "SHORT", "m": m, "exit": variant, **stats(df)})
res = pd.DataFrame(rows)
print("\n" + "=" * 100)
print("2. RIDE TEST  (all 8 coins pooled; trigger = price reaches open +/- m x ATR inside the bar)")
print(f"   costs: slippage {SLIP}, fee {FEE} x2, stop slip {STOP_SLIP}; R = 1 ATR")
print("   history: 1h bars ride on 15m (~52 days), 4h on 1h (~209 days), 1d on 4h (~2 yrs)")
print("=" * 100)
print(res.to_string(index=False))

# per-coin view of each TF/side's best config
print("\n--- per coin, best (m, exit) per TF x side by avgR (n>=15) ---")
for tf, _ in PAIRS:
    for side in ("LONG", "SHORT"):
        cand = res[(res.tf == tf) & (res.side == side) & (res.n >= 15)].sort_values("avgR", ascending=False)
        if cand.empty:
            continue
        b = cand.iloc[0]; df = allt[(tf, 1 if side == "LONG" else -1, b.m, b.exit)]
        pc = df.groupby("coin").apply(lambda g: pd.Series(stats(g))[["n", "win%", "avgR", "totR"]], include_groups=False)
        print(f"\n{tf} {side} m={b.m} exit={b.exit}  pooled avgR {b.avgR} (t={b.t})")
        print(pc.to_string())

# 30%+ candles inside the ride windows: would the trigger have caught them?
print("\n--- +30% / -30% candles inside the ride windows (m=1.5, trail) ---")
for tf, _ in PAIRS:
    for side in (1, -1):
        df = allt[(tf, side, 1.5, "trail")]
        big = df[df["big%"] >= .30]
        if len(big):
            big = big.assign(t=pd.to_datetime(big.t, unit="ms"), R=big.R.round(2), ret=(big.ret * 100).round(1), big=(big["big%"] * 100).round(1))
            print(f"{tf} {'LONG' if side > 0 else 'SHORT'}:"); print(big[["coin", "t", "big", "ret", "R", "why"]].to_string(index=False))

# ---------------------------------------------------------------- 3. precursors
print("\n" + "=" * 100)
print("3. PRECURSORS  -- event rate (bars reaching 4 ATR) by quintile of each setup feature, pooled;")
print("   quintiles are ranked within each coin. lift = rate / base rate. Q1 = lowest, Q5 = highest")
print("=" * 100)
fund = {c: funding(c) for c in ASSETS}
for tf in ("1h", "4h", "1d"):
    pool = []
    btc = bars[("BTC", tf)][["t", "c", "atr"]].copy()
    btc["btc_mom"] = (btc.c.shift(1) - btc.c.shift(4)) / btc.atr
    for coin in ASSETS:
        d = bars[(coin, tf)].merge(btc[["t", "btc_mom"]], on="t", how="left").copy()
        f = fund[coin]
        win = {"1h": 8, "4h": 8, "1d": 24}[tf] * 3_600_000
        ft, fr = f.time.values, f.fundingRate.values
        cs = np.concatenate([[0], np.cumsum(fr)])
        lo_i, hi_i = np.searchsorted(ft, d.t.values - win), np.searchsorted(ft, d.t.values)
        n = hi_i - lo_i
        d["funding"] = np.where(n > 0, (cs[hi_i] - cs[lo_i]) / np.maximum(n, 1), np.nan)
        d.loc[d.t < ft[0] + win, "funding"] = np.nan
        d["coin"] = coin
        pool.append(d)
    p = pd.concat(pool, ignore_index=True)
    for side, tgt, dist in (("UP", "upk", "dist_hi"), ("DOWN", "dnk", "dist_lo")):
        p["ev"] = p[tgt] >= 4
        base = p.ev.mean()
        lines = []
        for feat in ("comp", "mom", "vratio", dist, "btc_mom", "funding"):
            q = p.dropna(subset=[feat]).copy()
            if q[feat].nunique() < 10 or len(q) < 200:
                continue
            q["q"] = q.groupby("coin")[feat].transform(lambda x: pd.qcut(x.rank(method="first"), 5, labels=False) + 1)
            rate = q.groupby("q").ev.mean() / q.ev.mean()
            lines.append(f"  {feat:9s} n={len(q):6d}  lift Q1..Q5: " + "  ".join(f"{v:4.2f}" for v in rate.values))
        print(f"\n{tf} {side}  base rate {base*100:.2f}% of bars ({int(p.ev.sum())} events)")
        print("\n".join(lines))

# precursors as a FILTER on the ride trades (what actually matters for a bot)
print("\n--- ride trades (m=1.5, trail) avgR by quintile of setup feature, pooled ---")
for tf, _ in PAIRS:
    for side in (1, -1):
        df = allt[(tf, side, 1.5, "trail")].copy()
        if len(df) < 50:
            continue
        print(f"\n{tf} {'LONG' if side > 0 else 'SHORT'}  n={len(df)} avgR={df.R.mean():.3f}")
        for feat in ("comp", "mom", "vratio", "dist"):
            q = df.dropna(subset=[feat]).copy()
            q["q"] = pd.qcut(q[feat].rank(method="first"), 5, labels=False) + 1
            g = q.groupby("q").R.agg(["mean", "count"])
            print(f"  {feat:7s} avgR Q1..Q5: " + "  ".join(f"{v:+.2f}" for v in g["mean"].values) + f"   (n/q~{int(g['count'].mean())})")
