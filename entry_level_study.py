"""
Entry-level study (2026-10-31) -- read-only, public Hyperliquid 1h candles.

Question (user, after the XPL 10/30 short opened mid-range): which of the
level-finding methods we already have gives the best price for the FIRST
half of an entry, instead of hitting the bid the moment a signal fires?

Signals: every real meanrevert/momentum plan the bot logged 2026-07-13 ->
now (live_orders_log.csv + logs_archive), placed OR skipped by a gate --
the plan's direction/SL/TP1/TP2 are what the bot would have traded. One
episode per coin+direction (a new one after a 12h gap), so a signal that
re-logged every cycle counts once.

Entry rules (SHORT shown, LONG mirrors): signal time t, P0 = open of the
first 1h bar after t.
  market      taker fill at P0 (what the bot does today)
  atr_0.5/1/2 rest a limit P0 + k*ATR14(1h)      -- structure-free controls
  q60/q70/q80 17_trade_planner.quantile_levels on 60 daily returns
  pivot       daily_structure: nearest daily swing high above P0
  density     daily_structure: nearest daily density peak above P0
  pdh         prior UTC day's high
  high_24h    highest 1h high of the last 24h
Every level is computed from bars CLOSED before t (no lookahead). A level
that is missing, at/below P0, or past 80% of the way to the stop means
"no usable level" -> the rule enters at market, as it would live.
A limit rests ORDER_TTL_H hours and is cancelled if TP1 trades first.

Exits are the plan's own: SL, half at TP1, half at TP2 (TP1 for all if no
TP2), time stop at HOLD_H. Same-bar SL+TP -> SL (worst case); the fill bar
can stop out but never take profit. Fees: taker 0.045% in / SL / time
stop, maker 0.015% for limit entries and TPs.

Score: R per SIGNAL, R = that fill's own |entry - SL| (the bot sizes to a
fixed $ risk, so a better entry = more size for the same risk); an
unfilled limit scores 0. Paired against market on the same signals,
day-clustered bootstrap CI + p, BH across rules, and split-half stability.
Second score: % return per signal at fixed notional, as a sizing-free check.

Usage: python entry_level_study.py              # the 10-rule study above
       python entry_level_study.py --forward    # pre-registered forward test

FORWARD TEST (registered 2026-10-31, before any of its data existed).
Result above: no rule survived BH; the steadiest was high_24h (+0.05R/signal
vs market, p=0.04 alone, positive in both halves, both strategies, all three
order lifetimes) -- but it was one pick from ten. So it gets ONE confirmatory
test on signals from FORWARD_START on, nothing else tested:
  H1: mean(R_high_24h - R_market) > 0, one-sided, day-clustered bootstrap.
  Primary read at >= FORWARD_MIN_DAYS signal-days (80% power for +0.05R,
  day-level sd 0.19 from the study). Promote high_24h to the live first-half
  entry only if p < 0.05 there. Interim looks are for futility only: stop if
  the mean difference is <= 0 after 8 weeks. atr_1 is printed as the
  structure-free control, not tested.
"""
import importlib
import os
import time

import numpy as np
import pandas as pd
import requests

import daily_structure as ds
from data_epochs import CLEAN_DATA_START
from monte_carlo_robustness import multiple_testing_correction

_r17 = importlib.import_module("17_trade_planner")

SUITE_DIR = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(SUITE_DIR, ".cache")
# 2026-11-13: only the current bot's signals (after the wallet reset). The
# archived logs mix in manual trades. The 10/31 results quoted above were
# run on that older data.
START = CLEAN_DATA_START
EPISODE_GAP_H = 12
ORDER_TTL_H = 12
TTL_SENSITIVITY = (4, 24)
HOLD_H = 72
MAX_FRAC_TO_STOP = 0.8
TAKER, MAKER = 0.00045, 0.00015
N_BOOT = 10_000
RULES = ["market", "atr_0.5", "atr_1", "atr_2", "q60", "q70", "q80", "pivot", "density", "pdh", "high_24h"]


def _candles(coin):
    path = os.path.join(CACHE, f"entry_study_{coin}_1h.parquet")
    if os.path.exists(path) and time.time() - os.path.getmtime(path) < 6 * 3600:
        return pd.read_parquet(path)
    end = int(time.time() * 1000)
    rows, start = [], end - 5000 * 3600_000
    while start < end:
        r = requests.post("https://api.hyperliquid.xyz/info", timeout=30, json={
            "type": "candleSnapshot", "req": {"coin": coin, "interval": "1h", "startTime": start, "endTime": end}}).json()
        if not r:
            break
        rows += r
        nxt = r[-1]["t"] + 3600_000
        if nxt <= start or len(r) < 2:
            break
        start = nxt
        time.sleep(0.1)
    if not rows:
        return None
    df = pd.DataFrame(rows).drop_duplicates("t")
    df.index = pd.to_datetime(df["t"], unit="ms")
    df = df[["o", "h", "l", "c"]].astype(float).rename(columns={"o": "open", "h": "high", "l": "low", "c": "close"})
    os.makedirs(CACHE, exist_ok=True)
    df.to_parquet(path)
    return df


FORWARD_START = "2026-11-01"
FORWARD_MIN_DAYS = 86
FORWARD_RULES = ["market", "high_24h", "atr_1"]


def _signals(start=START):
    d = pd.read_csv(os.path.join(SUITE_DIR, "live_orders_log.csv"), low_memory=False)
    d["ts"] = pd.to_datetime(d["timestamp"], format="mixed")
    start = max(pd.Timestamp(start), pd.Timestamp(CLEAN_DATA_START))
    d["coin"] = d["coin"].fillna(d["ticker"])     # older rows left coin blank
    for c in ("entry_price", "sl1", "tp1", "tp2"):
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d = d[(d.ts >= start) & d.coin.notna() & d.direction.isin(["LONG", "SHORT"]) & d.strategy.isin(["meanrevert", "momentum"])
          & (d.origin.fillna("bot_entry") != "adopted") & (d.entry_price > 0) & (d.sl1 > 0) & (d.tp1 > 0)]
    short = d.direction == "SHORT"
    sane = np.where(short, (d.sl1 > d.entry_price) & (d.tp1 < d.entry_price),
                    (d.sl1 < d.entry_price) & (d.tp1 > d.entry_price))
    d = d[sane].sort_values("ts").drop_duplicates(["ts", "coin", "direction"])
    d["key"] = d.coin + "_" + d.direction
    gap = d.groupby("key").ts.diff().dt.total_seconds() / 3600
    return d[gap.isna() | (gap > EPISODE_GAP_H)].reset_index(drop=True)


def _levels(h, t, p0, short, sl):
    """Candidate first-half limit prices from bars closed before t."""
    past = h[h.index + pd.Timedelta(hours=1) <= t]
    daily = past.resample("1D").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
    daily = daily[daily.index + pd.Timedelta(days=1) <= t]          # completed UTC days only
    sgn = 1 if short else -1
    out = {"market": None}
    tr = pd.concat([past.high - past.low, (past.high - past.close.shift()).abs(),
                    (past.low - past.close.shift()).abs()], axis=1).max(axis=1)
    atr = tr.tail(14).mean()
    for k in (0.5, 1, 2):
        out[f"atr_{k:g}"] = p0 + sgn * k * atr
    rets = np.log(daily.close).diff().dropna()
    if len(rets) >= 30:
        lv = _r17.quantile_levels(rets, p0, lookback=60, quantiles=[q if short else round(1 - q, 2) for q in (0.6, 0.7, 0.8)])
        for q in (0.6, 0.7, 0.8):
            out[f"q{int(q * 100)}"] = lv.get(q if short else round(1 - q, 2))
    if len(daily) >= ds.PIVOT_WINDOW_DAYS * 2 + 10:
        hi, lo = ds._find_pivots(daily, ds.DEFAULT_LOOKBACK_DAYS, ds.PIVOT_WINDOW_DAYS)
        lv = [l for l, _ in ds._cluster_levels(hi if short else lo, ds.CLUSTER_PCT)]
        lv = [l for l in lv if (l > p0 if short else l < p0)]
        out["pivot"] = (min(lv) if short else max(lv)) if lv else None
        c, dens, _ = ds._time_weighted_density(daily.tail(ds.DEFAULT_LOOKBACK_DAYS))
        res, sup = ds._find_density_peaks(c, dens, p0)
        z = res if short else sup
        out["density"] = z[0][0] if z else None
    if len(daily):
        out["pdh"] = daily.high.iloc[-1] if short else daily.low.iloc[-1]
    out["high_24h"] = past.high.tail(24).max() if short else past.low.tail(24).min()
    for k, v in list(out.items()):      # unusable level -> market
        if v is None or not np.isfinite(v) or sgn * (v - p0) <= 0 or abs(v - p0) > MAX_FRAC_TO_STOP * abs(sl - p0):
            out[k] = None
    return out


def _simulate(hi, lo, cl, short, entry_lvl, p0, sl, tp1, tp2, ttl):
    """-> (filled, R, pct, entry) for one signal under one rule."""
    sgn = -1 if short else 1          # +1 = profit when price rises
    n_fill, entry, fee_in = None, p0, TAKER
    if entry_lvl is None:
        n_fill = 0
    else:
        entry, fee_in = entry_lvl, MAKER
        for i in range(min(ttl, len(hi))):
            if (hi[i] >= entry_lvl) if short else (lo[i] <= entry_lvl):
                n_fill = i
                break
            if (lo[i] <= tp1) if short else (hi[i] >= tp1):
                break
    if n_fill is None:
        return False, 0.0, 0.0, np.nan
    risk = abs(entry - sl)
    legs = [(0.5, tp1), (0.5, tp2)] if np.isfinite(tp2) and tp2 > 0 else [(1.0, tp1)]
    open_legs, pnl, fees = list(legs), 0.0, fee_in * entry
    end = min(n_fill + HOLD_H, len(hi))
    for i in range(n_fill, end):
        if (hi[i] >= sl) if short else (lo[i] <= sl):
            w = sum(w for w, _ in open_legs)
            pnl += w * sgn * (sl - entry)
            fees += w * TAKER * sl
            open_legs = []
            break
        if i == n_fill and entry_lvl is not None:
            continue
        for leg in list(open_legs):
            w, tp = leg
            if (lo[i] <= tp) if short else (hi[i] >= tp):
                pnl += w * sgn * (tp - entry)
                fees += w * MAKER * tp
                open_legs.remove(leg)
        if not open_legs:
            break
    if open_legs:
        px = cl[end - 1]
        w = sum(w for w, _ in open_legs)
        pnl += w * sgn * (px - entry)
        fees += w * TAKER * px
    net = pnl - fees
    return True, net / risk, net / entry * 100, entry


def _boot_ci(diff, days, n=N_BOOT, seed=0):
    """Day-clustered bootstrap of the mean paired difference."""
    rng = np.random.default_rng(seed)
    g = pd.Series(diff).groupby(days.values)
    sums, cnts = g.sum().values, g.size().values
    idx = rng.integers(0, len(sums), size=(n, len(sums)))
    means = sums[idx].sum(1) / cnts[idx].sum(1)
    p = 2 * min((means <= 0).mean(), (means >= 0).mean())
    return np.percentile(means, [2.5, 97.5]), max(p, 1 / n)


def run(ttl, sig, bars, level_cache):
    rows = []
    for sid, s in sig.iterrows():
        h = bars.get(s.coin)
        if h is None:
            continue
        fut = h[h.index >= s.ts.ceil("h")]
        if len(fut) < HOLD_H + max(TTL_SENSITIVITY + (ORDER_TTL_H,)):
            continue
        short = s.direction == "SHORT"
        p0 = fut.open.iloc[0]
        if sid not in level_cache:
            level_cache[sid] = _levels(h, s.ts, p0, short, s.sl1)
        lv = level_cache[sid]
        hi, lo, cl = fut.high.values, fut.low.values, fut.close.values
        for rule in RULES:
            filled, R, pct, entry = _simulate(hi, lo, cl, short, lv.get(rule), p0, s.sl1, s.tp1, s.tp2, ttl)
            rows.append(dict(sid=sid, ts=s.ts, coin=s.coin, strategy=s.strategy, rule=rule, used_level=lv.get(rule) is not None,
                             filled=filled, R=R, pct=pct, improve_pct=abs(entry / p0 - 1) * 100 if filled else np.nan))
    return pd.DataFrame(rows)


def report(res, label):
    R = res.pivot(index="sid", columns="rule", values="R")
    pct = res.pivot(index="sid", columns="rule", values="pct")
    meta = res[res.rule == "market"].set_index("sid")
    days = meta.ts.dt.floor("D")
    half = meta.ts < meta.ts.median()
    out, pv = [], []
    for rule in RULES:
        sub = res[res.rule == rule]
        d = R[rule] - R["market"]
        ci, p = _boot_ci(d.values, days) if rule != "market" else ((0, 0), 1.0)
        out.append(dict(rule=rule, level_found=sub.used_level.mean(), fill=sub.filled.mean(),
                        entry_better_pct=sub[sub.used_level & sub.filled].improve_pct.mean(),
                        R_per_signal=R[rule].mean(), vs_market=d.mean(), ci_lo=ci[0], ci_hi=ci[1], p=p,
                        h1=d[half].mean(), h2=d[~half].mean(),
                        mr=d[meta.strategy == "meanrevert"].mean(), mom=d[meta.strategy == "momentum"].mean(),
                        pct_vs_mkt=(pct[rule] - pct["market"]).mean()))
        if rule != "market":
            pv.append(p)
    t = pd.DataFrame(out).set_index("rule")
    bh = multiple_testing_correction(pv, labels=RULES[1:])
    t["q_bh"] = [np.nan] + list(bh["q_value"].values)
    print(f"\n=== {label}: {len(R)} signals, {meta.coin.nunique()} coins, {days.nunique()} days "
          f"({(meta.strategy == 'meanrevert').sum()} meanrevert / {(meta.strategy == 'momentum').sum()} momentum)")
    print("R_per_signal and vs_market in R; h1/h2 = vs_market in each time half; mr/mom = by strategy; "
          "pct_vs_mkt = same in % at fixed notional")
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(t.round(3).to_string())
    return t


def forward():
    global RULES
    RULES = FORWARD_RULES
    sig = _signals(FORWARD_START)
    if sig.empty:
        print(f"no signals since {FORWARD_START} yet")
        return
    bars = {c: _candles(c) for c in sorted(sig.coin.unique())}
    res = run(ORDER_TTL_H, sig, bars, {})
    if res.empty:
        print("no signal has a full 12h order + 72h hold of data yet")
        return
    R = res.pivot(index="sid", columns="rule", values="R")
    days = res[res.rule == "market"].set_index("sid").ts.dt.floor("D")
    d = R["high_24h"] - R["market"]
    ci, p2 = _boot_ci(d.values, days)
    rng = np.random.default_rng(0)
    g = pd.Series(d.values).groupby(days.values)
    sums, cnts = g.sum().values, g.size().values
    idx = rng.integers(0, len(sums), size=(N_BOOT, len(sums)))
    p1 = max(((sums[idx].sum(1) / cnts[idx].sum(1)) <= 0).mean(), 1 / N_BOOT)
    n_days = days.nunique()
    print(f"FORWARD TEST since {FORWARD_START}: {len(d)} signals over {n_days} signal-days "
          f"(primary read at >= {FORWARD_MIN_DAYS})")
    for rule in FORWARD_RULES:
        sub = res[res.rule == rule]
        print(f"  {rule:9s} fill {sub.filled.mean():.0%}  R/signal {R[rule].mean():+.3f}")
    print(f"  high_24h - market: {d.mean():+.3f}R  95% CI {ci[0]:+.3f}..{ci[1]:+.3f}  one-sided p {p1:.3f}")
    if n_days < FORWARD_MIN_DAYS:
        print(f"  -> INTERIM ({n_days}/{FORWARD_MIN_DAYS} days): no promotion decision yet"
              + ("; futility: mean <= 0" if d.mean() <= 0 else ""))
    else:
        print("  -> " + ("PROMOTE high_24h (p < 0.05)" if p1 < 0.05 else "do NOT promote (p >= 0.05)"))


def main():
    sig = _signals()
    print(f"{len(sig)} signal episodes {sig.ts.min():%Y-%m-%d} -> {sig.ts.max():%Y-%m-%d}, {sig.coin.nunique()} coins")
    bars = {}
    for c in sorted(sig.coin.unique()):
        try:
            bars[c] = _candles(c)
        except Exception as e:
            print(f"  {c}: candle fetch failed ({e})")
    cache = {}
    res = run(ORDER_TTL_H, sig, bars, cache)
    report(res, f"limit rests {ORDER_TTL_H}h")
    for ttl in TTL_SENSITIVITY:
        report(run(ttl, sig, bars, cache), f"sensitivity: limit rests {ttl}h")


if __name__ == "__main__":
    import sys
    forward() if "--forward" in sys.argv else main()
