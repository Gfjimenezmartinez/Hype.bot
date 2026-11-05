"""
Funding-carry study (2026-11-04) -- read-only, public Hyperliquid info API.

Question: script 63 (delta-neutral spot long + perp short) has shadow-logged
since 10/20 but never traded because no two-leg executor exists. Before
building one, does its entry rule actually make money after costs and basis?

Two parts:
  1. Grade the real shadow signals in shadow_alt_strategies_log.csv with the
     funding/prices that followed each one.
  2. Replay 63's exact entry rule (funding now AND 24h avg >= MIN_APY,
     breakeven <= MAX_BREAKEVEN_HOURS) hourly over ~200 days on every perp
     with a spot twin. The Crisis-regime filter is skipped (no historical
     regime labels), so the replay is slightly looser than live.

Per trade, per $1 on each leg:
    pnl = spot_ret - perp_ret + sum(hourly funding received) - ROUND_TRIP_COST
spot_ret - perp_ret is the basis move (positive when an entry premium
collapses). Funding is credited for every hour the short is held after
entry. One open trade per coin at a time.

Exits tested (fixed list, chosen before looking at results):
  hold_24 / hold_72 / hold_168   fixed hours
  fade                           close when the 24h avg APY drops below the
                                 ~11% baseline (cap 336h)
Baseline for each exit: the same trade entered at EVERY eligible hour
(unconditional carry) -- the signal has to beat simply always holding it,
since baseline funding alone is ~11% APY.

Also reports the worst perp run-up during each hold: the short leg's
margin is separate from the spot leg's, so that run-up is what liquidates it.

Usage: python funding_carry_study.py
"""
import json
import os
import time

import numpy as np
import pandas as pd

import alt_strategy_data as data
from monte_carlo_robustness import multiple_testing_correction

fc = __import__("63_funding_carry")

SUITE_DIR = data.SUITE_DIR
HOURS = 5000
MIN_TWIN_VLM = 200_000          # looser than live 1M so thin twins at least get measured
BASELINE_APY = 0.11
EXITS = {"hold_24": 24, "hold_72": 72, "hold_168": 168, "fade": 336}
N_BOOT = 5000


def _funding_paged(coin, hours=HOURS):
    def fetch():
        start = int((time.time() - hours * 3600) * 1000)
        rows = []
        while True:
            raw = data.info({"type": "fundingHistory", "coin": coin, "startTime": start})
            if not raw:
                break
            rows += raw
            if len(raw) < 500:
                break
            start = int(raw[-1]["time"]) + 1
        s = pd.Series({pd.Timestamp(r["time"], unit="ms").floor("h"): float(r["fundingRate"]) for r in rows})
        return s[~s.index.duplicated()].sort_index()
    return data._cached(f"study_funding_{coin}_{hours}", 12 * 3600, fetch)


def _closes(coin):
    df = data.candles(coin, "1h", bars=HOURS, ttl_s=12 * 3600)
    return df["c"] if not df.empty else pd.Series(dtype=float)


def load_coin(coin, pair_id):
    f = _funding_paged(coin)
    perp, spot = _closes(coin), _closes(pair_id)
    # A candle bar opening at t closes at t+1h; align closes to the hour they
    # are observed so they line up with the funding stamped at that hour.
    perp.index, spot.index = perp.index + pd.Timedelta(hours=1), spot.index + pd.Timedelta(hours=1)
    df = pd.concat({"funding": f, "perp": perp, "spot": spot}, axis=1).dropna()
    df["avg24"] = df["funding"].rolling(24, min_periods=20).mean()
    return df


def _entry_ok(row):
    now, avg = row.funding * fc.HOURS_PER_YEAR, row.avg24 * fc.HOURS_PER_YEAR
    if now < fc.MIN_APY or avg < fc.MIN_APY or row.avg24 <= 0:
        return False
    return fc.ROUND_TRIP_COST / row.avg24 <= fc.MAX_BREAKEVEN_HOURS


def simulate(df, i, exit_name):
    """Trade entered at row i's close. Returns dict or None if not enough data."""
    cap = EXITS[exit_name]
    j_end = i + cap
    if j_end >= len(df):
        return None
    j = j_end
    if exit_name == "fade":
        fade = np.where(df["avg24"].values[i + 1:j_end + 1] * fc.HOURS_PER_YEAR < BASELINE_APY)[0]
        if len(fade):
            j = i + 1 + fade[0]
    e, x = df.iloc[i], df.iloc[j]
    funding = df["funding"].values[i + 1:j + 1].sum()
    basis = (x.spot / e.spot - 1) - (x.perp / e.perp - 1)
    runup = df["perp"].values[i + 1:j + 1].max() / e.perp - 1
    return {"entry_t": df.index[i], "hours": j - i, "funding": funding, "basis": basis,
            "pnl": funding + basis - fc.ROUND_TRIP_COST, "perp_runup": runup}


def replay(coins_df, exit_name, signal_only=True):
    out = []
    for coin, df in coins_df.items():
        i, n = 24, len(df)
        while i < n:
            row = df.iloc[i]
            if (not signal_only and pd.notna(row.avg24)) or (signal_only and pd.notna(row.avg24) and _entry_ok(row)):
                t = simulate(df, i, exit_name)
                if t is None:
                    break
                t["coin"] = coin
                out.append(t)
                i += t["hours"] if signal_only else 24   # baseline: one entry/day, overlapping allowed
                continue
            i += 1
    return pd.DataFrame(out)


def day_boot_p(pnl, days):
    """One-sided p that mean pnl <= 0, bootstrapping whole entry days."""
    g = pd.Series(pnl.values).groupby(days.values)
    sums, cnts = g.sum().values, g.count().values
    rng = np.random.default_rng(0)
    k = len(sums)
    idx = rng.integers(0, k, size=(N_BOOT, k))
    means = sums[idx].sum(1) / cnts[idx].sum(1)
    return float((means <= 0).mean())


def grade_shadow(coins_df):
    path = os.path.join(SUITE_DIR, "shadow_alt_strategies_log.csv")
    log = pd.read_csv(path)
    log = log[log.strategy == "funding_carry"]
    rows = []
    for _, r in log.iterrows():
        df = coins_df.get(r.key)
        if df is None:
            continue
        ts = pd.Timestamp(r.timestamp).floor("h") + pd.Timedelta(hours=1)
        pos = df.index.searchsorted(ts)
        if pos >= len(df):
            continue
        for ex in ("hold_24", "hold_72", "fade"):
            avail = len(df) - 1 - pos
            t = simulate(df, pos, ex) if avail >= EXITS[ex] else None
            if t is None and ex != "hold_24":
                # still open: mark to the latest bar
                e, x = df.iloc[pos], df.iloc[-1]
                t = {"hours": avail, "funding": df["funding"].values[pos + 1:].sum(),
                     "basis": (x.spot / e.spot - 1) - (x.perp / e.perp - 1)}
                t["pnl"] = t["funding"] + t["basis"] - fc.ROUND_TRIP_COST
                t["perp_runup"] = df["perp"].values[pos + 1:].max() / e.perp - 1 if avail else 0
                ex += "(open)"
            if t is None:
                continue
            rows.append({"signal_t": r.timestamp[:16], "coin": r.key, "exit": ex, "hours": t["hours"],
                         "funding_%": t["funding"] * 100, "basis_%": t["basis"] * 100,
                         "net_%": t["pnl"] * 100, "max_runup_%": t["perp_runup"] * 100})
    return pd.DataFrame(rows)


def main():
    perps = data.perp_ctx()
    twins = fc.spot_twins(perps, data.spot_markets(), min_vlm=MIN_TWIN_VLM)
    print(f"Spot twins (>= ${MIN_TWIN_VLM:,} spot vol): {sorted(twins)}")
    coins_df = {}
    for coin, spot in sorted(twins.items()):
        try:
            df = load_coin(coin, spot["pair_id"])
        except Exception as e:
            print(f"  {coin}: load failed ({e})")
            continue
        if len(df) > 200:
            coins_df[coin] = df
            print(f"  {coin:6s} {len(df):5d}h  {df.index[0]:%Y-%m-%d} -> {df.index[-1]:%Y-%m-%d}  "
                  f"median funding {df.funding.median() * fc.HOURS_PER_YEAR:6.1%} APY  "
                  f"hours >= 15% {np.mean(df.funding * fc.HOURS_PER_YEAR >= fc.MIN_APY):5.1%}")

    print("\n=== Part 1: real shadow signals ===")
    g = grade_shadow(coins_df)
    print(g.round(3).to_string(index=False) if not g.empty else "  none gradeable")

    print("\n=== Part 2: historical replay of 63's entry rule (net of ~0.31% round trip) ===")
    res, pvals = [], []
    for ex in EXITS:
        sig = replay(coins_df, ex, signal_only=True)
        base = replay(coins_df, ex, signal_only=False)
        if sig.empty:
            print(f"{ex}: no signals")
            continue
        p = day_boot_p(sig.pnl, sig.entry_t.dt.floor("D"))
        pvals.append(p)
        h1 = sig[sig.entry_t < sig.entry_t.median()].pnl.mean()
        h2 = sig[sig.entry_t >= sig.entry_t.median()].pnl.mean()
        res.append({"exit": ex, "n": len(sig), "coins": sig.coin.nunique(), "avg_h": sig.hours.mean(),
                    "funding_%": sig.funding.mean() * 100, "basis_%": sig.basis.mean() * 100,
                    "net_%": sig.pnl.mean() * 100, "win%": (sig.pnl > 0).mean() * 100,
                    "half1_%": h1 * 100, "half2_%": h2 * 100,
                    "worst_runup_%": sig.perp_runup.max() * 100, "p95_runup_%": sig.perp_runup.quantile(.95) * 100,
                    "base_net_%": base.pnl.mean() * 100, "base_n": len(base), "p_boot": p})
        if ex == "hold_72":
            by_coin = sig.groupby("coin").agg(n=("pnl", "size"), net_pct=("pnl", lambda s: s.mean() * 100),
                                              funding_pct=("funding", lambda s: s.mean() * 100),
                                              basis_pct=("basis", lambda s: s.mean() * 100))
    r = pd.DataFrame(res)
    if not r.empty:
        q = multiple_testing_correction(list(r.p_boot), labels=list(r.exit))
        r["q_BH"] = r.exit.map(dict(zip(q["label"], q["q_value"])))
        print(r.round(3).to_string(index=False))
        print("\nhold_72 by coin:")
        print(by_coin.round(3).to_string())
    print("\nnet_% = per $1 on each leg per trade. base_net_% = same exit entered every day regardless of funding.")


if __name__ == "__main__":
    main()
