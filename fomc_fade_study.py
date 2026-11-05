"""
FOMC fade study (2026-10-29) -- read-only, public Binance spot 1h klines.

Question (the user's "classic FOMC pump-and-dump" read): does the move
around an FOMC decision reverse within a day or two, more than the same
trade does on an ordinary day?

Two fade rules, each measured at 6h / 24h / 48h holds:
  post_fade: the "first move" is statement + press conference, decision
             time t0 (14:00 ET) -> t0+2h. At t0+2h, take the opposite side.
  pre_fade:  the "pump before the dump" is the 24h run-up into t0. At t0,
             take the opposite side.
Returns are an equal-weight basket of 9 large coins per event (they move
together, so each meeting counts once, not 9 times), net of
2 x (0.045% taker + 0.02% slippage).

Baseline: the identical rule at 14:00 ET on every other Wednesday (FOMC
decisions are Wednesdays, apart from the 2024-11-07 Thursday) at least 7 days
from a meeting. p-value: permutation -- how often n random baseline days
average at least as far from zero as the FOMC days. 6 tests -> BH
correction (monte_carlo_robustness.multiple_testing_correction).

Usage: python fomc_fade_study.py
"""
import os
import time

import numpy as np
import pandas as pd
import requests

from monte_carlo_robustness import bootstrap_edge_significance, multiple_testing_correction

SUITE_DIR = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(SUITE_DIR, ".cache")
COINS = ["BTC", "ETH", "SOL", "BNB", "XRP", "DOGE", "ADA", "AVAX", "LINK"]
START = "2022-01-01"
COST = 2 * (0.00045 + 0.0002)
HOLDS = (6, 24, 48)
FIRST_MOVE_H = 2
N_PERM = 20_000

# Rate-decision days (statement 14:00 ET), Federal Reserve calendars.
FOMC_DECISIONS = [
    "2022-01-26", "2022-03-16", "2022-05-04", "2022-06-15", "2022-07-27", "2022-09-21", "2022-11-02", "2022-12-14",
    "2023-02-01", "2023-03-22", "2023-05-03", "2023-06-14", "2023-07-26", "2023-09-20", "2023-11-01", "2023-12-13",
    "2024-01-31", "2024-03-20", "2024-05-01", "2024-06-12", "2024-07-31", "2024-09-18", "2024-11-07", "2024-12-18",
    "2025-01-29", "2025-03-19", "2025-05-07", "2025-06-18", "2025-07-30", "2025-09-17", "2025-10-29", "2025-12-10",
    "2026-01-28", "2026-03-18", "2026-04-29", "2026-06-17", "2026-07-29", "2026-09-16", "2026-10-28",
]


def _klines(coin):
    path = os.path.join(CACHE, f"fomc_study_{coin}_1h.parquet")
    if os.path.exists(path) and time.time() - os.path.getmtime(path) < 6 * 3600:
        return pd.read_parquet(path)
    rows, t = [], int(pd.Timestamp(START).timestamp() * 1000)
    while True:
        for host in ("https://api.binance.com", "https://data-api.binance.vision"):
            try:
                r = requests.get(f"{host}/api/v3/klines", timeout=30,
                                 params={"symbol": f"{coin}USDT", "interval": "1h", "startTime": t, "limit": 1000})
                r.raise_for_status()
                batch = r.json()
                break
            except requests.RequestException:
                batch = None
        if not batch:
            break
        rows += batch
        t = batch[-1][0] + 3_600_000
        if len(batch) < 1000:
            break
    df = pd.DataFrame([(r[0], float(r[1])) for r in rows], columns=["t", "o"])
    s = df.set_index(pd.to_datetime(df["t"], unit="ms"))["o"]
    s = s[~s.index.duplicated()]
    s.to_frame().to_parquet(path)
    return s.to_frame()


def _t0(day):
    """14:00 America/New_York on `day`, as naive UTC."""
    return pd.Timestamp(f"{day} 14:00").tz_localize("America/New_York").tz_convert("UTC").tz_localize(None)


def _event_returns(opens, t0):
    """{rule_hold: net basket return} for one decision time, or None if data is missing."""
    def px(t):
        v = opens.reindex([t]).iloc[0]
        return v if v.notna().all() else None

    p_pre, p0, p1 = px(t0 - pd.Timedelta(hours=24)), px(t0), px(t0 + pd.Timedelta(hours=FIRST_MOVE_H))
    if p_pre is None or p0 is None or p1 is None:
        return None
    pre, first = p0 / p_pre - 1, p1 / p0 - 1
    out = {"first_move": first.mean(), "pre_move": pre.mean()}
    for h in HOLDS:
        a = px(t0 + pd.Timedelta(hours=FIRST_MOVE_H + h))
        b = px(t0 + pd.Timedelta(hours=h))
        if a is None or b is None:
            return None
        out[f"follow_{h}h"] = float((a / p1 - 1).mean())
        out[f"post_fade_{h}h"] = float((-np.sign(first) * (a / p1 - 1)).mean() - COST)
        out[f"pre_fade_{h}h"] = float((-np.sign(pre) * (b / p0 - 1)).mean() - COST)
    return out


def main():
    opens = pd.concat({c: _klines(c)["o"] for c in COINS}, axis=1)
    print(f"Data: {len(COINS)} coins, {opens.index.min():%Y-%m-%d} -> {opens.index.max():%Y-%m-%d %H:%M} UTC")

    fomc_days = pd.to_datetime(FOMC_DECISIONS)
    fomc = {d: _event_returns(opens, _t0(d)) for d in FOMC_DECISIONS}
    fomc = pd.DataFrame({d: r for d, r in fomc.items() if r}).T

    weds = pd.date_range(START, opens.index.max() - pd.Timedelta(days=3), freq="W-WED")
    far = [d for d in weds if np.abs((fomc_days - d).days).min() >= 7]
    base = {d: _event_returns(opens, _t0(d.strftime("%Y-%m-%d"))) for d in far}
    base = pd.DataFrame({d: r for d, r in base.items() if r}).T
    print(f"FOMC decisions graded: {len(fomc)}   baseline Wednesdays: {len(base)}\n")

    rng = np.random.default_rng(0)
    rows, pvals, labels = [], [], []
    for col in [c for c in fomc.columns if "fade" in c]:
        f, b = fomc[col].values, base[col].values
        perm = np.array([rng.choice(b, size=len(f), replace=False).mean() for _ in range(N_PERM)])
        diff = f.mean() - b.mean()
        p = float((np.abs(perm - b.mean()) >= abs(diff)).mean())
        boot = bootstrap_edge_significance(f)
        rows.append({"rule": col, "fomc_mean_%": f.mean() * 100, "fomc_win": (f > 0).mean(),
                     "base_mean_%": b.mean() * 100, "base_win": (b > 0).mean(),
                     "diff_%": diff * 100, "p_vs_base": p,
                     "fomc_90ci_total_%": f"{boot['ci_low_90'] * 100:+.1f}..{boot['ci_high_90'] * 100:+.1f}"
                     if boot["ci_low_90"] is not None else "n/a"})
        pvals.append(p)
        labels.append(col)
    pd.set_option("display.width", 200)
    print(pd.DataFrame(rows).round(3).to_string(index=False))
    print()
    print(multiple_testing_correction(pvals, labels).round(3).to_string(index=False))

    print("\nCorrelation of first move with what followed (FOMC, basket):")
    for h in HOLDS:
        r_f = np.corrcoef(fomc["first_move"], fomc[f"follow_{h}h"])[0, 1]
        r_b = np.corrcoef(base["first_move"], base[f"follow_{h}h"])[0, 1]
        print(f"  first 2h move vs next {h}h: FOMC r = {r_f:+.2f}   baseline r = {r_b:+.2f}   (negative = fade)")

    print("\nMost recent meetings (basket, net):")
    cols = ["pre_move", "first_move", "follow_24h", "post_fade_24h", "pre_fade_24h"]
    print((fomc[cols].tail(6) * 100).round(2).to_string())


if __name__ == "__main__":
    main()
