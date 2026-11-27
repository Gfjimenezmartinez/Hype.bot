"""Study #1 (+ #3c funding trap), docs/EDGE_RESEARCH_PLAN.md: does positioning predict price?

Rules frozen 2026-11-27, before the data existed.
  Sample    census_coin 5-min snapshots, only coin-snapshots with coverage >= MIN_COVERAGE
            (the share of exchange OI the census actually sees). Needs >= MIN_DAYS of data.
  Features  (each z-scored within coin over its own history, so deciles are cross-coin fair)
    imbalance     (tracked long - short) / (long + short)              crowding (thesis: fade)
    lev_skew      notional-weighted leverage, longs minus shorts       fragile side (fade)
    liq_skew      (short liqs within 2% above - long liqs within 2% below) / OI
                                                                       magnet (thesis: follow)
    liq_near      both sides within 2% / OI                            cascade fuel -> volatility
    smart_flow    1h change in smart-money net notional / OI           informed flow (follow)
    funding_trap  funding z  x  imbalance z (both sides crowded AND paying)     (fade)
  Targets   forward log return over 15m / 1h / 4h from the snapshot mark; forward 1h
            realised volatility (1-min marks, market_ctx) for liq_near.
  Test      top-decile minus bottom-decile mean forward return, clustered by hour (one value
            per hour across coins), both halves of the sample, Benjamini-Hochberg q=0.10
            across the whole feature x horizon grid. Benchmark: same statistic on random
            snapshot timestamps (shuffled feature within coin) -- must be beaten.
  Kill      no cell passes BH with the same sign in both halves -> the idea is dead.
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
LAB = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, LAB)
from collectors.store import read_stream                       # noqa: E402
from core.validation import cluster_t, benjamini_hochberg, two_sided_p   # noqa: E402

MIN_COVERAGE, MIN_DAYS = 0.40, 7
HORIZONS = {"15m": 3, "1h": 12, "4h": 48}                     # in 5-min snapshot steps
FEATURES = ["imbalance", "lev_skew", "liq_skew", "smart_flow", "funding_trap"]
OUT = os.path.join(HERE, "out")


def build():
    cc = read_stream("census_coin")
    if cc.empty:
        return cc, {}
    cc["t"] = pd.to_datetime(cc["ts"], unit="s").dt.floor("5min")
    cc = cc.drop_duplicates(["coin", "t"], keep="last").sort_values(["coin", "t"])
    days = (cc["t"].max() - cc["t"].min()).total_seconds() / 86400
    info = {"days": round(days, 2), "coins": cc.coin.nunique(), "rows": len(cc),
            "coverage_median": round(float(cc["coverage"].median()), 3),
            "share_rows_covered": round(float((cc["coverage"] >= MIN_COVERAGE).mean()), 3)}
    tot = cc["tracked_long"] + cc["tracked_short"]
    cc["imbalance"] = (cc["tracked_long"] - cc["tracked_short"]) / tot.where(tot > 0)
    cc["lev_skew"] = cc["lev_long"] - cc["lev_short"]
    cc["liq_skew"] = (cc["liqS_2"] - cc["liqL_2"]) / cc["oi_ntl"]
    cc["liq_near"] = (cc["liqS_2"] + cc["liqL_2"]) / cc["oi_ntl"]
    g = cc.groupby("coin")
    cc["smart_flow"] = (cc["smart_net"] - g["smart_net"].shift(12)) / cc["oi_ntl"]
    lm = np.log(cc["mark"])
    for h, k in HORIZONS.items():
        cc[f"fwd_{h}"] = g["mark"].shift(-k).pipe(np.log) - lm
        # a gap in the snapshot grid would silently stretch the horizon: drop those
        dt = g["t"].shift(-k) - cc["t"]
        cc.loc[dt != pd.Timedelta(minutes=5 * k), f"fwd_{h}"] = np.nan
    mc = read_stream("market_ctx")
    if not mc.empty:
        mc["t"] = pd.to_datetime(mc["ts"], unit="s").dt.floor("min")
        mc = mc.drop_duplicates(["coin", "t"]).sort_values(["coin", "t"])
        mc["r1"] = mc.groupby("coin")["mark"].transform(lambda s: np.log(s).diff())
        # realised vol over the NEXT 60 minutes, sampled at each 5-min snapshot time
        mc["fvol_1h"] = mc.groupby("coin")["r1"].transform(lambda s: s[::-1].rolling(60, min_periods=45).std()[::-1].shift(-1))
        f5 = mc[["coin", "t", "funding", "fvol_1h"]].copy()
        f5["t"] = f5["t"].dt.floor("5min")
        f5 = f5.drop_duplicates(["coin", "t"], keep="first")
        cc = cc.merge(f5, on=["coin", "t"], how="left")
    cc = cc[cc["coverage"] >= MIN_COVERAGE].copy()
    for f in FEATURES[:-1] + ["liq_near", "funding"]:
        if f in cc:
            cc[f"z_{f}"] = cc.groupby("coin")[f].transform(lambda s: (s - s.mean()) / s.std())
    if "z_funding" in cc:
        cc["z_funding_trap"] = cc["z_funding"] * cc["z_imbalance"]
    return cc, info


def decile_spread(df, zcol, ycol, shuffle_seed=None):
    d = df[[zcol, ycol, "t", "coin"]].dropna()
    if len(d) < 500:
        return None
    if shuffle_seed is not None:
        rng = np.random.default_rng(shuffle_seed)
        d[zcol] = d.groupby("coin")[zcol].transform(lambda s: rng.permutation(s.values))
    q = d[zcol].rank(pct=True)
    d["leg"] = np.where(q > 0.9, 1, np.where(q <= 0.1, -1, 0))
    d = d[d["leg"] != 0]
    hour = d["t"].dt.floor("h")
    per_hour = d.groupby([hour, "leg"])[ycol].mean().unstack()
    per_hour = per_hour.dropna()
    if len(per_hour) < 20:
        return None
    spread = (per_hour[1] - per_hour[-1]) * 1e4
    m, t, n = cluster_t(spread.values, spread.index)
    half = spread.index < spread.index[len(spread) // 2]
    return {"spread_bp": m, "t": t, "hours": n, "p": two_sided_p(t, n - 1),
            "h1_bp": spread[half].mean(), "h2_bp": spread[~half].mean()}


def main():
    os.makedirs(OUT, exist_ok=True)
    df, info = build()
    print("census data:", info)
    if not info or info["days"] < MIN_DAYS:
        print(f"VERDICT: INSUFFICIENT -- {info.get('days', 0)} of {MIN_DAYS} days collected.")
        return
    if df.empty:
        print(f"VERDICT: INSUFFICIENT COVERAGE -- no snapshot reaches {MIN_COVERAGE:.0%} of OI "
              f"(median {info['coverage_median']:.1%}). The census cannot see enough of the book; "
              "widen discovery or polling before testing.")
        return
    rows = []
    for f in FEATURES:
        for h in HORIZONS:
            r = decile_spread(df, f"z_{f}", f"fwd_{h}")
            if r is None:
                continue
            null = [decile_spread(df, f"z_{f}", f"fwd_{h}", shuffle_seed=s) for s in range(20)]
            null = [x["spread_bp"] for x in null if x]
            rows.append({"feature": f, "horizon": h, **r,
                         "random_p95_bp": float(np.quantile(np.abs(null), 0.95)) if null else np.nan})
    if "z_liq_near" in df and "fvol_1h" in df:
        r = decile_spread(df, "z_liq_near", "fvol_1h")
        if r:
            rows.append({"feature": "liq_near", "horizon": "vol_1h", **r, "random_p95_bp": np.nan})
    res = pd.DataFrame(rows)
    res["bh"] = benjamini_hochberg(res["p"].fillna(1).values, q=0.10)
    res["both_halves"] = np.sign(res["h1_bp"]) == np.sign(res["h2_bp"])
    res["beats_random"] = res["spread_bp"].abs() > res["random_p95_bp"].fillna(np.inf)
    res["PASS"] = res["bh"] & res["both_halves"] & (res["beats_random"] | (res["horizon"] == "vol_1h"))
    pd.set_option("display.width", 250)
    print(res.round(3).to_string(index=False))
    res.to_csv(os.path.join(OUT, "positioning_results.csv"), index=False)
    passed = res[res["PASS"]]
    print("\nVERDICT:", "PASS -> " + ", ".join(f"{r.feature}@{r.horizon} ({r.spread_bp:+.1f}bp)" for r in passed.itertuples())
          if len(passed) else "FAIL -- no feature passes BH + both halves + random benchmark")


if __name__ == "__main__":
    main()
