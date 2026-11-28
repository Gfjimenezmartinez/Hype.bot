"""Study #5 (docs/EDGE_RESEARCH_PLAN.md): meta-labeling -- which of a bot's OWN signals work?

Not "where will price go" (that failed: the parent's ML is a coin flip without its gate), but
"given that this bot fired, in this context, is this one of its good signals?"

  Rows     every graded lab signal (perp, outcome known): the bot's own feature vector
           (core/features.py), its R multiple, and CONTEXT the bot never used, read from the
           collectors as of the signal time (as-of join, no look-ahead):
             funding, premium (market_ctx); HL minus CEX predicted funding (pred_funding);
             crowding imbalance, leverage skew, liquidations within 2% each side / OI,
             smart-money net / OI (census_coin, only where coverage >= MIN_COVERAGE);
             Binance-HL gap in bp for the 12 lead coins (leadlag_1s).
  Model    L2 logistic (y = R > 0), pooled across bots with bot dummies; every feature
           standardised inside the training fold.
  CV       purged k-fold (labels span entry->exit) with a 1% embargo.
  Metric   LIFT = mean R of the signals the model would TAKE (p >= fold median) minus mean
           R of all signals in that fold. p-value: the same pipeline on label-shuffled data
           (200 permutations). Reported against the INSUFFICIENT bar (MIN_ROWS graded rows).
"""
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
LAB = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, LAB)
from core.paths import data_root                               # noqa: E402
from core.validation import purged_kfold                       # noqa: E402
from collectors.store import read_stream                       # noqa: E402

MIN_ROWS, MIN_COVERAGE, PERMS = 200, 0.40, 200
OUT = os.path.join(HERE, "out")


def graded_signals():
    rows = []
    root = data_root()
    for bot in sorted(os.listdir(root)):
        sp = os.path.join(root, bot, "signals.csv")
        if not os.path.exists(sp):
            continue
        sig = pd.read_csv(sp)
        tr = [pd.read_csv(p) for p in (os.path.join(root, bot, "shadow", "trades.csv"),
                                       os.path.join(root, bot, "trades.csv")) if os.path.exists(p)]
        if sig.empty or not tr:
            continue
        t = pd.concat(tr, ignore_index=True).drop_duplicates("trade_id").set_index("trade_id")
        for _, s in sig.iterrows():
            tid = s["shadow_trade_id"] if isinstance(s.get("shadow_trade_id"), str) else s.get("main_trade_id")
            if not isinstance(tid, str) or tid not in t.index or str(s["coin"]).startswith("@"):
                continue
            x = t.loc[tid]
            if not isinstance(x.get("exit_time"), str) or pd.isna(x.get("r_multiple")):
                continue
            feats = json.loads(s["features"]) if isinstance(s.get("features"), str) else {}
            rows.append({"bot": bot, "coin": s["coin"], "t0": pd.Timestamp(s["time"]),
                         "t1": pd.Timestamp(x["exit_time"]), "R": float(x["r_multiple"]),
                         **{f"f_{k}": v for k, v in feats.items() if isinstance(v, (int, float))}})
    return pd.DataFrame(rows)


def _asof(left, right, by, cols, tol):
    if right.empty:
        return pd.DataFrame(index=left.index, columns=cols)
    right = right.sort_values("t")
    l = left[["t0", by]].rename(columns={"t0": "t"}).reset_index().sort_values("t")
    m = pd.merge_asof(l, right[["t", by] + cols], on="t", by=by, direction="backward", tolerance=tol)
    return m.set_index("index").reindex(left.index)[cols]


def add_context(df):
    if df.empty:
        return df
    start = (df["t0"].min() - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    mc = read_stream("market_ctx", start)
    if not mc.empty:
        mc["t"] = pd.to_datetime(mc["ts"], unit="s")
        df[["c_funding", "c_premium"]] = _asof(df, mc, "coin", ["funding", "premium"], pd.Timedelta("3min")).values
    pf = read_stream("pred_funding", start)
    if not pf.empty:
        pf["t"] = pd.to_datetime(pf["ts"], unit="s")
        pf["xv_spread"] = pf["hl"] - pf[["bin", "bybit"]].mean(axis=1)
        df["c_xv_spread"] = _asof(df, pf, "coin", ["xv_spread"], pd.Timedelta("10min")).values[:, 0]
    cc = read_stream("census_coin", start)
    if not cc.empty:
        cc["t"] = pd.to_datetime(cc["ts"], unit="s")
        cc = cc[cc["coverage"] >= MIN_COVERAGE].copy()
        tot = cc["tracked_long"] + cc["tracked_short"]
        cc["imbalance"] = (cc["tracked_long"] - cc["tracked_short"]) / tot.where(tot > 0)
        cc["lev_skew"] = cc["lev_long"] - cc["lev_short"]
        cc["liq_up2"] = cc["liqS_2"] / cc["oi_ntl"]
        cc["liq_dn2"] = cc["liqL_2"] / cc["oi_ntl"]
        cc["smart_oi"] = cc["smart_net"] / cc["oi_ntl"]
        cols = ["imbalance", "lev_skew", "liq_up2", "liq_dn2", "smart_oi"]
        df[[f"c_{c}" for c in cols]] = _asof(df, cc, "coin", cols, pd.Timedelta("10min")).values
    ll = pd.concat([read_stream("leadlag_1s", start), read_stream("leadlag2_1s", start)], ignore_index=True)
    if not ll.empty:
        ll["t"] = pd.to_datetime(ll["ts"], unit="s")
        long = []
        for c in [k[:-3] for k in ll.columns if k.endswith("_hl") and not k.endswith("_hl_spr")]:
            if f"{c}_bn" in ll:
                g = pd.DataFrame({"t": ll["t"], "coin": c,
                                  "gap_bp": (np.log(ll[f"{c}_bn"].astype(float)) - np.log(ll[f"{c}_hl"].astype(float))) * 1e4})
                long.append(g.dropna())
        if long:
            df["c_bn_gap_bp"] = _asof(df, pd.concat(long), "coin", ["gap_bp"], pd.Timedelta("5s")).values[:, 0]
    # every context feature is side-signed so "good for this trade" points the same way
    side = np.where(df.get("f_side", pd.Series(1, index=df.index)) >= 0, 1, -1)
    for c in [c for c in df.columns if c.startswith("c_") and c not in ("c_liq_up2", "c_liq_dn2")]:
        df[c] = pd.to_numeric(df[c], errors="coerce") * side
    if "c_liq_up2" in df:                       # liquidations in the trade's favour vs against it
        up, dn = pd.to_numeric(df["c_liq_up2"], errors="coerce"), pd.to_numeric(df["c_liq_dn2"], errors="coerce")
        df["c_liq_with"] = np.where(side > 0, up, dn)
        df["c_liq_against"] = np.where(side > 0, dn, up)
        df = df.drop(columns=["c_liq_up2", "c_liq_dn2"])
    return df


def cv_lift(X, y, R, t0, t1, seed=0, shuffle=False):
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    rng = np.random.default_rng(seed)
    yy = rng.permutation(y) if shuffle else y
    lifts, w = [], []
    for tr, te in purged_kfold(t0, t1, k=5, embargo_frac=0.01):
        if len(set(yy[tr])) < 2 or len(te) < 10:
            continue
        m = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(C=0.3, max_iter=500))
        m.fit(X[tr], yy[tr])
        p = m.predict_proba(X[te])[:, 1]
        take = p >= np.median(p)
        lifts.append(R[te][take].mean() - R[te].mean())
        w.append(len(te))
    return float(np.average(lifts, weights=w)) if lifts else float("nan")


def main():
    os.makedirs(OUT, exist_ok=True)
    df = add_context(graded_signals())
    n = len(df)
    print(f"graded perp signals: {n} from {df.bot.nunique() if n else 0} bots "
          f"(need {MIN_ROWS} for a verdict)")
    if n:
        print(df.groupby("bot")["R"].agg(["size", "mean"]).round(3).to_string())
        ctx = [c for c in df.columns if c.startswith("c_")]
        print("context coverage (non-null share):", df[ctx].notna().mean().round(2).to_dict() if ctx else "none yet")
    df.to_csv(os.path.join(OUT, "meta_dataset.csv"), index=False)
    ctx = [c for c in df.columns if c.startswith("c_")]
    # (A) the bots' own features only; (B) with collector context, on the rows that have it.
    # B is the real test of the plan (context the bots never used) and only exists for
    # signals after the collectors started (2026-11-27).
    with_ctx = df[df[ctx].notna().any(axis=1)] if ctx else df.iloc[0:0]
    for label, sub, cols in (("A own features", df, "f_"), ("B + context", with_ctx, ("f_", "c_"))):
        if len(sub) < MIN_ROWS:
            print(f"\nVERDICT {label}: INSUFFICIENT -- {len(sub)} of {MIN_ROWS} graded signals.")
            continue
        run(sub, cols, label)


def run(df, prefixes, label):
    df = df.sort_values("t0").reset_index(drop=True)
    feat = [c for c in df.columns if c.startswith(prefixes) and df[c].notna().mean() >= 0.3]
    X = pd.concat([df[feat].apply(pd.to_numeric, errors="coerce"),
                   pd.get_dummies(df["bot"], prefix="bot", dtype=float)], axis=1).values.astype(float)
    y, R = (df["R"] > 0).astype(int).values, df["R"].values
    t0, t1 = df["t0"].values.astype("int64"), df["t1"].values.astype("int64")
    lift = cv_lift(X, y, R, t0, t1)
    null = np.array([cv_lift(X, y, R, t0, t1, seed=i, shuffle=True) for i in range(PERMS)])
    p = float((np.sum(null >= lift) + 1) / (np.isfinite(null).sum() + 1))
    print(f"\n[{label}] n={len(df)}, {len(feat)} features: purged-CV lift from taking the model's top half "
          f"= {lift:+.3f}R per signal (permutation p = {p:.3f}; baseline mean R {R.mean():+.3f})")
    print(f"VERDICT {label}:", "PASS (meta-filter adds R)" if lift > 0 and p < 0.05 else "FAIL (no reliable lift)")


if __name__ == "__main__":
    main()
