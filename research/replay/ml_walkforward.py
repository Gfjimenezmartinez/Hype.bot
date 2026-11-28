"""Walk-forward test of each bot's shadow ML (core/ml.py) on REPLAYED signals.

Mirrors live: the same features, the same label (that trade's net P&L > 0, shadow copy first),
the same model (imputer + scaler + L2 logistic). Refit at the start of every month on all
signals graded before it (>= ml.MIN_LABELED, both classes), predict that month's signals.
Out of sample only. Reports per bot:
  auc       pooled out-of-sample AUC, with a permutation p (labels shuffled, 500x)
  gate      causal rule "take the trade only if proba >= the training win rate"
            -> mean R of taken vs skipped trades, and the R/trade change vs taking all
  python research/replay/ml_walkforward.py <run_dir> [bot ...]
"""
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
from core import ml  # noqa: E402


def graded(bot_dir):
    sp = os.path.join(bot_dir, "signals.csv")
    tps = [os.path.join(bot_dir, "trades.csv"), os.path.join(bot_dir, "shadow", "trades.csv")]
    if not os.path.exists(sp):
        return pd.DataFrame()
    tr = pd.concat([pd.read_csv(p) for p in tps if os.path.exists(p)], ignore_index=True)
    if tr.empty:
        return pd.DataFrame()
    tr = tr[tr["exit_reason"] != "replay end"]
    tr["group"] = tr["group"].fillna("").astype(str)
    gnet = tr[tr.group != ""].groupby("group")["net_pnl"].sum()
    by = tr.drop_duplicates("trade_id").set_index("trade_id")
    rows = []
    for _, s in pd.read_csv(sp).iterrows():
        tid = s["shadow_trade_id"] if isinstance(s.get("shadow_trade_id"), str) else s.get("main_trade_id")
        if not isinstance(tid, str) or tid not in by.index:
            continue
        t = by.loc[tid]
        net = gnet.get(t["group"], t["net_pnl"]) if t["group"] else t["net_pnl"]
        rows.append({"time": pd.Timestamp(s["time"]), "y": int(net > 0),
                     "R": pd.to_numeric(t.get("r_multiple"), errors="coerce"), **json.loads(s["features"])})
    return pd.DataFrame(rows).sort_values("time").reset_index(drop=True) if rows else pd.DataFrame()


def walk(df, seed=0):
    feats = [c for c in df.columns if c not in ("time", "y", "R") and df[c].notna().mean() >= 0.5]
    month = df["time"].dt.to_period("M")
    out = []
    for m in month.unique():
        tr, te = df[month < m], df[month == m]
        if len(tr) < ml.MIN_LABELED or tr["y"].nunique() < 2:
            continue
        model, rep = ml.train(tr[feats + ["time", "y"]])
        if model is None:
            continue
        p = model.predict_proba(te[rep["features"]].astype(float).values)[:, 1]
        out.append(te.assign(proba=p, thr=tr["y"].mean()))
    if not out:
        return None
    o = pd.concat(out)
    auc = ml._auc(o["y"].values, o["proba"].values)
    rng = np.random.default_rng(seed)
    null = np.array([ml._auc(rng.permutation(o["y"].values), o["proba"].values) for _ in range(500)])
    take = o["proba"] >= o["thr"]
    R = o["R"]
    return {"oos": len(o), "auc": round(auc, 3), "perm_p": round(float((np.sum(null >= auc) + 1) / 501), 3),
            "take_pct": round(take.mean() * 100), "R_all": round(R.mean(), 3),
            "R_taken": round(R[take].mean(), 3) if take.any() else np.nan,
            "R_skipped": round(R[~take].mean(), 3) if (~take).any() else np.nan,
            "lift_R": round(R[take].mean() - R.mean(), 3) if take.any() else np.nan}


def main(run_dir, bots=None):
    rows = []
    for b in bots or sorted(os.listdir(run_dir)):
        d = os.path.join(run_dir, b)
        if not os.path.isdir(d):
            continue
        df = graded(d)
        res = walk(df) if len(df) >= ml.MIN_LABELED * 2 else None
        rows.append({"bot": b, "graded": len(df), **(res or {"oos": 0})})
        print(rows[-1], flush=True)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    r = main(sys.argv[1], sys.argv[2:] or None)
    print(r.to_string(index=False))
