"""Which ML design helps fat-tailed bots (b1, b21) without hurting the ones it already helps?

Same replayed signals, features and walk-forward as ml_walkforward.py (refit monthly on
everything graded before the month, predict the month, out of sample only). Variants:
  A  current     logistic on win/loss; take if proba >= training win rate
  B  weighted    logistic on win/loss, sample weight |R|; take if proba >= weighted win rate
  C  R-ridge     ridge regression on R (clipped +-5); take if predicted R > 0
  D  tail        logistic on R >= 1; skip only the bottom 25% (training-score quantile)
  E  skip-worst  model A, but skip only its bottom 25% (training-score quantile)
  F  sizing      take all; size = clip(predicted R / training mean R, 0.5, 1.5) from C
Per variant: share of trades taken, mean R of what is taken (sized for F), total R kept vs
taking everything, and lift in each half of the out-of-sample period (stability check).
  python research/replay/ml_variants.py <run_dir> bot [bot ...]
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
from ml_walkforward import graded  # noqa: E402
from core import ml  # noqa: E402
from sklearn.impute import SimpleImputer  # noqa: E402
from sklearn.linear_model import LogisticRegression, Ridge  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

clf = lambda: make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(C=0.5, max_iter=500))
reg = lambda: make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=10.0))


def predict_month(tr, te, feats):
    X, Xt = tr[feats].astype(float).values, te[feats].astype(float).values
    R = tr["R"].clip(-5, 5).values
    y, w = tr["y"].values, np.abs(tr["R"].values) + 1e-3
    out = {}
    a = clf().fit(X, y)
    pa_tr, pa = a.predict_proba(X)[:, 1], a.predict_proba(Xt)[:, 1]
    out["A"] = pa >= y.mean()
    b = clf().fit(X, y, logisticregression__sample_weight=w)
    out["B"] = b.predict_proba(Xt)[:, 1] >= (w * y).sum() / w.sum()
    c = reg().fit(X, R)
    pc = c.predict(Xt)
    out["C"] = pc > 0
    yt = (tr["R"].values >= 1).astype(int)
    if len(set(yt)) == 2:
        d = clf().fit(X, yt)
        out["D"] = d.predict_proba(Xt)[:, 1] >= np.quantile(d.predict_proba(X)[:, 1], 0.25)
    else:
        out["D"] = np.ones(len(te), bool)
    out["E"] = pa >= np.quantile(pa_tr, 0.25)
    m = R.mean()
    out["F"] = np.clip(pc / m, 0.5, 1.5) if m > 0 else np.where(pc > 0, 1.5, 0.5)
    return out


def run(df):
    df = df[df["R"].notna()].reset_index(drop=True)
    feats = [c for c in df.columns if c not in ("time", "y", "R") and df[c].notna().mean() >= 0.5]
    month = df["time"].dt.to_period("M")
    parts = []
    for mo in month.unique():
        tr, te = df[month < mo], df[month == mo]
        if len(tr) < ml.MIN_LABELED or tr["y"].nunique() < 2:
            continue
        parts.append(te.assign(**{f"v_{k}": v for k, v in predict_month(tr, te, feats).items()}))
    if not parts:
        return None
    o = pd.concat(parts).reset_index(drop=True)
    half = o["time"] >= o["time"].iloc[len(o) // 2]
    R, rows = o["R"], []
    for v in "ABCDEF":
        w = o[f"v_{v}"].astype(float)
        mean = lambda s: (w[s] * R[s]).sum() / w[s].sum() if w[s].sum() else np.nan
        allR = lambda s: R[s].mean()
        rows.append({"variant": v, "taken_pct": round((w > 0).mean() * 100) if v != "F" else 100,
                     "R_per_trade": round(mean(slice(None)), 3), "R_all": round(R.mean(), 3),
                     "total_R_kept_pct": round((w * R).sum() / R.sum() * 100) if R.sum() > 0 else np.nan,
                     "lift_1st_half": round(mean(~half) - allR(~half), 3),
                     "lift_2nd_half": round(mean(half) - allR(half), 3)})
    return pd.DataFrame(rows), len(o)


if __name__ == "__main__":
    for b in sys.argv[2:]:
        res = run(graded(os.path.join(sys.argv[1], b)))
        if res is None:
            print(b, "too few graded signals")
            continue
        t, n = res
        print(f"\n{b}  ({n} out-of-sample trades)")
        print(t.to_string(index=False), flush=True)
