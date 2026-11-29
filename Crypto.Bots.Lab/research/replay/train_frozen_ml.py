"""Train the frozen models used live by the ML-gated / ML-sized bots:
  b50 (b31 + gate A), b51 (b19 + sizing), b59 (b21 + gate D), b60 (b2 + gate E).
An existing model.pkl is NEVER overwritten (a deployed model is frozen; retraining = a new bot).

Data: every graded signal of b31 / b19 in the Binance 2022-2026 replay (run 2026-11-28_0213),
features as logged by the replay, minus the venue-dependent ones (see core/mlgate.py).
Designs chosen by the walk-forward comparison (research/replay/ml_variants.py, rerun without
those features on 2026-11-28):
  b50  logistic on win/loss; take a trade if P(win) >= the training win rate.
       walk-forward: +0.007R -> +0.106R per trade, 48% taken, both halves positive.
  b51  ridge on R (clipped +-5); size = clip(predicted R / training mean R, 0.5, 1.5).
       walk-forward: total R kept 178% (sized), both halves positive.
  b59  design D: logistic on "R >= 1" (big winner); skip the bottom 25% of training scores.
       walk-forward (b21): +0.195 -> +0.237R per trade, 70% taken, both halves positive.
  b60  design E: logistic on win/loss; skip the bottom 25% of training scores.
       walk-forward (b2): total R kept 118%, 74% taken, both halves positive.
Fit on ALL rows (the live record is the out-of-sample test).
  python research/replay/train_frozen_ml.py
"""
import os
import pickle
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
LAB = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
sys.path.insert(0, LAB)
from ml_variants import clf, reg  # noqa: E402
from ml_walkforward import graded  # noqa: E402

DROP = {"log_day_vlm", "side_funding_apy"}


def feats_of(df):
    return [c for c in df.columns if c not in {"time", "y", "R"} | DROP and df[c].notna().mean() >= 0.5]


BN = os.path.join(os.path.expanduser("~"), ".cryptobotslab", "replay_bn", "runs")
SPECS = [  # (replay run, source bot, new bot, design)
    ("2026-11-28_0213", "b31_td_sequential", "b50_td_sequential_mlgate", "A"),
    ("2026-11-28_0213", "b19_spike_continuation", "b51_spike_continuation_mlsize", "F"),
    ("2026-11-28_0213", "b21_weekly_rsi_short", "b59_weekly_rsi_short_mlgate", "D"),
    ("2026-11-28_0155", "b2_pullback_in_trend", "b60_pullback_mlgate", "E"),
]


def main():
    import sklearn
    for run, src, dst, design in SPECS:
        out = os.path.join(LAB, "bots", dst, "model.pkl")
        if os.path.exists(out):
            print(f"{dst}: model.pkl exists -- frozen, not retrained")
            continue
        df = graded(os.path.join(BN, run, src))
        df = df[df["R"].notna()].reset_index(drop=True)
        f = feats_of(df)
        X = df[f].astype(float).values
        art = {"bot": dst, "source_bot": src, "design": design, "kind": "size" if design == "F" else "gate",
               "features": f, "n": len(df), "trained_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
               "data": os.path.join(BN, run), "sklearn": sklearn.__version__,
               "period": f"{df['time'].min().date()}..{df['time'].max().date()}"}
        if design == "F":
            R = df["R"].clip(-5, 5).values
            art["model"] = reg().fit(X, R)
            art["mean_R"] = float(R.mean())
            print(f"{dst}: {len(df)} rows, {len(f)} features, mean R {art['mean_R']:+.3f}")
        else:
            y = (df["R"].values >= 1).astype(int) if design == "D" else df["y"].values
            art["model"] = clf().fit(X, y)
            p = art["model"].predict_proba(X)[:, 1]
            art["thr"] = float(y.mean()) if design == "A" else float(np.quantile(p, 0.25))
            print(f"{dst}: {len(df)} rows, {len(f)} features, design {design}, thr {art['thr']:.3f}, "
                  f"in-sample take rate {(p >= art['thr']).mean():.0%}")
        os.makedirs(os.path.dirname(out), exist_ok=True)
        with open(out, "wb") as fh:
            pickle.dump(art, fh)
        print("   features:", ", ".join(f))

if __name__ == "__main__":
    main()
