"""Train the frozen models used live by b50 (b31 + ML gate) and b51 (b19 + ML sizing).

Data: every graded signal of b31 / b19 in the Binance 2022-2026 replay (run 2026-11-28_0213),
features as logged by the replay, minus the venue-dependent ones (see core/mlgate.py).
Designs chosen by the walk-forward comparison (research/replay/ml_variants.py, rerun without
those features on 2026-11-28):
  b50  logistic on win/loss; take a trade if P(win) >= the training win rate.
       walk-forward: +0.007R -> +0.106R per trade, 48% taken, both halves positive.
  b51  ridge on R (clipped +-5); size = clip(predicted R / training mean R, 0.5, 1.5).
       walk-forward: total R kept 178% (sized), both halves positive.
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

RUN = os.path.join(os.path.expanduser("~"), ".cryptobotslab", "replay_bn", "runs", "2026-11-28_0213")
DROP = {"log_day_vlm", "side_funding_apy"}


def feats_of(df):
    return [c for c in df.columns if c not in {"time", "y", "R"} | DROP and df[c].notna().mean() >= 0.5]


def main():
    import sklearn
    for src, dst, kind in (("b31_td_sequential", "b50_td_sequential_mlgate", "gate"),
                           ("b19_spike_continuation", "b51_spike_continuation_mlsize", "size")):
        df = graded(os.path.join(RUN, src))
        df = df[df["R"].notna()].reset_index(drop=True)
        f = feats_of(df)
        X = df[f].astype(float).values
        art = {"bot": dst, "source_bot": src, "kind": kind, "features": f, "n": len(df),
               "trained_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "data": RUN, "sklearn": sklearn.__version__,
               "period": f"{df['time'].min().date()}..{df['time'].max().date()}"}
        if kind == "gate":
            art["model"] = clf().fit(X, df["y"].values)
            art["thr"] = float(df["y"].mean())
            p = art["model"].predict_proba(X)[:, 1]
            print(f"{dst}: {len(df)} rows, {len(f)} features, thr P(win) >= {art['thr']:.3f}; "
                  f"in-sample take rate {(p >= art['thr']).mean():.0%}")
        else:
            R = df["R"].clip(-5, 5).values
            art["model"] = reg().fit(X, R)
            art["mean_R"] = float(R.mean())
            m = np.clip(art["model"].predict(X) / art["mean_R"], 0.5, 1.5)
            print(f"{dst}: {len(df)} rows, {len(f)} features, mean R {art['mean_R']:+.3f}; "
                  f"in-sample size mult median {np.median(m):.2f}, at floor {np.mean(m == 0.5):.0%}, at cap {np.mean(m == 1.5):.0%}")
        os.makedirs(os.path.join(LAB, "bots", dst), exist_ok=True)
        with open(os.path.join(LAB, "bots", dst, "model.pkl"), "wb") as fh:
            pickle.dump(art, fh)
        print("   features:", ", ".join(f))


if __name__ == "__main__":
    main()
