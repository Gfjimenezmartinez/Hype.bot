"""
================================================================
Script 25 — ML Forecast Signal (Confidence-Gated Logistic Regression)
================================================================
Every ML script so far (23: Ridge/Lasso regression, 24: Perceptron/
SVM/MLP/KNN/RF/LogReg classification) has been a standalone diagnostic
-- validating whether a signal generalizes out-of-sample, never
actually feeding a trade decision. This script closes that loop with
the one result that actually looked like signal rather than noise:
Script 24's confidence-thresholded Logistic Regression (e.g. MSTR:
70.6% accuracy at 13% coverage vs. a 56.3% baseline). Deliberately not
a bigger ensemble -- just the one validated, simple model.

get_ml_signal(df) is the public API, consumed by Script 17's trade
planner as a bounded conviction modulator (same pattern already used
there for Script 21's LQR output) -- not a replacement for the
existing regime/trend/quantile logic, and not a hard veto.

Reuses Script 24's build_classification_dataset/fit_logistic/
confidence_threshold_curve and Script 23's chronological_split rather
than re-deriving any of it.
================================================================
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from importlib import import_module as _im
import warnings
warnings.filterwarnings("ignore")

from data_loader import load_all_assets, LOOKBACK_DAYS

_r23 = _im("23_ml_alpha_model")
_r24 = _im("24_classification_signals")
chronological_split          = _r23.chronological_split
build_classification_dataset = _r24.build_classification_dataset
fit_logistic                 = _r24.fit_logistic
confidence_threshold_curve   = _r24.confidence_threshold_curve

PLOT_STYLE = "seaborn-v0_8-darkgrid"
DEFAULT_CONF_THRESHOLD = 0.60   # informed by Script 24's confidence-threshold sweep
MIN_ROWS = 120


# ============================================================
# Public API — consumed by Script 17
# ============================================================
def get_ml_signal(df, conf_threshold=DEFAULT_CONF_THRESHOLD):
    """
    LONG/SHORT/FLAT direction call for tomorrow, gated by confidence:
      - Fits on a chronological train split, reports HONEST recent
        out-of-sample accuracy at conf_threshold on the held-out split
        (recent_test_acc/recent_coverage) -- numbers the live model
        hasn't seen.
      - Refits on the FULL history for the actual live prediction --
        the holdout's job is to produce an honest validation number,
        not to be permanently withheld from the model making the call.
    """
    X, y, feat_cols = build_classification_dataset(df)
    if len(X) < MIN_ROWS:
        return {"signal": "FLAT", "proba_up": 0.5, "confidence": 0.0,
                "recent_test_acc": np.nan, "recent_coverage": 0.0, "top_features": []}

    X_tr, X_te, y_tr, y_te = chronological_split(X, y)

    clf_val = fit_logistic(X_tr, y_tr)
    coverage, accuracy = confidence_threshold_curve(clf_val, X_te, y_te, thresholds=[conf_threshold])
    recent_coverage = float(coverage[0])
    recent_test_acc = float(accuracy[0])   # NaN if nothing crossed the threshold

    clf_live = fit_logistic(X, y)
    up_idx = list(clf_live.classes_).index(1)
    proba_up = float(clf_live.predict_proba(X.iloc[[-1]])[:, up_idx][0])

    if proba_up >= conf_threshold:
        signal = "LONG"
    elif proba_up <= 1 - conf_threshold:
        signal = "SHORT"
    else:
        signal = "FLAT"
    confidence = abs(proba_up - 0.5) * 2

    coef = clf_live.named_steps["logreg"].coef_.flatten()
    top_idx = np.argsort(np.abs(coef))[::-1][:3]
    top_features = [feat_cols[i] for i in top_idx]

    return {
        "signal": signal, "proba_up": proba_up, "confidence": confidence,
        "recent_test_acc": recent_test_acc, "recent_coverage": recent_coverage,
        "top_features": top_features,
    }


# ============================================================
# Validation detail (main()/plotting only -- not part of the API
# Script 17 uses, keeps get_ml_signal() cheap and single-purpose)
# ============================================================
def _validation_predictions(df, conf_threshold=DEFAULT_CONF_THRESHOLD):
    X, y, _ = build_classification_dataset(df)
    X_tr, X_te, y_tr, y_te = chronological_split(X, y)
    clf_val = fit_logistic(X_tr, y_tr)
    up_idx = list(clf_val.classes_).index(1)
    proba_up = clf_val.predict_proba(X_te)[:, up_idx]
    return X_te.index, proba_up, y_te.values


# ============================================================
# Plotting — one simple plot per ticker, not another dashboard
# ============================================================
def plot_signal(ticker, dates, proba_up, y_actual, conf_threshold=DEFAULT_CONF_THRESHOLD):
    plt.style.use(PLOT_STYLE)
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(dates, proba_up, color="royalblue", lw=1.3, label="P(up)")
    ax.axhline(conf_threshold, color="forestgreen", lw=0.8, ls="--", label=f"LONG >= {conf_threshold}")
    ax.axhline(1 - conf_threshold, color="tomato", lw=0.8, ls="--", label=f"SHORT <= {1-conf_threshold:.2f}")
    ax.axhline(0.5, color="gray", lw=0.5, ls=":")
    up_days = y_actual == 1
    ax.scatter(np.array(dates)[up_days], np.full(up_days.sum(), 1.03), marker="^",
               s=12, color="forestgreen", label="actual up")
    ax.scatter(np.array(dates)[~up_days], np.full((~up_days).sum(), -0.03), marker="v",
               s=12, color="tomato", label="actual down")
    ax.set_ylim(-0.1, 1.1)
    ax.set_ylabel("P(up)")
    ax.legend(fontsize=7, ncol=2)
    ax.set_title(f"{ticker} — ML Forecast Signal (recent validation window)", fontsize=10)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()


# ============================================================
# Main
# ============================================================
def main():
    print("=" * 65)
    print("ML FORECAST SIGNAL")
    print("Confidence-Gated Logistic Regression (validated in Script 24)")
    print("=" * 65)

    assets_data = load_all_assets(period_days=LOOKBACK_DAYS)
    summary = []

    for ticker, df in assets_data.items():
        print(f"\n{'─'*50}")
        print(f"  {ticker}   ${df['close'].iloc[-1]:.2f}")
        print(f"{'─'*50}")

        try:
            sig = get_ml_signal(df)
            print(f"  Signal: {sig['signal']}  P(up)={sig['proba_up']:.3f}  "
                  f"confidence={sig['confidence']:.0%}")
            print(f"  Recent validated accuracy: {sig['recent_test_acc']:.3f}  "
                  f"(coverage {sig['recent_coverage']*100:.0f}% of recent test days)")
            print(f"  Top features: {sig['top_features']}")

            summary.append({
                "Ticker": ticker, "Signal": sig["signal"],
                "P_up": f"{sig['proba_up']:.3f}", "Confidence": f"{sig['confidence']:.0%}",
                "Recent_Acc": f"{sig['recent_test_acc']:.3f}",
                "Coverage": f"{sig['recent_coverage']*100:.0f}%",
            })

            dates, proba_up, y_actual = _validation_predictions(df)
            plot_signal(ticker, dates, proba_up, y_actual)

        except Exception as e:
            print(f"  Error: {e}")

    if summary:
        print("\n" + "=" * 65)
        print("ML FORECAST SIGNAL SUMMARY")
        print("=" * 65)
        print(pd.DataFrame(summary).to_string(index=False))

    print("\nML forecast signal complete.")


if __name__ == "__main__":
    main()
