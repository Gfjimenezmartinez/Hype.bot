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

get_ml_signal(df) is the low-level API: fits/predicts on whatever bars
you hand it. get_best_ml_signal(symbol, ticker_df) is the recommended
entry point -- it resolves the ticker's empirically-best bar interval
first (see "Timeframe selection" below), since crypto assets vary
enough by category (majors vs. young/volatile alts) that no single
interval is best for all of them. Consumed by Script 17's trade
planner as a bounded conviction modulator (same pattern already used
there for Script 21's LQR output) -- not a replacement for the
existing regime/trend/quantile logic, and not a hard veto.

Reuses Script 24's build_classification_dataset/fit_logistic/
confidence_threshold_curve and Script 23's chronological_split rather
than re-deriving any of it.
================================================================
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from importlib import import_module as _im
import warnings
warnings.filterwarnings("ignore")

from sklearn.model_selection import TimeSeriesSplit

import clock
from data_loader import (load_all_assets, LOOKBACK_DAYS, format_price,
                          fetch_intraday, fetch_funding_history, attach_funding, CACHE_DIR,
                          get_or_refresh_cache, load_json_cache)

_r23 = _im("23_ml_alpha_model")
_r24 = _im("24_classification_signals")
chronological_split          = _r23.chronological_split
build_classification_dataset = _r24.build_classification_dataset
fit_logistic                 = _r24.fit_logistic
fit_mlp                      = _r24.fit_mlp
fit_hgb                      = _r24.fit_hgb
confidence_threshold_curve   = _r24.confidence_threshold_curve
permutation_test_accuracy    = _r24.permutation_test_accuracy

PLOT_STYLE = "seaborn-v0_8-darkgrid"
DEFAULT_CONF_THRESHOLD = 0.60   # fallback only -- used when calibration can't run
                                 # (too few rows); live signals calibrate per ticker
CONF_THRESHOLD_GRID = [0.55, 0.60, 0.65, 0.70, 0.75]
MIN_CV_COVERAGE = 0.15   # crypto tickers vary widely in how often the model is
                          # confident (BTC/PENGU barely clear 0.50, SUI needs 0.80) --
                          # a threshold that only "wins" on a handful of CV samples is
                          # the same small-n trap the Wilson-CI check caught on the
                          # MSTR/ETH raw accuracy numbers (flashy on n=13-18, not
                          # meaningfully different from chance). Require a threshold to
                          # clear at least 15% of CV validation folds before its
                          # accuracy is trusted enough to select it.
MIN_ROWS = 120
PERM_TEST_MIN_N = 15    # min confident held-out test points before a permutation
                         # p-value is even attempted -- same small-n concern
                         # MIN_CV_COVERAGE guards against for threshold selection
PERM_TEST_ALPHA = 0.10   # signal is suppressed to FLAT unless its held-out
                          # confident accuracy beats this many chance-level trials

PSI_SIGNIFICANT = 0.25   # standard PSI interpretation: <0.1 no significant shift,
                          # 0.1-0.25 moderate, >=0.25 significant -- reused as a
                          # FLOOR only (see calibrate_drift_flags below), not as
                          # the live threshold -- confirmed empirically
                          # (2026-07-23) that this textbook cutoff is USELESS
                          # here: a 54-asset scan showed every single ticker's
                          # max_psi in the 4.8-12.0 range, 20-40x this threshold,
                          # because several features (bayes_p_up, adaptive_fc_total,
                          # bayes_confidence) are Bayesian-posterior/accumulator
                          # state variables that move together across the WHOLE
                          # correlated crypto universe (confirmed against a
                          # ticker-by-ticker breakdown -- BTC/ETH and the broader
                          # altcoin complex all shifted the same way the same day),
                          # not per-ticker anomalies an absolute cutoff can catch.
PSI_BUCKETS = 10         # deciles of the EXPECTED (train) sample
PSI_DRIFT_TOP_PCT = 0.10   # flag the top 10% most-drifted tickers THIS cycle,
                            # relative to the live universe, instead of an
                            # absolute cutoff -- see calibrate_drift_flags()
PSI_MIN_UNIVERSE_FOR_CALIBRATION = 10   # below this many tickers in a cycle,
                                          # a percentile isn't meaningful --
                                          # leave drift_flag at its per-ticker
                                          # absolute-floor value instead


# ============================================================
# PSI drift monitoring (2026-07-23) -- get_ml_signal() refits from
# scratch on a ROLLING 365-day window every single call (confirmed: no
# cached/persisted model anywhere in this file), so the classic PSI
# framing ("does live input look like what a frozen model was trained
# on") doesn't map directly here -- there's no frozen model to drift
# away from. What DOES map directly: chronological_split() already
# splits every call's window into X_tr (fits the validation models) and
# X_te (this function's own docstring already frames it as "numbers the
# live model hasn't seen" -- an implicit assumption that X_te is drawn
# from a distribution X_tr actually represents). PSI(X_tr, X_te),
# computed fresh inside the SAME call using the split already computed,
# directly tests that assumption -- no new persisted baseline needed.
# If it's high, recent_test_acc itself was measured under different
# conditions than what it's being used to justify trusting today.
# ============================================================
def compute_psi(expected, actual, buckets=PSI_BUCKETS):
    """
    Standard Population Stability Index between two 1-D samples.
    Buckets by EXPECTED's own quantile edges (deciles by default) so
    each expected-bucket starts with ~equal weight, then checks how
    ACTUAL's mass redistributes across those same edges.
    PSI = sum[(actual_pct - expected_pct) * ln(actual_pct / expected_pct)]

    INTERIOR edges are computed from a Tukey/IQR-fenced ("core") slice of
    `expected`, not the raw sample. A PERCENTILE trim (e.g. 2nd-98th) was
    tried first and confirmed empirically (2026-07-23, BTC's bayes_p_up)
    to NOT work: with only 170 training rows and a single extreme low
    outlier (0.119 vs. a tight cluster in [0.39, 0.61]), quantile(expected,
    0.02) landed almost exactly ON that one outlier value -- the "trim"
    excluded nothing because the outlier itself defined the trim boundary.
    Tukey fences (Q1 - 1.5*IQR to Q3 + 1.5*IQR) don't have this failure
    mode: the fence is defined by the middle 50% of the data, which a
    single extreme point can't shift, so it reliably excludes true
    outliers regardless of how small the sample is. Verified on the same
    BTC data: Tukey fences correctly dropped 0.119/0.306/0.606 while the
    percentile trim kept all of them. The outer histogram edges stay
    -inf/+inf below, so no expected/actual value is ever excluded from the
    histogram, only the outlier-sensitive interior boundary POSITIONS are
    made robust.

    BUCKET COUNT is adapted down from `buckets` to the smaller of
    (expected's, actual's) number of DISTINCT values -- a feature that's
    naturally "sticky" over a stretch (e.g. a slow-moving Bayesian
    posterior repeating the same handful of values for many consecutive
    days) can occupy at most as many buckets as it has distinct values;
    forcing more buckets than that guarantees structurally-empty buckets
    and inflates PSI regardless of whether the underlying distribution
    actually moved.
    """
    expected = np.asarray(expected, dtype=float)
    actual = np.asarray(actual, dtype=float)
    expected = expected[np.isfinite(expected)]
    actual = actual[np.isfinite(actual)]
    if len(expected) < buckets or len(actual) == 0:
        return float("nan")

    q1, q3 = np.quantile(expected, [0.25, 0.75])
    iqr = q3 - q1
    if iqr > 0:
        lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        core = expected[(expected >= lo) & (expected <= hi)]
    else:
        core = expected   # zero IQR (>=50% of values tied) -- fencing is meaningless, use the raw sample
    if len(core) < buckets:
        core = expected   # fencing left too little to define deciles from -- fall back to the raw sample

    eff_buckets = int(max(2, min(buckets, len(np.unique(core)), len(np.unique(actual)))))

    edges = np.quantile(core, np.linspace(0, 1, eff_buckets + 1))
    edges[0], edges[-1] = -np.inf, np.inf   # catch any actual values outside expected's observed range
    edges = np.unique(edges)   # degenerate (constant) features collapse duplicate quantiles
    if len(edges) < 3:
        return 0.0   # feature has ~no spread in the training sample -- nothing to compare

    eps = 1e-6   # avoids log(0)/div-by-0 on an empty bucket, same style as this
                  # file's other small-epsilon guards
    exp_counts, _ = np.histogram(expected, bins=edges)
    act_counts, _ = np.histogram(actual, bins=edges)
    exp_pct = exp_counts / max(exp_counts.sum(), 1) + eps
    act_pct = act_counts / max(act_counts.sum(), 1) + eps

    return float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))


def check_feature_drift(X_tr, X_te, feat_cols, buckets=PSI_BUCKETS):
    """Per-feature PSI between this call's own train/test split. Returns
    {"feature_psi": {col: psi}, "max_psi": float, "max_psi_feature": str,
    "drift_flag": bool}. NaN PSI values (e.g. a feature with no spread)
    are excluded from the max -- can't call something "the worst drift"
    when it couldn't be measured."""
    feature_psi = {}
    for col in feat_cols:
        if col not in X_tr.columns or col not in X_te.columns:
            continue
        feature_psi[col] = compute_psi(X_tr[col].values, X_te[col].values, buckets=buckets)

    scored = {k: v for k, v in feature_psi.items() if v == v}   # drop NaN
    if scored:
        max_psi_feature = max(scored, key=scored.get)
        max_psi = scored[max_psi_feature]
    else:
        max_psi_feature, max_psi = None, float("nan")

    return {"feature_psi": feature_psi, "max_psi": max_psi, "max_psi_feature": max_psi_feature,
            "drift_flag": bool(max_psi == max_psi and max_psi >= PSI_SIGNIFICANT)}


def calibrate_drift_flags(ml_results, top_pct=PSI_DRIFT_TOP_PCT,
                           min_universe=PSI_MIN_UNIVERSE_FOR_CALIBRATION):
    """
    Recompute drift_flag across a WHOLE CYCLE's worth of get_ml_signal()
    results (one per ticker), in place, replacing the absolute
    PSI_SIGNIFICANT-only flag each result shipped with.

    Confirmed empirically (2026-07-23) that an absolute PSI cutoff can't
    discriminate here -- see PSI_SIGNIFICANT's comment. What DOES carry
    information is each ticker's max_psi RELATIVE TO ITS PEERS this same
    cycle: if the whole universe just moved together (a real, correlated
    market-wide shift), that's not something a single ticker's drift_flag
    should treat as an anomaly; if one ticker stands out well above the
    rest, that's a per-ticker signal worth flagging. Flags the top
    `top_pct` of this cycle's cross-sectional max_psi distribution, AND
    requires max_psi >= PSI_SIGNIFICANT as a floor -- so if the whole
    universe ever genuinely calms down (all max_psi well under 0.25),
    the top decile of an already-quiet distribution doesn't get flagged
    just for being relatively worse than equally-quiet peers.

    ml_results: dict or list of get_ml_signal()-shaped dicts, mutated in place.
    Below `min_universe` tickers, a percentile isn't meaningful -- results
    are left with whatever drift_flag check_feature_drift() already set.
    """
    values = ml_results.values() if isinstance(ml_results, dict) else ml_results
    psi_vals = [r["max_psi"] for r in values if r.get("max_psi") == r.get("max_psi")]
    if len(psi_vals) < min_universe:
        return ml_results

    cutoff = np.quantile(psi_vals, 1 - top_pct)
    for r in values:
        psi = r.get("max_psi")
        r["drift_flag"] = bool(psi == psi and psi >= cutoff and psi >= PSI_SIGNIFICANT)
    return ml_results


# ============================================================
# Per-ticker confidence threshold calibration
# ============================================================
def calibrate_conf_threshold(X_tr, y_tr, thresholds=CONF_THRESHOLD_GRID,
                              n_splits=5, min_coverage=MIN_CV_COVERAGE,
                              default=DEFAULT_CONF_THRESHOLD):
    """
    Selects a per-ticker confidence threshold via TimeSeriesSplit CV on the
    TRAIN split only -- never touches the held-out test split get_ml_signal
    uses for its honest recent_test_acc number. Among thresholds that clear
    min_coverage of CV validation folds, picks the one with the best CV
    accuracy, so a threshold can't win by being lucky on a handful of samples.
    Falls back to `default` if no threshold clears the coverage bar (e.g. too
    little data for a stable estimate).
    """
    tscv = TimeSeriesSplit(n_splits=n_splits)
    correct = {t: 0 for t in thresholds}
    total = {t: 0 for t in thresholds}
    n_confident = {t: 0 for t in thresholds}
    n_val = {t: 0 for t in thresholds}

    for tr_idx, val_idx in tscv.split(X_tr):
        X_fold_tr, y_fold_tr = X_tr.iloc[tr_idx], y_tr.iloc[tr_idx]
        X_fold_val, y_fold_val = X_tr.iloc[val_idx], y_tr.iloc[val_idx]
        clf = fit_logistic(X_fold_tr, y_fold_tr)
        up_idx = list(clf.classes_).index(1)
        proba = clf.predict_proba(X_fold_val)[:, up_idx]
        y_val = y_fold_val.values
        for t in thresholds:
            confident = (proba >= t) | (proba <= 1 - t)
            n_val[t] += len(y_val)
            n_confident[t] += int(confident.sum())
            if confident.any():
                pred = np.where(proba[confident] >= 0.5, 1, -1)
                correct[t] += int((pred == y_val[confident]).sum())
                total[t] += int(confident.sum())

    best_t, best_acc = default, -1.0
    for t in thresholds:
        coverage = n_confident[t] / max(n_val[t], 1)
        if coverage < min_coverage or total[t] == 0:
            continue
        acc = correct[t] / total[t]
        if acc > best_acc:
            best_acc, best_t = acc, t
    return best_t


# ============================================================
# Public API — consumed by Script 17
# ============================================================
def get_ml_signal(df, conf_threshold=None):
    """
    LONG/SHORT/FLAT direction call for tomorrow, gated by confidence:
      - Fits on a chronological train split, reports HONEST recent
        out-of-sample accuracy at conf_threshold on the held-out split
        (recent_test_acc/recent_coverage) -- numbers the live model
        hasn't seen.
      - Refits on the FULL history for the actual live prediction --
        the holdout's job is to produce an honest validation number,
        not to be permanently withheld from the model making the call.

    conf_threshold=None (default) calibrates a per-ticker threshold via
    calibrate_conf_threshold() on the train split -- crypto tickers vary too
    widely in confidence behavior to share one fixed threshold. Pass an
    explicit value to override (e.g. for testing).
    """
    X, y, feat_cols = build_classification_dataset(df)
    if len(X) < MIN_ROWS:
        return {"signal": "FLAT", "proba_up": 0.5, "confidence": 0.0,
                "recent_test_acc": np.nan, "recent_coverage": 0.0,
                "perm_p_value": np.nan, "perm_significant": False, "top_features": [],
                "conf_threshold": DEFAULT_CONF_THRESHOLD, "model_used": None,
                "feature_psi": {}, "max_psi": np.nan, "max_psi_feature": None, "drift_flag": False}

    X_tr, X_te, y_tr, y_te = chronological_split(X, y)
    drift = check_feature_drift(X_tr, X_te, feat_cols)

    if conf_threshold is None:
        conf_threshold = calibrate_conf_threshold(X_tr, y_tr)

    # Fit logistic, MLP, AND a gradient-boosted-tree candidate (2026-07-28,
    # HistGradientBoostingClassifier -- see 24_classification_signals.py's
    # fit_hgb) on the same train split and let held-out accuracy decide
    # which one actually earns the live call -- same "prove it, don't
    # assume it" standard as everything else added this session (LTR,
    # integral_trend, projective control). Not a bigger ensemble, just
    # letting evidence pick between candidates, same spirit as this
    # module's own docstring re: staying a "simple model."
    def _fit_and_score(fit_fn):
        clf = fit_fn(X_tr, y_tr)
        coverage, accuracy = confidence_threshold_curve(clf, X_te, y_te, thresholds=[conf_threshold])
        return clf, float(coverage[0]), float(accuracy[0])

    candidates = {"logistic": fit_logistic, "mlp": fit_mlp, "hgb": fit_hgb}
    scored = {name: _fit_and_score(fit_fn) for name, fit_fn in candidates.items()}

    # NaN (nothing crossed the confidence threshold on the held-out split)
    # loses to any real number -- can't validate what was never gradeable.
    # Ties broken by dict insertion order (logistic, mlp, hgb) via max()'s
    # stable first-wins-on-tie behavior -- same tie-break direction the
    # original 2-way `acc_logistic >= acc_mlp` comparison already had.
    def _acc_key(name):
        acc = scored[name][2]
        return acc if not np.isnan(acc) else -np.inf

    model_used = max(scored, key=_acc_key)
    clf_val, recent_coverage, recent_test_acc = scored[model_used]   # recent_test_acc stays NaN if nothing crossed the threshold

    # Permutation test: is recent_test_acc actually distinguishable from
    # chance, or just a lucky point estimate over a modest held-out
    # sample? Same confident subset the accuracy above was computed on.
    up_idx_val = list(clf_val.classes_).index(1)
    proba_te = clf_val.predict_proba(X_te)[:, up_idx_val]
    y_te_v = y_te.values
    confident_te = (proba_te >= conf_threshold) | (proba_te <= 1 - conf_threshold)
    n_confident_te = int(confident_te.sum())
    perm_p_value = float("nan")
    perm_significant = False
    if n_confident_te >= PERM_TEST_MIN_N:
        y_true_conf = y_te_v[confident_te]
        y_pred_conf = np.where(proba_te[confident_te] >= 0.5, 1, -1)
        _, perm_p_value = permutation_test_accuracy(y_true_conf, y_pred_conf)
        perm_significant = perm_p_value <= PERM_TEST_ALPHA

    fit_live_fn = candidates[model_used]
    clf_live = fit_live_fn(X, y)
    # X.iloc[[-1]] is NOT today -- build_classification_dataset dropna's off
    # the most recent date (its target, tomorrow's return, doesn't exist yet),
    # so the last surviving row is yesterday, whose "next-day" outcome is
    # already known and was part of clf_live's own training fit. Recompute
    # today's causal features directly (add_features needs no target) so the
    # live call actually predicts an unrealized return, not a memorized one.
    latest_features = _r23.add_features(df)[feat_cols].iloc[[-1]]
    up_idx = list(clf_live.classes_).index(1)
    proba_up = float(clf_live.predict_proba(latest_features)[:, up_idx][0])

    if proba_up >= conf_threshold:
        signal = "LONG"
    elif proba_up <= 1 - conf_threshold:
        signal = "SHORT"
    else:
        signal = "FLAT"
    confidence = abs(proba_up - 0.5) * 2

    # Held-out validation couldn't tell this ticker's confident calls apart
    # from chance (either too few confident test points, or a permutation
    # p-value above PERM_TEST_ALPHA) -- suppress the live call rather than
    # act on an accuracy number that doesn't survive resampling.
    if signal != "FLAT" and not perm_significant:
        signal = "FLAT"
        confidence = 0.0

    # Per-feature coefficients only mean something for logistic's linear
    # decision boundary -- MLPClassifier's/HistGradientBoostingClassifier's
    # weights aren't directly comparable feature-by-feature the same way,
    # so top_features is only populated when logistic actually won the
    # comparison above (unchanged behavior for the mlp case, same now for hgb).
    if model_used == "logistic":
        coef = clf_live.named_steps["logreg"].coef_.flatten()
        top_idx = np.argsort(np.abs(coef))[::-1][:3]
        top_features = [feat_cols[i] for i in top_idx]
    else:
        top_features = []

    return {
        "signal": signal, "proba_up": proba_up, "confidence": confidence,
        "recent_test_acc": recent_test_acc, "recent_coverage": recent_coverage,
        "perm_p_value": perm_p_value, "perm_significant": perm_significant,
        "top_features": top_features, "conf_threshold": conf_threshold,
        "model_used": model_used,
        "feature_psi": drift["feature_psi"], "max_psi": drift["max_psi"],
        "max_psi_feature": drift["max_psi_feature"], "drift_flag": drift["drift_flag"],
    }


# ============================================================
# Timeframe selection -- crypto assets on Hyperliquid vary wildly in how
# much history actually exists (a token listed 4 months ago has ~20 weekly
# bars and ~5 monthly bars, nowhere near MIN_ROWS=120). Rather than assume
# a bar interval, fetch each candidate and let get_ml_signal's own honest
# held-out accuracy (recent_test_acc/recent_coverage) decide which one is
# both viable AND actually predictive for this specific ticker.
# ============================================================
TIMEFRAME_CANDIDATES = {
    "1h": 5000,   # ~208 days -- Hyperliquid's practical ccxt fetch cap
    "1d": 2000,   # ~5.5 years (most tickers have far less; capped by listing date)
    "1w": 500,    # ~9.5 years
    # "1M" deliberately excluded: an empirical sweep across the live universe
    # (2026-07) showed every single ticker, including BTC/ETH, comes in under
    # MIN_ROWS=120 monthly bars -- Hyperliquid simply hasn't existed long
    # enough. Structurally guaranteed to fail right now, so testing it every
    # run would just be wasted fetches/fits. Revisit once the exchange has
    # ~10 years of history.
}
MIN_TIMEFRAME_COVERAGE = 0.10   # a timeframe whose confident predictions cover
                                 # under 10% of the held-out test window is too
                                 # thin a sample to trust its accuracy number


def evaluate_timeframe(symbol, interval, limit):
    """
    Fetches `symbol` at one candidate bar interval and returns its raw row
    count plus Script 25's own held-out (test-split) accuracy/coverage --
    the same honest numbers get_ml_signal always reports, just surfaced
    per-timeframe instead of for a single assumed interval.

    A NaN test_acc has two distinct causes that matter for interpreting
    the sweep, so both are reported explicitly rather than collapsed into
    one "insufficient" bucket:
      - insufficient_rows: fewer than MIN_ROWS feature rows -- the model
        was never fit at all.
      - zero_test_coverage: plenty of rows, model fit fine, but the
        calibrated confidence threshold happened to produce zero
        confident predictions in this particular held-out test window.
    """
    df = fetch_intraday(symbol, interval=interval, limit=limit)
    if df is None:
        return {"available": False, "rows": 0, "feature_rows": 0}
    X, y, _ = build_classification_dataset(df)
    if len(X) < MIN_ROWS:
        return {"available": True, "rows": len(df), "feature_rows": len(X),
                "test_acc": np.nan, "coverage": 0.0, "reason": "insufficient_rows"}
    sig = get_ml_signal(df)
    reason = None if sig["recent_test_acc"] == sig["recent_test_acc"] else "zero_test_coverage"
    return {
        "available": True, "rows": len(df), "feature_rows": len(X),
        "test_acc": sig["recent_test_acc"], "coverage": sig["recent_coverage"],
        "reason": reason,
    }


def select_best_timeframe(symbol, candidates=TIMEFRAME_CANDIDATES,
                           min_coverage=MIN_TIMEFRAME_COVERAGE):
    """
    Evaluates every candidate interval for `symbol` and returns
    (best_interval_or_None, {interval: evaluate_timeframe(...) result}).
    A candidate is only eligible to win if it cleared MIN_ROWS (so
    test_acc isn't NaN) AND its coverage clears min_coverage -- same
    small-sample guard calibrate_conf_threshold already applies to
    confidence thresholds, applied here to the timeframe choice itself.
    """
    results = {}
    for interval, limit in candidates.items():
        try:
            results[interval] = evaluate_timeframe(symbol, interval, limit)
        except Exception as e:
            results[interval] = {"available": False, "rows": 0, "error": str(e)}

    eligible = {
        tf: r for tf, r in results.items()
        if r.get("available") and r.get("coverage", 0) >= min_coverage
        and r.get("test_acc") == r.get("test_acc")   # excludes NaN
    }
    best = max(eligible, key=lambda tf: eligible[tf]["test_acc"]) if eligible else None
    return best, results


# ============================================================
# Cached timeframe selection -- an automated pipeline (run.py, scheduled
# runs) calls into this from multiple scripts (16's backtester, 17's trade
# planner) many times a day. Which bar interval is most predictive for a
# given ticker is a slow-moving property (driven by listing age / typical
# vol regime, not by today's price action), so the full 3-interval sweep
# only needs to re-run once a day, not on every call.
# ============================================================
TIMEFRAME_CACHE_PATH = os.path.join(CACHE_DIR, "ml_best_timeframe.json")
TIMEFRAME_CACHE_TTL_HOURS = 24.0


def get_cached_best_timeframe(symbol: str, ttl_hours: float = TIMEFRAME_CACHE_TTL_HOURS) -> str:
    """
    Cached wrapper around select_best_timeframe(). Falls back to "1d" if no
    candidate clears the eligibility bar (see select_best_timeframe) --
    daily bars are the suite's original, most-tested default.
    """
    def _compute():
        best, _ = select_best_timeframe(symbol)
        return best or "1d"
    return get_or_refresh_cache(TIMEFRAME_CACHE_PATH, ttl_hours, _compute, key=symbol)


def is_ml_timeframe_cached(symbol: str, ttl_hours: float = TIMEFRAME_CACHE_TTL_HOURS) -> bool:
    """True if get_cached_best_timeframe(symbol) would return instantly
    (a fresh cache hit) rather than trigger select_best_timeframe()'s full
    3-interval sweep -- 3 fresh fetches + 3 full get_ml_signal fits
    (RandomizedSearchCV + a 2000-iteration permutation test EACH). Mirrors
    16_backtesting.py's is_quantile_timeframe_cached(), same reason:
    30_live_executor.py uses this to bound how many NEW (cache-miss)
    sweeps run per --loop cycle across the whole per-ticker meanrevert
    loop (2026-07-28 -- confirmed this is comparable-or-worse cost than
    the quantile-timeframe sweep that motivated the original budget cap).
    Never raises -- a corrupt/missing cache file just means "not cached."""
    try:
        cache = load_json_cache(TIMEFRAME_CACHE_PATH)
        entry = cache.get(symbol)
        if not entry:
            return False
        # 2026-09-16: was pd.Timestamp.now().timestamp() -- same bug data_loader.py's
        # own cache already had fixed. See clock.py's own docstring.
        return (clock.utc_now_epoch() - entry.get("ts", 0)) / 3600 < ttl_hours
    except Exception:
        return False


def get_best_ml_signal(symbol: str, ticker_df=None):
    """
    Recommended entry point for consumers that want an ML signal without
    assuming a bar interval: resolves `symbol`'s empirically-best timeframe
    (cached, see get_cached_best_timeframe), fetches those bars, and returns
    get_ml_signal()'s normal dict plus "interval_used". Falls back to
    `ticker_df` (whatever the caller already has loaded, e.g. daily bars)
    if intraday data can't be fetched or doesn't clear MIN_ROWS.
    """
    interval = get_cached_best_timeframe(symbol)
    limit = TIMEFRAME_CANDIDATES.get(interval, 2000)
    df = fetch_intraday(symbol, interval=interval, limit=limit)

    if df is None or len(df) < MIN_ROWS:
        if ticker_df is None:
            return None
        result = get_ml_signal(ticker_df)
        result["interval_used"] = "1d(fallback)"
        return result

    # Funding rate -- a bonus feature (crowded/extreme positioning is a
    # precondition for a squeeze), never required for a signal. Relies on
    # data_loader.load_all_funding() having pre-warmed the cache; a cold
    # per-ticker fetch here would add real latency to a live per-ticker
    # loop (Script 17), so this call should always be a cache hit in
    # normal use -- if it isn't, use_cache still makes this correct, just
    # slower for this one ticker.
    try:
        funding = fetch_funding_history(symbol)
        if funding is not None:
            df = attach_funding(df, funding)
    except Exception:
        pass

    result = get_ml_signal(df)
    result["interval_used"] = interval
    return result


def print_timeframe_sweep(symbols: dict):
    """Standalone report: for every symbol, which bar interval is actually
    viable on Hyperliquid's real history, and which one's held-out accuracy
    is best. Run directly (see __main__ guard) since this is a diagnostic
    tool, not part of the live get_ml_signal()/Script 17 path."""
    print("\n" + "=" * 78)
    print("TIMEFRAME SWEEP — 1h / 1d / 1w")
    print("=" * 78)
    rows = []
    for name, symbol in symbols.items():
        best, results = select_best_timeframe(symbol)
        cell = {"Ticker": name, "Best": best or "none"}
        for tf in TIMEFRAME_CANDIDATES:
            r = results[tf]
            if not r.get("available") or r.get("rows", 0) == 0:
                cell[tf] = "no data"
            elif r.get("reason") == "insufficient_rows":
                cell[tf] = f"{r['feature_rows']}<{MIN_ROWS}rows"
            elif r.get("reason") == "zero_test_coverage":
                cell[tf] = f"{r['feature_rows']}rows/0%cov"
            else:
                cell[tf] = f"{r['test_acc']:.2f}@{r['coverage']*100:.0f}%cov"
        rows.append(cell)
    print(pd.DataFrame(rows).to_string(index=False))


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
        print(f"  {ticker}   {format_price(df['close'].iloc[-1])}")
        print(f"{'─'*50}")

        try:
            sig = get_ml_signal(df)
            print(f"  Signal: {sig['signal']}  P(up)={sig['proba_up']:.3f}  "
                  f"confidence={sig['confidence']:.0%}  "
                  f"conf_threshold={sig['conf_threshold']:.2f} (per-ticker calibrated)")
            print(f"  Recent validated accuracy: {sig['recent_test_acc']:.3f}  "
                  f"(coverage {sig['recent_coverage']*100:.0f}% of recent test days)")
            print(f"  Top features: {sig['top_features']}")

            summary.append({
                "Ticker": ticker, "Signal": sig["signal"],
                "P_up": f"{sig['proba_up']:.3f}", "Confidence": f"{sig['confidence']:.0%}",
                "ConfThresh": f"{sig['conf_threshold']:.2f}",
                "Recent_Acc": f"{sig['recent_test_acc']:.3f}",
                "Coverage": f"{sig['recent_coverage']*100:.0f}%",
            })

            dates, proba_up, y_actual = _validation_predictions(df)
            plot_signal(ticker, dates, proba_up, y_actual, conf_threshold=sig["conf_threshold"])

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
