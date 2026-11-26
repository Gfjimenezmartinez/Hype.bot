"""Per-bot ML in SHADOW mode: it learns from the bot's own signals, logs a
win probability on every new one, and never blocks or sizes a trade.

  Data    data/signals.csv: every signal with its feature vector (features.py)
          and the trade ids it opened; the label is whether that trade (the
          shadow copy if there is one, else the main one) closed with net
          P&L > 0. Package bots (b6) are labelled by the whole package.
  Train   once a day, after >= MIN_LABELED graded signals. Time-ordered split
          (first 70% train, last 30% test -- no shuffling, no look-ahead),
          imputer + scaler + L2 logistic regression.
  Gate    status SIGNAL only if the held-out AUC beats a permutation test
          (p < 0.10, same alpha as the parent's 25_ml_forecast_signal) on at
          least MIN_TEST points; otherwise FLAT. Either way the model is
          refit on all labelled rows and its probability is logged, so live
          predictions can be graded later (scoreboard: ml_live_auc).
"""
import json
import os
import pickle

import numpy as np
import pandas as pd

MIN_LABELED, MIN_TEST, PERM_N, ALPHA = 40, 12, 500, 0.10


def labelled(signals_path, trade_paths):
    """DataFrame of signals that have an outcome: features + y + time."""
    if not os.path.exists(signals_path):
        return pd.DataFrame()
    sig = pd.read_csv(signals_path)
    if sig.empty:
        return sig
    trades = pd.concat([pd.read_csv(p) for p in trade_paths if os.path.exists(p)], ignore_index=True) \
        if any(os.path.exists(p) for p in trade_paths) else pd.DataFrame()
    if trades.empty:
        return pd.DataFrame()
    trades["group"] = trades["group"].fillna("").astype(str)
    by_id = trades.set_index("trade_id")
    group_net = trades[trades.group != ""].groupby("group")["net_pnl"].sum()
    rows = []
    for _, s in sig.iterrows():
        tid = s.get("shadow_trade_id") if isinstance(s.get("shadow_trade_id"), str) else s.get("main_trade_id")
        if not isinstance(tid, str) or tid not in by_id.index:
            continue
        t = by_id.loc[tid]
        if isinstance(t, pd.DataFrame):
            t = t.iloc[0]
        net = group_net.get(t["group"], t["net_pnl"]) if t["group"] else t["net_pnl"]
        feats = json.loads(s["features"])
        rows.append({"time": s["time"], "y": int(net > 0), "proba": s.get("ml_proba"), "model_time": s.get("ml_trained"), **feats})
    return pd.DataFrame(rows).sort_values("time").reset_index(drop=True) if rows else pd.DataFrame()


def _auc(y, p):
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, p)) if len(set(y)) == 2 else np.nan


def train(df, seed=0):
    """Returns (model or None, report dict)."""
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    n = len(df)
    report = {"n_labeled": n, "status": "WAITING", "auc_test": None, "perm_p": None, "features": []}
    if n < MIN_LABELED or df["y"].nunique() < 2:
        report["note"] = f"needs {MIN_LABELED} graded signals with both outcomes"
        return None, report
    feats = [c for c in df.columns if c not in ("time", "y", "proba", "model_time") and df[c].notna().mean() >= 0.5]
    X, y = df[feats].astype(float).values, df["y"].values
    make = lambda: make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(C=0.5, max_iter=500))
    cut = int(n * 0.7)
    status, auc, p = "FLAT", np.nan, np.nan
    if n - cut >= MIN_TEST and len(set(y[:cut])) == 2 and len(set(y[cut:])) == 2:
        m = make().fit(X[:cut], y[:cut])
        pt = m.predict_proba(X[cut:])[:, 1]
        auc = _auc(y[cut:], pt)
        rng = np.random.default_rng(seed)
        null = np.array([_auc(rng.permutation(y[cut:]), pt) for _ in range(PERM_N)])
        p = float((np.sum(null >= auc) + 1) / (PERM_N + 1))
        status = "SIGNAL" if (auc > 0.5 and p < ALPHA) else "FLAT"
    model = make().fit(X, y)
    report.update({"status": status, "auc_test": None if np.isnan(auc) else round(auc, 4),
                   "perm_p": None if np.isnan(p) else round(p, 4), "features": feats,
                   "win_rate": round(float(y.mean()), 4)})
    return model, report


class BotML:
    def __init__(self, data_dir, trade_paths):
        self.dir = os.path.join(data_dir, "ml")
        os.makedirs(self.dir, exist_ok=True)
        self.signals_path = os.path.join(data_dir, "signals.csv")
        self.trade_paths = trade_paths
        self.model_path, self.report_path = os.path.join(self.dir, "model.pkl"), os.path.join(self.dir, "report.json")
        self.model, self.report = None, {"status": "WAITING", "n_labeled": 0}
        if os.path.exists(self.model_path):
            with open(self.model_path, "rb") as f:
                self.model = pickle.load(f)
        if os.path.exists(self.report_path):
            with open(self.report_path, encoding="utf-8") as f:
                self.report = json.load(f)

    def retrain(self, now_iso):
        df = labelled(self.signals_path, self.trade_paths)
        model, report = train(df) if not df.empty else (None, {"n_labeled": 0, "status": "WAITING"})
        report["trained_at"] = now_iso
        self.model, self.report = model, report
        if model is not None:
            with open(self.model_path, "wb") as f:
                pickle.dump(model, f)
        with open(self.report_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=1)
        return report

    def predict(self, feats):
        """(proba or None, status, trained_at)."""
        if self.model is None:
            return None, self.report.get("status", "WAITING"), None
        x = np.array([[feats.get(k, np.nan) for k in self.report["features"]]], dtype=float)
        return float(self.model.predict_proba(x)[0, 1]), self.report["status"], self.report.get("trained_at")
