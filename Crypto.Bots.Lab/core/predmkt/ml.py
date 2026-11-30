"""Per-bot ML for the prediction-market bots, in SHADOW mode: it logs a win probability for
every new entry and never blocks, sizes or prices one. (core/ml.py does this for bots/.)

Why not core/ml.py: a binary's price already predicts its win rate (a 90c share wins ~90%
of the time), so a plain win/loss AUC would call every bot predictive with no edge at all.
Here the break-even price is a fixed OFFSET: P(win) = sigmoid(logit(break-even) + a + b.x),
and the model is judged only on what x adds beyond that.

  Data   signals.csv: one row per new position, with features taken when the order was
         DECIDED (the book snapshot the strategy saw), not when it filled. Adding to a
         position makes no new row. Label: the side paid out (more than half of $1 a share).
         It grades each leg's outcome, so for arbitrage bots it says nothing about the package.
         Trades from before this was added have no row (their logged fair/edge can be
         averaged over later fills) and are not used.
  Train  daily (UTC), from MIN_LABELED graded rows. Time-ordered 70/30 split; training rows
         that had not settled before the first test entry are dropped.
  Gate   SIGNAL only if, on the test rows, log loss beats the baseline (same offset with its
         own intercept) in a one-sided sign-flip test over expiry-HOUR totals, p < ALPHA, with
         at least MIN_TEST_HOURS hours: coins move together, so same-hour contracts are not
         independent. Otherwise FLAT. The probability is logged either way for later grading.
         Every bot is tested every day, so some SIGNALs will be luck.
"""
import csv
import json
import math
import os
import time

import numpy as np
import pandas as pd

from core.paths import atomic_write

MIN_LABELED, MIN_TEST_HOURS, FLIPS, ALPHA, L2 = 40, 12, 2000, 0.10, 2.0
RETRY_S = 3600                                              # after a failed retrain
SIGNAL_COLS = ["time", "market", "side", "venue", "coin", "kind", "how", "end", "breakeven",
               "ml_status", "ml_proba", "ml_trained", "features"]
SKIP_INFO = {"S", "K", "s2", "fair", "tau", "elapsed"}      # raw levels, or already a feature below


def _num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def logit(p):
    p = np.clip(p, 0.005, 0.995)
    return np.log(p / (1 - p))


def breakeven(m, px, how):
    """Win probability at which buying a share at px breaks even after the venue's fees."""
    fee = m.get("fee_rate", 0.0) * px * (1 - px) if how == "take" else 0.0
    return min(0.995, max(0.005, (px + fee) / (1 - m.get("settle_fee", 0.0))))


def features(m, snap, side, px, how, info, now):
    """Numbers known when the order is decided. Anything missing is left out."""
    info, be = info or {}, breakeven(m, px, how)
    tau = m["end"] - now
    f = {"side_yes": 1.0 if side == "yes" else 0.0, "log_tau": math.log(max(tau, 1.0)),
         "price_logit": float(logit(be))}
    if _num(info.get("fair")):
        f["model_gap"] = float(logit(info["fair"])) - f["price_logit"]
    if _num(info.get("elapsed")):
        f["elapsed"] = info["elapsed"]
    S, K, s2 = info.get("S"), info.get("K"), info.get("s2")
    if _num(s2) and s2 > 0:
        f["log_var"] = math.log(s2)
        if _num(S) and _num(K) and S > 0 and K > 0:
            z = math.log(S / K) / math.sqrt(s2 * max(tau, 1.0))
            f["z_side"] = max(-8.0, min(8.0, z if side == "yes" else -z))
    q = (snap or {}).get(side)
    if q and q["bid"] is not None and q["ask"] is not None:
        f["spread"] = q["ask"] - q["bid"]
        b, a = q.get("bid_sz") or 0.0, q.get("ask_sz") or 0.0
        if b + a > 0:
            f["size_imb"] = (b - a) / (b + a)
    f.update({f"m_{k}": float(v) for k, v in info.items() if k not in SKIP_INFO and _num(v)})
    return {k: round(v, 6) for k, v in f.items()}


def labelled(signals_path, trades_path):
    """Signals whose position has settled: time, exit, hour (expiry), be, y, proba + features."""
    if not (os.path.exists(signals_path) and os.path.exists(trades_path)):
        return pd.DataFrame()
    key = ["market", "time", "side"]
    sig = pd.read_csv(signals_path, dtype={"market": str}).drop_duplicates(key)
    tr = pd.read_csv(trades_path, dtype={"market": str}).rename(columns={"entry_time": "time"}).drop_duplicates(key)
    j = sig.merge(tr[key + ["exit_time", "payout", "shares"]], on=key)
    j = j.dropna(subset=["end", "breakeven", "features", "exit_time", "payout", "shares"])   # half-written row
    rows = [{"time": r.time, "exit": r.exit_time, "hour": int(r.end // 3600), "be": r.breakeven,
             "y": int(r.payout > 0.5 * r.shares), "proba": r.ml_proba, **json.loads(r.features)}
            for r in j.itertuples()]
    return pd.DataFrame(rows).sort_values("time").reset_index(drop=True) if rows else pd.DataFrame()


def _p(off, X, w):
    return 1 / (1 + np.exp(-np.clip(off + w[0] + X @ w[1:], -30, 30)))


def _fit(off, X, y):
    """Ridge logistic with a fixed offset; w[0] is the (almost unpenalised) intercept."""
    from scipy.optimize import minimize
    pen = np.r_[0.01, np.full(X.shape[1], L2)]
    A = np.c_[np.ones(len(y)), X]

    def loss(w):
        eta = off + A @ w
        return (np.sum(np.logaddexp(0, eta) - y * eta) + 0.5 * np.sum(pen * w * w),
                A.T @ (1 / (1 + np.exp(-np.clip(eta, -30, 30))) - y) + pen * w)
    return minimize(loss, np.zeros(A.shape[1]), jac=True, method="L-BFGS-B").x


def _prep(df, feats, ref):
    """Standardised X. Fill values, means and stds come from `ref` (training rows only)."""
    med = ref[feats].astype(float).median()
    R = ref[feats].astype(float).fillna(med)
    mu, sd = R.mean(), R.std(ddof=0)
    sd = sd.where(sd > 1e-9, 1.0)
    X = ((df[feats].astype(float).fillna(med) - mu) / sd).clip(-5, 5).values
    return X, {"med": med.tolist(), "mu": mu.tolist(), "sd": sd.tolist()}


def _ll(y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def _usable(df):
    meta = ("time", "exit", "hour", "be", "y", "proba")
    return [c for c in df.columns if c not in meta and df[c].notna().mean() >= 0.5 and df[c].nunique() > 1]


def _holdout(df, seed):
    """Out-of-sample test results, or None if there is too little data for the test."""
    cut = int(len(df) * 0.7)
    tr, test = df.iloc[:cut], df.iloc[cut:]
    tr = tr[tr["exit"] < test["time"].iloc[0]]
    hours = test["hour"].nunique()
    if len(tr) < 20 or tr["y"].nunique() < 2 or hours < MIN_TEST_HOURS:
        return None
    feats = _usable(tr)                       # chosen on training rows only
    if not feats:
        return None
    off, off_t = logit(tr["be"].values), logit(test["be"].values)
    Xtr, _ = _prep(tr, feats, tr)
    Xte, _ = _prep(test, feats, tr)
    y, yt = tr["y"].values, test["y"].values
    base = _p(off_t, np.zeros((len(yt), 0)), _fit(off, np.zeros((len(y), 0)), y))
    gain = _ll(yt, base) - _ll(yt, _p(off_t, Xte, _fit(off, Xtr, y)))
    d = pd.Series(gain).groupby(test["hour"].values).sum().values
    flips = np.random.default_rng(seed).choice([-1.0, 1.0], size=(FLIPS, len(d))) @ d
    p = float((np.sum(flips >= d.sum()) + 1) / (FLIPS + 1))
    return {"ll_gain": round(float(gain.mean()), 5), "p": round(p, 4), "test_hours": int(hours)}


def train(df, seed=0):
    """(model dict or None, report dict)."""
    n = len(df)
    rep = {"n_labeled": n, "status": "WAITING", "ll_gain": None, "p": None, "test_hours": None}
    if n < MIN_LABELED or df["y"].nunique() < 2:
        rep["note"] = f"needs {MIN_LABELED} graded entries with both outcomes"
        return None, rep
    res = _holdout(df, seed)
    rep["status"] = "FLAT"
    if res is None:
        rep["note"] = f"not tested yet: needs {MIN_TEST_HOURS} different expiry hours in the test set " \
                      "and enough settled training rows"
    else:
        rep.update(res)
        if res["ll_gain"] > 0 and res["p"] < ALPHA:
            rep["status"] = "SIGNAL"
    feats = _usable(df)
    if not feats:
        return None, rep
    X, prep = _prep(df, feats, df)
    w = _fit(logit(df["be"].values), X, df["y"].values)
    rep["win_rate"], rep["mean_breakeven"] = round(float(df["y"].mean()), 4), round(float(df["be"].mean()), 4)
    return {"features": feats, "w": w.tolist(), **prep}, rep


class PredML:
    """Attached to a BinaryBook as book.ml by run_predmkt.load_bots. An error here is
    recorded and printed, and never reaches the trading code. Retraining runs in the main
    thread while the venue threads predict, so (model, report) are swapped together."""

    def __init__(self, data_dir):
        self.dir = os.path.join(data_dir, "ml")
        os.makedirs(self.dir, exist_ok=True)
        self.signals_path = os.path.join(data_dir, "signals.csv")
        self.trades_path = os.path.join(data_dir, "trades.csv")
        self.path = os.path.join(self.dir, "report.json")
        self.state = (None, {"status": "WAITING", "n_labeled": 0})      # (model, report)
        self.last_error, self.retry_at = None, 0.0
        try:
            if os.path.exists(self.path):
                with open(self.path, encoding="utf-8") as f:
                    s = json.load(f)
                self.state = (s.get("model"), s["report"])
        except Exception as e:
            self._err("load", e)

    @property
    def report(self):
        return self.state[1]

    def _err(self, where, e):
        self.last_error = f"{where}: {type(e).__name__}: {e}"
        print(f"predmkt ML {os.path.basename(os.path.dirname(self.dir))} {self.last_error}", flush=True)

    def decide(self, m, snap, side, px, how, info, now):
        """What is known at the decision; kept on the order and logged if it fills."""
        try:
            return {"be": round(breakeven(m, px, how), 5), "x": features(m, snap, side, px, how, info, now)}
        except Exception as e:
            self._err("features", e)
            return None

    def predict(self, be, x, md=None):
        md = md or self.state[0]
        if not md:
            return None
        v = np.array([x.get(k, fill) for k, fill in zip(md["features"], md["med"])], dtype=float)
        v = np.clip((v - np.array(md["mu"])) / np.array(md["sd"]), -5, 5)
        return float(_p(logit(be), v[None, :], np.array(md["w"]))[0])

    def record(self, m, side, how, entry_time, d):
        """One signals.csv row for a newly opened position."""
        if not d:
            return
        try:
            model, report = self.state
            p = self.predict(d["be"], d["x"], model)
            new = not os.path.exists(self.signals_path)
            with open(self.signals_path, "a", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=SIGNAL_COLS)
                if new:
                    w.writeheader()
                w.writerow({"time": entry_time, "market": m["id"], "side": side, "venue": m["venue"],
                            "coin": m["coin"], "kind": m["kind"], "how": how, "end": m["end"], "breakeven": d["be"],
                            "ml_status": report["status"], "ml_proba": "" if p is None else round(p, 4),
                            "ml_trained": report.get("trained_at") or "", "features": json.dumps(d["x"])})
        except Exception as e:
            self._err("record", e)

    def maybe_retrain(self, now_iso):
        """Retrain once per UTC day. True if it tried (the runner does one bot per pass)."""
        if (self.report.get("trained_at") or "")[:10] == now_iso[:10] or time.time() < self.retry_at:
            return False
        try:
            df = labelled(self.signals_path, self.trades_path)
            model, rep = train(df) if len(df) else (None, {"n_labeled": 0, "status": "WAITING"})
        except Exception as e:
            self._err("retrain", e)            # the old model keeps running
            self.retry_at = time.time() + RETRY_S
            return True
        rep["trained_at"] = now_iso
        self.state = (model, rep)
        try:
            atomic_write(self.path, json.dumps({"report": rep, "model": model}, indent=1))
        except Exception as e:
            self._err("save", e)
        return True
