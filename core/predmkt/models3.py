"""Inputs for b128-b135 (concepts from Crypto.Quant.AI.Bot.Auto, read only).

  regime_prob     2-state Gaussian HMM on 1m returns (calm / volatile; scripts 15, 36, 56-57).
                  The terminal distribution is a MIXTURE: from each current state s (filtered
                  probability pi_s) the expected variance over the horizon follows the
                  transition matrix, v_s = sum_j e_s A^j sigma^2; P = sum_s pi_s P_normal(v_s).
  seasonal_mult   time-of-day / weekend volatility profile from 41 days of 1h bars (script 58's
                  hidden periodicity, done as a direct profile): variance over the contract's
                  window relative to the variance of the hours the live estimate came from.
  imbalance       order-book imbalance (bid - ask size within 10bp of the mid, Binance spot):
                  the main bot's orderbook_imbalance study as a 5-60 min direction signal.
  calibrated      Bayesian-style calibration (scripts 25, 31-32): logistic regression of the
                  settled outcome on logit(model fair) and logit(market mid), trained on our own
                  recorded snapshots, used only if it beats the market's own Brier score out of
                  sample.
"""
import glob
import math
import os
import time

import numpy as np

from core.predmkt import bgfit, feeds2, pricing

# ---------------------------------------------------------------------- regime (HMM)
_hmm = {}


def _hmm_fit(coin, ttl=900):
    hit = _hmm.get(coin)
    if hit and time.time() - hit[0] < ttl:
        return hit[1]
    out = None
    df = feeds2.klines(coin, "1m", 1000)
    if df is not None and len(df) > 500:
        r = 1000 * np.diff(np.log(df["c"].values.astype(float)))          # 0.1bp units
        try:
            from hmmlearn.hmm import GaussianHMM
            # default EM (means learned too): fixing the means at 0 made hmmlearn's variances
            # explode to ~3e7 (audit 2026-11-29). The fitted means are ~0 and are not used.
            hmm = GaussianHMM(n_components=2, covariance_type="diag", n_iter=100, random_state=7)
            hmm.fit(r.reshape(-1, 1))
            var = hmm.covars_.reshape(-1)
            post = hmm.predict_proba(r.reshape(-1, 1))[-1]
            base = float(r.var())
            sane = np.all(np.isfinite(var)) and np.all(var > base * 1e-3) and np.all(var < base * 1e3)
            if sane and hmm.monitor_.converged:
                out = {"var": var / 1e6 / 60.0, "A": hmm.transmat_, "pi": post}   # per-second variances
        except Exception:
            out = None
    _hmm[coin] = (time.time(), out)
    return out


def regime_prob(m, fv):
    fit = bgfit.cached(("hmm", m["coin"]), 900, lambda: _hmm_fit(m["coin"]))
    if fit is None:
        return None
    S, K, tau, tw = fv["S"], fv["K"], fv["tau"], m.get("twap_s", 0.0)
    steps = max(1, int(round(tau / 60)))
    A, var = fit["A"], fit["var"]
    # 2-state chain, closed form: the state distribution after j minutes from state s is
    # pi_inf + lam^j (e_s - pi_inf), lam = a00 + a11 - 1 (the second eigenvalue), so the summed
    # expected variance over n minutes is n pi_inf.var + lam (1 - lam^n) / (1 - lam) (e_s - pi_inf).var
    lam = float(A[0, 0] + A[1, 1] - 1.0)
    pi_inf = np.array([A[1, 0], A[0, 1]]) / max(1e-12, A[0, 1] + A[1, 0])
    geo = steps if abs(1 - lam) < 1e-12 else lam * (1 - lam ** steps) / (1 - lam)
    p_total = 0.0
    for s in (0, 1):
        acc = steps * float(pi_inf @ var) + geo * float((np.eye(2)[s] - pi_inf) @ var)
        s2 = max(acc, 1e-18) / steps
        p = pricing.prob_touch(S, K, s2, tau) if m["kind"] == "touch" else pricing.prob_above(S, K, s2, tau, tw)
        if p is None:
            return None
        p_total += float(fit["pi"][s]) * p
    return p_total


# ---------------------------------------------------------------------- seasonality
_season = {}


def _profile(coin, ttl=3600):
    hit = _season.get(coin)
    if hit and time.time() - hit[0] < ttl:
        return hit[1]
    out = None
    df = feeds2.klines(coin, "1h", 1000, ttl=1800)
    if df is not None and len(df) > 500:
        r2 = np.diff(np.log(df["c"].values.astype(float))) ** 2
        idx = df.index[1:]
        wkend = (idx.dayofweek >= 5).astype(int)
        base = r2.mean()
        prof = np.ones((2, 24))
        for w in (0, 1):
            for h in range(24):
                sel = r2[(idx.hour == h) & (wkend == w)]
                n = len(sel)
                raw = sel.mean() / base if n else 1.0
                prof[w, h] = (n * raw + 5 * 1.0) / (n + 5)                 # shrink thin buckets to 1
        out = prof
    _season[coin] = (time.time(), out)
    return out


def _avg_mult(prof, t0, t1):
    if t1 <= t0:
        return 1.0
    ts = np.arange(t0, t1, 300.0)                                          # 5-minute grid
    import datetime as dt
    vals = []
    for t in ts:
        d = dt.datetime.fromtimestamp(t, dt.timezone.utc)
        vals.append(prof[1 if d.weekday() >= 5 else 0, d.hour])
    return float(np.mean(vals)) if vals else 1.0


def seasonal_mult(coin, now, tau, est_window=2.5 * 3600):
    """Variance multiplier: profile over (now, now+tau) / profile over the hours the live
    estimate (core/predmkt/feeds.var_per_s: half 1h, half 4h) was measured on."""
    prof = _profile(coin)
    if prof is None:
        return None
    future = _avg_mult(prof, now, now + max(tau, 300))
    past = _avg_mult(prof, now - est_window, now)
    return future / past if past > 0 else None


# ---------------------------------------------------------------------- order-book imbalance
_ob = {}


def imbalance(coin, band_bp=10.0, ttl=2.0):
    hit = _ob.get(coin)
    if hit and time.time() - hit[0] < ttl:
        return hit[1]
    val = None
    d = feeds2._get(f"{feeds2.BN_FUT}/depth", {"symbol": f"{coin}USDT", "limit": 100})
    try:
        bids = [(float(p), float(q)) for p, q in d["bids"]]
        asks = [(float(p), float(q)) for p, q in d["asks"]]
        mid = (bids[0][0] + asks[0][0]) / 2
        lo, hi = mid * (1 - band_bp / 1e4), mid * (1 + band_bp / 1e4)
        b = sum(q for p, q in bids if p >= lo)
        a = sum(q for p, q in asks if p <= hi)
        val = (b - a) / (b + a) if b + a > 0 else None
    except (TypeError, KeyError, IndexError, ValueError):
        val = None
    _ob[coin] = (time.time(), val)
    return val


# ---------------------------------------------------------------------- calibration
_cal = {}


def _logit(p):
    p = min(1 - 1e-4, max(1e-4, p))
    return math.log(p / (1 - p))


def _train(venue, ttl=3600, min_markets=150):
    hit = _cal.get(venue)
    if hit and time.time() - hit[0] < ttl:
        return hit[1]
    status = {"active": False, "reason": "not enough data"}
    try:
        import pandas as pd
        from sklearn.linear_model import LogisticRegression
        from collectors.store import collect_root
        root = collect_root()
        snaps = [pd.read_csv(f) for f in sorted(glob.glob(os.path.join(root, "predmkt", "*.csv.gz")))]
        sets = [pd.read_csv(f) for f in sorted(glob.glob(os.path.join(root, "predmkt_settle", "*.csv.gz")))]
        if snaps and sets:
            s, r = pd.concat(snaps), pd.concat(sets).drop_duplicates(["venue", "market"])
            s, r = s[s.venue == venue].copy(), r[r.venue == venue].copy()
            s["market"], r["market"] = s["market"].astype(str), r["market"].astype(str)
            s = s.merge(r[["market", "yes_fraction"]], on="market")
            s = s[s.fair.notna() & (s.yes_ask - s.yes_bid <= 0.10) & (s.tau > 30)]
            s = s[s.yes_fraction.isin([0.0, 1.0])]
            s["slot"] = (s.ts // 300).astype(int)
            s = s.sort_values("ts").groupby(["market", "slot"]).tail(1)          # <= 1 row / market / 5 min
            mk = s.groupby("market").end.first().sort_values()
            if len(mk) >= min_markets:
                cut = mk.index[int(len(mk) * 0.8)]
                train_m = set(mk.index[:int(len(mk) * 0.8)])
                s["lf"] = s.fair.apply(_logit)
                s["lm"] = ((s.yes_bid + s.yes_ask) / 2).apply(_logit)
                tr, te = s[s.market.isin(train_m)], s[~s.market.isin(train_m)]
                clf = LogisticRegression(C=1.0).fit(tr[["lf", "lm"]].values, tr.yes_fraction.values)
                p = clf.predict_proba(te[["lf", "lm"]].values)[:, 1]
                mid = (te.yes_bid + te.yes_ask).values / 2
                brier_c = float(np.mean((p - te.yes_fraction.values) ** 2))
                brier_m = float(np.mean((mid - te.yes_fraction.values) ** 2))
                full = LogisticRegression(C=1.0).fit(s[["lf", "lm"]].values, s.yes_fraction.values)
                status = {"active": brier_c < brier_m, "brier_calib": round(brier_c, 4), "brier_market": round(brier_m, 4),
                          "markets": int(len(mk)), "coef": [round(float(x), 3) for x in full.coef_[0]],
                          "model": full, "reason": "" if brier_c < brier_m else "does not beat the market out of sample",
                          "test_from": str(cut)}
    except Exception as e:
        status = {"active": False, "reason": f"{type(e).__name__}: {e}"}
    _cal[venue] = (time.time(), status)
    return status


def calibrated(m, fv, snap):
    st = bgfit.cached(("calib", m["venue"]), 3600, lambda: _train(m["venue"], ttl=0)) or \
        {"active": False, "reason": "training in the background"}
    if not st.get("active"):
        return None, st
    y, n = snap["yes"], snap["no"]
    if y["bid"] is None or y["ask"] is None:
        return None, st
    mid = (y["bid"] + y["ask"]) / 2
    p = float(st["model"].predict_proba([[_logit(fv["fair"]), _logit(mid)]])[0, 1])
    return p, st
