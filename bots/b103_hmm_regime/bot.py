"""b103 -- b14's regime-switching allocation with a HIDDEN MARKOV MODEL instead of a Gaussian mixture
(twin of b14; port of the main bot's 15/56/57 regime scripts, 2026-11-29).

Everything is b14's own code (features, labelling of states by 20d return / 20d vol, posterior
>= 0.6, RISK-ON long BTC+ETH 60% each, RISK-OFF short 30% each, vol scaling, band, 20% disaster
stop), imported from its file. Only the regime model differs: a 3-state Gaussian HMM (hmmlearn,
full covariance) refit every day on the trailing 730 days. Unlike the mixture, the HMM models
regime PERSISTENCE (a transition matrix), which is what the main bot's 15_regime_detection was
written for; its 56/57 scripts compared HMM with KMeans per ticker.
Evidence: research/ports/hmm_vs_gmm_replay.py. Compare against b14.
"""
import importlib.util
import os

import numpy as np
import pandas as pd

_B14 = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "b14_regime_switching", "bot.py")
_spec = importlib.util.spec_from_file_location("b14_for_b103", _B14)
b14 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(b14)

CONFIG = dict(b14.CONFIG, model="hmm", hmm_iter=200)
build_features = b14.build_features


def regime(close, cfg):
    """(label, posterior, state table) for the last day from a Gaussian HMM on the trailing fit_days."""
    from hmmlearn.hmm import GaussianHMM
    f = build_features(close).iloc[-cfg["fit_days"]:]
    if len(f) < 200:
        return "NEUTRAL", 0.0, None
    X = ((f - f.mean()) / f.std().replace(0, 1)).values
    best = None
    for k in range(3):                                   # a few starts; keep the best likelihood
        m = GaussianHMM(cfg["n_states"], covariance_type="full", n_iter=cfg["hmm_iter"], random_state=cfg["seed"] + k)
        try:
            m.fit(X)
            ll = m.score(X)
        except Exception:
            continue
        if best is None or ll > best[0]:
            best = (ll, m)
    if best is None:
        return "NEUTRAL", 0.0, None
    m = best[1]
    lab = m.predict(X)
    stats = pd.DataFrame({"state": lab, "ret20": f["ret20"].values, "vol20": f["vol20"].values}).groupby("state").mean()
    stats["score"] = stats["ret20"] / stats["vol20"]
    order = stats["score"].sort_values().index.tolist()
    names = {order[0]: "RISK-OFF", order[-1]: "RISK-ON"}
    post = m.predict_proba(X)[-1]                       # filtered: nothing after the last day
    s = int(np.argmax(post))
    return names.get(s, "NEUTRAL"), float(post[s]), stats


b14.regime = regime                                      # b14's on_cycle (this private copy) uses the HMM


def on_cycle(ctx):
    b14.on_cycle(ctx)
