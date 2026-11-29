"""Frozen ML models that a bot USES live (b50 gate, b51 sizing) -- unlike core/ml.py, which only
logs a shadow probability and never touches a trade.

A model is trained once on replayed signals (research/replay/train_frozen_ml.py) and saved as
bots/<bot>/model.pkl; it is never refit live (refitting = a new bot). Features are computed
exactly as in the replay that produced the training rows: Ctx.emit computes
features.generic(coin, side, px, stop, target, now, meta + control.evaluate(...)), and
features_for() repeats those steps BEFORE the bot decides, so the model sees the same inputs.
Venue-dependent features (log_day_vlm: Binance volume >> Hyperliquid; side_funding_apy:
Binance settles 8-hourly) were dropped at training, since the training replay ran on Binance.
"""
import os
import pickle

import numpy as np

from . import control, features


def load(bot_dir):
    with open(os.path.join(bot_dir, "model.pkl"), "rb") as f:
        return pickle.load(f)


def features_for(ctx, coin, side, px, stop, target, meta=None):
    m = dict(meta or {})
    m.update(control.evaluate(coin, side, ctx.now))
    return features.generic(coin, side, px, stop, target, ctx.now, m)


def _x(art, feats):
    return np.array([[feats.get(k, np.nan) for k in art["features"]]], dtype=float)


def proba(art, feats):
    """Win probability (classifier artefact)."""
    return float(art["model"].predict_proba(_x(art, feats))[0, 1])


def predicted_r(art, feats):
    """Predicted R (regression artefact)."""
    return float(art["model"].predict(_x(art, feats))[0])
