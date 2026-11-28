"""b46 (2026-11-28): live features == training features; the frozen model loads and decides."""
import importlib.util
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "research", "copytrade"))
from core import imitation  # noqa: E402


def _bars(n, seed):
    rng = np.random.default_rng(seed)
    c = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    idx = pd.date_range("2026-01-01", periods=n, freq="h")
    return pd.DataFrame({"o": c * (1 + rng.normal(0, 0.001, n)), "h": c * 1.004, "l": c * 0.996, "c": c,
                         "v": rng.uniform(1, 2, n)}, index=idx)


def test_live_row_equals_training_row_for_the_same_hour():
    import imitate_study as S
    coin, btc = _bars(500, 1), _bars(500, 2)
    x = S.coin_features(coin)
    bx = S.coin_features(btc)
    x["btc_r4"], x["btc_r24"], x["btc_vol168"] = bx["r4"], bx["r24"], bx["vol168"]
    T = coin.index[450]                          # decision during hour T: closed bars end at T-1h
    live = imitation.live_row(coin[coin.index < T], btc[btc.index < T])
    for k in imitation.FEATS:
        assert np.isclose(live[k], x.at[T, k]), k


def test_frozen_model_loads_and_decides():
    p = os.path.join(ROOT, "bots", "b46_imitate_leaders", "bot.py")
    spec = importlib.util.spec_from_file_location("b46", p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    art = m.model()
    assert set(art["feats"]) == set(imitation.FEATS) and len(art["universe"]) >= 40
    row = imitation.live_row(_bars(400, 3), _bars(400, 4))
    out = m.decide(art, {"ETH": row, "SOL": row})
    assert all(s in (1, -1) and 0 <= pr <= 1 for _, s, pr in out)
    assert m.stop_dist(0.001, m.CONFIG) == 0.05 and m.stop_dist(1.0, m.CONFIG) == 0.25
