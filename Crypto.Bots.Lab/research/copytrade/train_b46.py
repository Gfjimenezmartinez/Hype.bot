"""Train and FREEZE the model b46_imitate_leaders trades (2026-11-28).

Same data, labels, model and threshold rule as imitate_study.py, but fit on the leaders'
WHOLE year of entries (the study's 70/30 split is what tested it). Output:
bots/b46_imitate_leaders/model.pkl = {model, feats, thr_long, thr_short, universe, ...}.
The model is frozen: a retrained model is a new bot, so b46's live record stays one rule.

Run:  python research/copytrade/train_b46.py
"""
import os
import pickle
import sys
from datetime import datetime

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import imitate_study as S  # noqa: E402

OUT = os.path.join(S.ROOT, "bots", "b46_imitate_leaders", "model.pkl")


def main():
    sel = pd.read_csv(os.path.join(S.ROOT, "research", "copytrade", "selected_2026-11-28.csv"))
    U = S.load_universe()
    N = []
    for bot, addr in zip(sel.bot, sel.leader):
        p = os.path.join(S.FILLS, f"{addr}.csv")
        if os.path.exists(p):
            _, n = S.episodes(pd.read_csv(p, low_memory=False))
            if not n.empty:
                n["bot"] = bot
                N.append(n)
    E = pd.concat(N, ignore_index=True)
    E = E[E.coin.isin(U)].copy()
    E["t"] = E.entry_time.dt.floor("h")
    E = E.drop_duplicates(["bot", "coin", "t", "side"])
    P = pd.DataFrame([(r.coin, r.t, 1 if r.side > 0 else 2) for r in E.itertuples(index=False) if r.t in U[r.coin].index],
                     columns=["coin", "t", "y"])
    rng = np.random.default_rng(S.SEED)
    t0, t1 = P.t.min(), P.t.max()
    near = {(c, t + pd.Timedelta(hours=k)) for c, t in zip(P.coin, P.t) for k in range(-S.QUIET_H, S.QUIET_H + 1)}
    neg, coins = [], list(U)
    while len(neg) < S.NEG_PER_POS * len(P):
        c = coins[rng.integers(len(coins))]
        idx = U[c].index[(U[c].index >= t0) & (U[c].index <= t1)]
        if len(idx):
            t = idx[rng.integers(len(idx))]
            if (c, t) not in near:
                neg.append((c, t, 0))
    D = pd.concat([P, pd.DataFrame(neg, columns=P.columns)], ignore_index=True)
    D = pd.concat([pd.concat([g.reset_index(drop=True), U[c].reindex(g.t)[S.FEATS].reset_index(drop=True)], axis=1)
                   for c, g in D.groupby("coin")], ignore_index=True).dropna(subset=S.FEATS)
    from sklearn.ensemble import HistGradientBoostingClassifier
    m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, l2_regularization=1.0,
                                       random_state=S.SEED)
    m.fit(D[S.FEATS], D.y)
    pr = m.predict_proba(D[S.FEATS])
    art = {"model": m, "feats": list(S.FEATS), "classes": [int(c) for c in m.classes_],
           "thr_long": float(np.quantile(pr[:, 1], 0.995)), "thr_short": float(np.quantile(pr[:, 2], 0.995)),
           "universe": sorted(U), "trained_at": datetime.now().isoformat(timespec="seconds"),
           "data": f"{len(P)} leader entries ({(P.y == 1).sum()} long), {len(neg)} no-entry hours, "
                   f"{t0:%Y-%m-%d} to {t1:%Y-%m-%d}"}
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "wb") as f:
        pickle.dump(art, f)
    print(f"wrote {OUT}: {art['data']}; thr_long {art['thr_long']:.3f} thr_short {art['thr_short']:.3f}; "
          f"{len(art['universe'])} coins")


if __name__ == "__main__":
    main()
