"""A map of the firm: how many independent bets do the bots really make, and which markets
does each one make and lose money in? (2026-11-29). Read-only.

Inputs: every bot's replayed strategy returns (firm/alpha_book.replay_returns: shadow book, else
the main book cut at a halt), daily, Binance 2022-01 -> 2026-11; BTC daily returns.

1. Redundancy   BTC-hedged daily returns (r - beta r_BTC) of bots with >= 365 active days.
                Correlation matrix -> hierarchical clusters (average linkage, distance 1 - rho,
                cut at rho 0.5) and the effective number of independent bets
                N_eff = (sum lambda)^2 / sum lambda^2 of the correlation eigenvalues.
2. Regimes      BTC's trailing 30-day return (known at the start of each day) splits days into
                BEAR (< -10%), CHOP, BULL (> +10%); BTC's trailing 30-day realised vol splits them
                into CALM / WILD at its running median. Each bot's mean daily return (raw, not
                hedged -- what the firm would actually earn) per regime, annualised, with t.
3. The book     the alpha book's current weights applied to the same history: where it earns
                and where it bleeds.

    python research/firm_map/firm_map.py
"""
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
LAB = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, LAB)
from firm import alpha_book as AB  # noqa: E402

OUT = os.path.join(HERE, "out")
MIN_ACTIVE = 365


def regimes(btc_close):
    r = btc_close.pct_change()
    trail = btc_close.shift(1) / btc_close.shift(31) - 1
    vol = r.shift(1).rolling(30).std()
    med = vol.expanding(180).median()
    trend = np.where(trail < -0.10, "BEAR", np.where(trail > 0.10, "BULL", "CHOP"))
    return pd.DataFrame({"trend": trend, "vol": np.where(vol > med, "WILD", "CALM")}, index=btc_close.index)[med.notna()]


def main():
    os.makedirs(OUT, exist_ok=True)
    R = AB.replay_returns().sort_index()
    btc_c = pd.read_pickle(os.path.join(AB.BN_HIST, "BTC_1d.pkl"))["c"]
    btc_c.index = btc_c.index + pd.Timedelta("1D")            # stamped like the bot returns
    btc = btc_c.pct_change()
    R = R[R.index.isin(btc.index)]
    active = (R.fillna(0) != 0).sum()
    bots = [b for b in R.columns if active[b] >= MIN_ACTIVE]
    X = R[bots].fillna(0.0)
    b = btc.reindex(X.index).fillna(0.0)
    beta = pd.Series({c: np.polyfit(b.values, X[c].values, 1)[0] for c in bots})
    H = X - np.outer(b.values, beta.values)

    # 1. redundancy
    C = H.corr()
    lam = np.clip(np.linalg.eigvalsh(C.values), 0, None)
    n_eff = lam.sum() ** 2 / (lam ** 2).sum()
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import squareform
    Z = linkage(squareform(1 - C.values, checks=False), "average")
    cl = pd.Series(fcluster(Z, t=0.5, criterion="distance"), index=bots)
    ann = lambda s: 365 * s.mean()
    tstat = lambda s: s.mean() / (s.std(ddof=1) / np.sqrt(len(s))) if s.std() > 0 else np.nan
    print(f"{len(bots)} bots with >= {MIN_ACTIVE} active replay days; effective independent bets "
          f"N_eff = {n_eff:.1f}; clusters at rho >= 0.5: {cl.nunique()}")
    for k, g in cl.groupby(cl):
        if len(g) > 1:
            m = g.index.tolist()
            sub = C.loc[m, m].values
            print(f"  cluster {k}: {m}  mean pairwise rho {sub[np.triu_indices(len(m), 1)].mean():.2f}")
    pairs = [(C.iloc[i, j], bots[i], bots[j]) for i in range(len(bots)) for j in range(i + 1, len(bots))]
    pairs.sort(reverse=True)
    print("  most correlated pairs (hedged):", [(a, c, round(r, 2)) for r, a, c in pairs[:6]])
    print("  most NEGATIVELY correlated:", [(a, c, round(r, 2)) for r, a, c in sorted(pairs)[:4]])

    # 2. regimes
    G = regimes(btc_c).reindex(X.index).dropna()
    Xg = X.loc[G.index]
    rows = []
    for bot in bots:
        s = Xg[bot]
        row = {"bot": bot, "beta": round(beta[bot], 3), "all_%yr": round(100 * ann(s), 1),
               "hedged_%yr": round(100 * ann(H.loc[G.index, bot]), 1), "cluster": int(cl[bot])}
        for col, labs in (("trend", ("BEAR", "CHOP", "BULL")), ("vol", ("CALM", "WILD"))):
            for lab in labs:
                x = s[G[col] == lab]
                row[f"{lab}_%yr"] = round(100 * ann(x), 1)
                row[f"{lab}_t"] = round(float(tstat(x)), 2)
        rows.append(row)
    T = pd.DataFrame(rows).sort_values("hedged_%yr", ascending=False)
    days = {lab: int((G["trend"] == lab).sum()) for lab in ("BEAR", "CHOP", "BULL")}
    days.update({lab: int((G["vol"] == lab).sum()) for lab in ("CALM", "WILD")})
    print(f"\nRegime days: {days}")
    print(f"BTC itself, %/yr: " + ", ".join(f"{lab} {100 * ann(b.loc[G.index][G[c] == lab]):+.0f}"
                                         for c, labs in (("trend", ("BEAR", "CHOP", "BULL")), ("vol", ("CALM", "WILD"))) for lab in labs))
    pd.set_option("display.width", 260)
    pd.set_option("display.max_rows", 100)
    cols = ["bot", "cluster", "beta", "all_%yr", "hedged_%yr", "BEAR_%yr", "CHOP_%yr", "BULL_%yr", "CALM_%yr", "WILD_%yr",
            "BEAR_t", "CHOP_t", "BULL_t"]
    print(T[cols].to_string(index=False))
    T.to_csv(os.path.join(OUT, "firm_map_regimes.csv"), index=False)
    C.round(3).to_csv(os.path.join(OUT, "firm_map_corr_hedged.csv"))

    # 3. the alpha book on the same history
    st = json.load(open(os.path.join(AB.OUT, "state.json")))
    w = pd.Series(st["weights"], index=st["bots"])
    w = w[(w > 0) & w.index.isin(X.columns)]
    book = (X[w.index] * w).sum(axis=1).loc[G.index]
    hb = (H[w.index] * w).sum(axis=1).loc[G.index]
    print(f"\nAlpha book (current weights {dict(w.round(2))}), unhedged / hedged %/yr:")
    for c, labs in (("trend", ("BEAR", "CHOP", "BULL")), ("vol", ("CALM", "WILD"))):
        for lab in labs:
            m = G[c] == lab
            print(f"  {lab:5s} {100 * ann(book[m]):+6.1f} / {100 * ann(hb[m]):+6.1f}   t {tstat(book[m]):+.2f}   days {int(m.sum())}")
    print(f"  ALL   {100 * ann(book):+6.1f} / {100 * ann(hb):+6.1f}")


if __name__ == "__main__":
    main()
