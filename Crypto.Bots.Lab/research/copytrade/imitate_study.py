"""Can a model learn WHEN the copy leaders open trades, and do its own trades make money?
(2026-11-28; user: "reproduce similar profitable trades"). Research only, read-only.

1. Trades    each leader's fill history (fetch_fills.py) -> position episodes per coin:
             entry time, side, VWAP entry, exit time, P&L net of fees, hold hours.
2. Features  for every coin-hour of the universe (the lab's 60 replay perps that have
             Binance USD-M 1h history), computed from CLOSED bars only: returns over
             1/4/24/72/168h, 24h and 7d vol, 24h move in vol units, RSI(14), position in
             the 7d range, volume vs its 7d average, BTC's 4h/24h return and 7d vol.
3. Labels    the hour a leader opened LONG / SHORT on that coin = 1 / 2; hours with no
             leader entry within +-6h = 0 (sampled 15:1).
4. Model     HistGradientBoosting, 3 classes, trained on the first 70% of time,
             tested on the last 30% (strict time split; nothing from the test period
             is seen in training).
5. Test      in the test period, every coin-hour where P(long) or P(short) is in the top
             of its training distribution becomes a trade: enter at the next bar's open,
             exit after H hours, 9 bp round-trip cost. Compared with (a) random entries
             on the same coins and hours and (b) the leaders' own test-period entries
             held for the same H. t-stats cluster trades by day.

Run:  python research/copytrade/imitate_study.py      -> research/copytrade/out/imitate_<date>.md
"""
import glob
import os
from datetime import datetime

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import sys  # noqa: E402
sys.path.insert(0, ROOT)
from core.imitation import FEATS, raw_features  # noqa: E402,F401
HOME = os.path.join(os.path.expanduser("~"), ".cryptobotslab")
FILLS = os.path.join(HOME, "copytrade", "fills")
BN = os.path.join(HOME, "replay_bn", "hist")
HL = os.path.join(HOME, "replay", "hist")
COST = 0.0009
NEG_PER_POS, QUIET_H, SEED = 15, 6, 0


# ---------------------------------------------------------------- 1. trades
PERP_DIRS = {"Open Long", "Open Short", "Close Long", "Close Short", "Long > Short", "Short > Long"}
ADD_RATIO = 1.5            # an hour in which |position| grows to >= 1.5x its start-of-hour size is an entry


def _events(fills):
    """One row per (coin, millisecond): pieces of one order fill in the same ms, in an order
    that `tid` does not give. The chain start is the piece whose startPosition is no other
    piece's end position; the event's net size moves the position from there."""
    f = fills[fills["dir"].isin(PERP_DIRS) & ~fills["coin"].astype(str).str.contains(r"^@|:", regex=True)].copy()
    if f.empty:
        return pd.DataFrame()
    for c in ("px", "sz", "startPosition", "closedPnl", "fee"):
        f[c] = pd.to_numeric(f[c], errors="coerce").fillna(0.0)
    f["d"] = np.where(f["side"] == "B", f["sz"], -f["sz"])
    f["ntl"] = f["sz"] * f["px"]
    rows = []
    for (coin, t), g in f.groupby(["coin", "time"], sort=True):
        ends = (g["startPosition"] + g["d"]).round(8).tolist()
        starts = g["startPosition"].round(8).tolist()
        cand = [s0 for s0 in starts if s0 not in ends] or [starts[0]]
        before = float(cand[0])
        rows.append((coin, t, before, before + g["d"].sum(), (g["closedPnl"] - g["fee"]).sum(),
                     (g["px"] * g["sz"]).sum() / g["sz"].sum()))
    return pd.DataFrame(rows, columns=["coin", "time", "before", "after", "pnl", "px"])


def episodes(fills):
    """(episodes, entries) from one account's fills (perps only).
    episodes: flat -> flat per coin (a flip closes one and opens the next); P&L = Hyperliquid's own
              closedPnl less fees over the episode. One already open when the history starts is
              kept with partial=True (its entry is unknown) and left out of the trade stats.
    entries:  every new position (kind=open) plus every coin-hour in which an existing position
              grew to >= ADD_RATIO x its size at the start of that hour (kind=add): the decisions a
              copy has to follow, including leaders that scale in and out and are rarely flat."""
    ev = _events(fills)
    if ev.empty:
        return pd.DataFrame(), pd.DataFrame()
    out, ent = [], []
    for coin, g in ev.groupby("coin"):
        tol = 1e-9 * max(1.0, g["before"].abs().max())
        ep = None
        first = g.iloc[0]
        if abs(first.before) > tol:                        # history starts mid-position
            ep = {"coin": coin, "side": int(np.sign(first.before)), "entry_time": first.time, "entry_px": np.nan,
                  "pnl": 0.0, "peak_ntl": abs(first.before) * first.px, "partial": True}
        g = g.assign(hour=pd.to_datetime(g["time"], unit="ms").dt.floor("h"))
        for hour, gh in g.groupby("hour"):
            start_pos = gh.iloc[0].before
            for r in gh.itertuples(index=False):
                if ep is not None:
                    ep["pnl"] += r.pnl
                    ep["peak_ntl"] = max(ep["peak_ntl"], abs(r.after) * r.px)
                    if abs(r.after) <= tol or np.sign(r.after) != ep["side"]:
                        ep.update(exit_time=r.time, exit_px=r.px)
                        out.append(ep)
                        ep = None
                        start_pos = 0.0                    # the hour's start for any new side is flat
                if ep is None and abs(r.after) > tol:
                    ep = {"coin": coin, "side": int(np.sign(r.after)), "entry_time": r.time, "entry_px": r.px,
                          "pnl": 0.0, "peak_ntl": abs(r.after) * r.px, "partial": False}
                    if not (abs(r.before) > tol and np.sign(r.before) == np.sign(r.after)):
                        ent.append((coin, r.time, ep["side"], "open"))
                    if abs(r.before) <= tol or np.sign(r.before) != np.sign(r.after):
                        start_pos = 0.0
            end_pos = gh.iloc[-1].after
            if (abs(start_pos) > tol and np.sign(end_pos) == np.sign(start_pos)
                    and abs(end_pos) >= ADD_RATIO * abs(start_pos)):
                ent.append((coin, int(gh.iloc[-1].time), int(np.sign(end_pos)), "add"))
    e = pd.DataFrame(out)
    if not e.empty:
        e["entry_time"] = pd.to_datetime(e["entry_time"], unit="ms")
        e["exit_time"] = pd.to_datetime(e["exit_time"], unit="ms")
        e["hold_h"] = (e.exit_time - e.entry_time).dt.total_seconds() / 3600
    n = pd.DataFrame(ent, columns=["coin", "time", "side", "kind"])
    n["entry_time"] = pd.to_datetime(n["time"], unit="ms")
    return e, n


# ---------------------------------------------------------------- 2. features
def _rsi(c, n=14):
    d = c.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))


def coin_features(df):
    """Feature row stamped at bar OPEN time t uses bars that closed at or before t
    (i.e. up to the bar that opened at t-1h): a trade entered during hour t sees only these.
    Same function as the live bot b46 (core/imitation.raw_features), shifted one bar."""
    x = raw_features(df).shift(1)           # stamp at the NEXT bar's open: only closed bars
    x["open"] = df["o"].astype(float)       # this bar's open = the entry price for hour t
    return x


def load_universe():
    names = sorted(os.path.basename(p)[:-7] for p in glob.glob(os.path.join(HL, "*_1h.pkl")))
    frames = {}
    for n in names:
        p = os.path.join(BN, f"{n}_1h.pkl")
        if os.path.exists(p):
            frames[n] = pd.read_pickle(p)
    btc = coin_features(frames["BTC"])
    out = {}
    for n, df in frames.items():
        x = coin_features(df)
        x["btc_r4"], x["btc_r24"], x["btc_vol168"] = btc["r4"], btc["r24"], btc["vol168"]
        out[n] = x.dropna(subset=FEATS)
    return out


# ---------------------------------------------------------------- 3-5
def fwd_return(x, t, side, h):
    """Side-signed log return from the open of hour t to the open of hour t+h, less cost."""
    try:
        o0 = x.at[t, "open"]
        o1 = x.at[t + pd.Timedelta(hours=h), "open"]
    except KeyError:
        return np.nan
    return side * np.log(o1 / o0) - COST


def cluster_t(r, day):
    r = pd.Series(np.asarray(r, float))
    day = pd.Series(np.asarray(day))
    if len(r) < 10:
        return np.nan
    e = (r - r.mean()).groupby(day.values).sum()
    se = np.sqrt((e ** 2).sum()) / len(r)
    return float(r.mean() / se) if se > 0 else np.nan


def summarize(name, rets, times):
    rets = np.asarray(rets, float)
    m = np.isfinite(rets)
    rets, times = rets[m], np.asarray(times)[m]
    if len(rets) == 0:
        return {"set": name, "n": 0}
    return {"set": name, "n": len(rets), "mean_bp": round(1e4 * rets.mean(), 1), "win%": round(100 * (rets > 0).mean()),
            "t(day)": round(cluster_t(rets, pd.to_datetime(times).floor("D")), 2)}


def main():
    sel = pd.read_csv(os.path.join(ROOT, "research", "copytrade", "selected_2026-11-28.csv"))
    U = load_universe()
    rep = [f"# Imitation study — {datetime.now():%Y-%m-%d %H:%M}\n\n",
           f"Universe: {len(U)} perps (lab replay set with Binance 1h history). Cost {COST * 1e4:.0f} bp round trip.\n\n"]

    # 1. leader trades
    EP, N, rows = [], [], []
    for bot, addr, label in zip(sel.bot, sel.leader, sel.label):
        p = os.path.join(FILLS, f"{addr}.csv")
        if not os.path.exists(p):
            continue
        fills = pd.read_csv(p, low_memory=False)
        e, n = episodes(fills)
        perp = fills[fills["dir"].isin(PERP_DIRS)]
        realised = pd.to_numeric(perp.closedPnl, errors="coerce").sum() - pd.to_numeric(perp.fee, errors="coerce").sum()
        full = e[~e.partial] if not e.empty else e
        for d in (e, n):
            if not d.empty:
                d["bot"] = bot
        if not e.empty:
            EP.append(e)
        if not n.empty:
            N.append(n)
        rows.append({"bot": bot, "fills": len(fills), "realised_$": round(realised),
                     "closed_episodes_$": round(e[e.exit_time.notna()].pnl.sum()) if not e.empty else 0,
                     "episodes": len(full), "win%": round(100 * (full.pnl > 0).mean()) if len(full) else None,
                     "median_hold_h": round(full.hold_h.median(), 1) if len(full) else None,
                     "opens": int((n.kind == "open").sum()) if not n.empty else 0,
                     "adds": int((n.kind == "add").sum()) if not n.empty else 0,
                     "in_universe": int(n.coin.isin(U).sum()) if not n.empty else 0,
                     "long%": round(100 * (n.side > 0).mean()) if not n.empty else None})
    N = pd.concat(N, ignore_index=True)
    lead = pd.DataFrame(rows)
    rep.append("## 1. The leaders' own trades (rebuilt from fills)\n\n"
               "realised_$ = Hyperliquid closedPnl less fees over every perp fill in the year; closed_episodes_$ = the "
               "same summed over the rebuilt episodes (differs only by positions still open now). episodes, win%, hold "
               f"= complete flat-to-flat trades. Entries = opens + adds (an hour in which a position grew to >= {ADD_RATIO}x)."
               "\n\n" + lead.to_markdown(index=False) + "\n\n")

    # 2-3. dataset
    E = N[N.coin.isin(U)].copy()
    E["t"] = E.entry_time.dt.floor("h")
    E = E.drop_duplicates(["bot", "coin", "t", "side"])
    rng = np.random.default_rng(SEED)
    pos = []
    for r in E.itertuples(index=False):
        x = U[r.coin]
        if r.t in x.index:
            pos.append((r.coin, r.t, 1 if r.side > 0 else 2, r.bot))
    P = pd.DataFrame(pos, columns=["coin", "t", "y", "bot"])
    t0, t1 = P.t.min(), P.t.max()
    entries = set(zip(P.coin, P.t))
    near = {(c, t + pd.Timedelta(hours=k)) for c, t in entries for k in range(-QUIET_H, QUIET_H + 1)}
    neg = []
    coins = list(U)
    while len(neg) < NEG_PER_POS * len(P):
        c = coins[rng.integers(len(coins))]
        idx = U[c].index
        idx = idx[(idx >= t0) & (idx <= t1)]
        if len(idx) == 0:
            continue
        t = idx[rng.integers(len(idx))]
        if (c, t) not in near:
            neg.append((c, t, 0, ""))
    D = pd.concat([P, pd.DataFrame(neg, columns=P.columns)], ignore_index=True)
    parts = []
    for c, g in D.groupby("coin"):
        parts.append(pd.concat([g.reset_index(drop=True), U[c].reindex(g.t)[FEATS].reset_index(drop=True)], axis=1))
    D = pd.concat(parts, ignore_index=True)
    D = D.dropna(subset=FEATS).sort_values("t").reset_index(drop=True)
    split = D.t.quantile(0.7)
    tr, te = D[D.t <= split], D[D.t > split]
    rep.append(f"## 2. Dataset\n\n{len(P)} leader entries on the universe ({(P.y == 1).sum()} long, {(P.y == 2).sum()} short), "
               f"{len(neg)} no-entry hours; {t0:%Y-%m-%d} to {t1:%Y-%m-%d}. Train to {split:%Y-%m-%d}, test after.\n\n")

    # 4. model
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import roc_auc_score
    m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, l2_regularization=1.0,
                                       random_state=SEED)
    m.fit(tr[FEATS], tr.y)
    pr = m.predict_proba(te[FEATS])
    auc_any = roc_auc_score(te.y > 0, pr[:, 1] + pr[:, 2])
    auc_side = roc_auc_score(te[te.y > 0].y == 1, pr[te.y.values > 0, 1] / (pr[te.y.values > 0, 1] + pr[te.y.values > 0, 2]))
    rep.append(f"## 3. Does it recognise a leader entry? (test period)\n\n- AUC entry vs no entry: **{auc_any:.3f}** "
               f"(0.5 = no better than chance)\n- AUC long vs short, given an entry: **{auc_side:.3f}**\n\n")

    # 5. trade the model in the test period: scan every universe coin-hour
    trp = m.predict_proba(tr[FEATS])
    thr_l, thr_s = np.quantile(trp[:, 1], 0.995), np.quantile(trp[:, 2], 0.995)
    holds = [4, 24, 72]
    scan = []
    for c, x in U.items():
        xt = x[x.index > split]
        if xt.empty:
            continue
        q = m.predict_proba(xt[FEATS])
        for side, col, thr in ((1, 1, thr_l), (-1, 2, thr_s)):
            hit = xt.index[q[:, col] >= thr]
            last = None
            for t in hit:                                  # one trade per coin per 24h
                if last is None or t - last >= pd.Timedelta(hours=24):
                    scan.append((c, t, side))
                    last = t
    S = pd.DataFrame(scan, columns=["coin", "t", "side"])
    Pt = E[E.t > split]
    res = []
    for h in holds:
        res.append(summarize(f"model, hold {h}h", [fwd_return(U[c], t, s, h) for c, t, s in S.itertuples(index=False)], S.t))
        rnd = S.sample(frac=1, random_state=SEED).copy()
        rnd["t"] = [U[c].index[(U[c].index > split)][rng.integers((U[c].index > split).sum())] for c in rnd.coin]
        rnd["side"] = rng.choice([-1, 1], len(rnd))
        res.append(summarize(f"random, hold {h}h", [fwd_return(U[c], t, s, h) for c, t, s in rnd.itertuples(index=False)], rnd.t))
        res.append(summarize(f"leaders' own entries, hold {h}h",
                             [fwd_return(U[r.coin], r.t, r.side, h) for r in Pt.itertuples(index=False)], Pt.t))
    rep.append(f"## 4. Trading the imitation model (test period, {len(S)} signals)\n\n"
               "Thresholds = the 99.5th percentile of the model's training-period scores; one trade per coin per 24h.\n\n"
               + pd.DataFrame(res).to_markdown(index=False) + "\n\n")
    per = []
    for bot, g in Pt.groupby("bot"):
        row = {"bot": bot, "entries": len(g)}
        for h in holds:
            sm = summarize("", [fwd_return(U[r.coin], r.t, r.side, h) for r in g.itertuples(index=False)], g.t)
            row[f"{h}h_bp"], row[f"{h}h_t"] = sm.get("mean_bp"), sm.get("t(day)")
        per.append(row)
    rep.append("### Leaders' own test-period entries, per leader (entered at the hour's open, 9 bp cost)\n\n"
               + pd.DataFrame(per).to_markdown(index=False) + "\n\n")
    imp = pd.Series(dict(zip(FEATS, np.zeros(len(FEATS)))))
    try:
        from sklearn.inspection import permutation_importance
        pi = permutation_importance(m, te[FEATS].iloc[:20000], te.y.iloc[:20000], n_repeats=3, random_state=SEED,
                                    scoring="neg_log_loss")
        imp = pd.Series(pi.importances_mean, index=FEATS).sort_values(ascending=False)
    except Exception:
        pass
    rep.append("## 5. What the model keys on (permutation importance, test log-loss)\n\n" +
               imp.round(4).rename("importance").to_frame().to_markdown() + "\n")

    out = os.path.join(ROOT, "research", "copytrade", "out")
    os.makedirs(out, exist_ok=True)
    path = os.path.join(out, f"imitate_{datetime.now():%Y-%m-%d_%H%M}.md")
    open(path, "w", encoding="utf-8").write("".join(rep))
    E.to_csv(os.path.join(out, "leader_entries.csv"), index=False)
    pd.concat(EP, ignore_index=True).to_csv(os.path.join(out, "leader_trades.csv"), index=False)
    print("".join(rep))
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
