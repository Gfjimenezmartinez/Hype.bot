"""b7 momentum across timeframes: outcome distribution, EV and quantile calibration (2026-11-28).

Read-only research. Runs b7's UNCHANGED feature/score/direction functions (imported from
bots/b7_momentum/bot.py) over history on 15m, 1h, 4h and 1d bars, then asks:

  1. EV       mean net R per trade (fees + slippage as core/paper.py), day-clustered 95% CI,
              for the shadow book (every signal, one per coin) and the main book (max 5 open).
  2. Density  the full R distribution: quantiles q05..q95, skew, exit mix, plus the raw
              32-bar forward return in R (no exits) and MFE / MAE quantiles.
  3. Quantile calibration
              b7's target is the 85th percentile of the coin's 32-bar moves over the last
              120 bars. If that estimate is sound, the 32-bar forward move should beat it
              ~15% of the time. Checked against a 720-bar window too.
  4. EV by score  does a higher explosion / exhaustion score mean a higher EV?

Bars: 15m = Hyperliquid (60 coins, ~52 days); 1h / 4h / 1d = Binance USD-M (2022 -> now,
top 60 by trailing 24h volume each bar). The bot's parameters are bar counts (32-bar
horizon, 48-bar time stop, 120-bar window), so on 1h the same rules mean a 32h horizon.
Exits are walked on bars of the same timeframe (stop wins a bar that touches both, as
core/paper.py). Funding payments are not booked.

    python research/distribution/b7_timeframes.py
"""
import importlib.util
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
LAB = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, LAB)
from core.indicators import ema, rsi_sma                      # noqa: E402
from core.paper import PERP_TAKER, SLIPPAGE                   # noqa: E402

_spec = importlib.util.spec_from_file_location("b7", os.path.join(LAB, "bots", "b7_momentum", "bot.py"))
b7 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(b7)
CFG = b7.CONFIG

HOME = os.path.expanduser("~")
HL = os.path.join(HOME, ".cryptobotslab", "replay", "hist")
BN = os.path.join(HOME, ".cryptobotslab", "replay_bn", "hist")
OUT = os.path.join(HERE, "out")
TIME_STOP_BARS = 48            # hold_h 12h on 15m bars
LONG_WIN = 720
TP_WIN = None
SHORTS_ONLY = False
ORDER = "exp_desc"          # b7: scan by explosion, highest first; b33: "exh_asc"


def load(root, iv, coins):
    o = {}
    for c in coins:
        p = os.path.join(root, f"{c}_{iv}.pkl")
        if os.path.exists(p):
            o[c] = pd.read_pickle(p)
    return o


def resample(bars, rule):
    return {c: d.resample(rule, label="left", closed="left").agg(
        {"o": "first", "h": "max", "l": "min", "c": "last", "v": "sum"}).dropna() for c, d in bars.items()}


def panel(bars, field):
    return pd.DataFrame({c: d[field] for c, d in bars.items()}).sort_index()


def funding_panel(root, coins, index, bar):
    cols = {}
    close_t = index + bar
    for c in coins:
        p = os.path.join(root, f"{c}_funding.pkl")
        if not os.path.exists(p):
            continue
        f = pd.read_pickle(p)
        s = pd.Series(f["rate"].values, index=pd.to_datetime(f["t_ms"], unit="ms")).sort_index()
        s = s[~s.index.duplicated(keep="last")]
        cols[c] = pd.Series(s.reindex(s.index.union(close_t)).ffill().reindex(close_t).values, index=index)
    return pd.DataFrame(cols).reindex(columns=coins).fillna(0.0)


def features_panel(C, V, F):
    """b7.features() for every coin and bar at once. Checked against the bot's own
    function by check_equivalence()."""
    n, sq = CFG["vol_n"], CFG["squeeze_n"]
    vh = V.shift(1).rolling(n)
    vm, vs = vh.mean(), vh.std()
    vol_z = ((V - vm) / vs).where(vs > 0, 0.0)
    accel = C.pct_change(3, fill_method=None) - C.pct_change(12, fill_method=None) / 4
    mid, sd = C.rolling(n).mean(), C.rolling(n).std()
    width = (4 * sd / mid).replace([np.inf, -np.inf], np.nan)
    pct = width.rolling(sq).rank(pct=True)
    low = (pct < 0.2)
    sq_bo = (low.shift(1) | low.shift(2) | low.shift(3)).fillna(False) & (C > mid + 2 * sd)
    z_ext = ((C - mid) / sd).where(sd > 0, 0.0)
    rsi = C.apply(rsi_sma).fillna(50.0)
    cv = C.pct_change(fill_method=None).rolling(n).std().fillna(0.0)
    trend_f, trend_s = C.apply(lambda s: ema(s.dropna(), 10)).reindex(C.index), C.apply(lambda s: ema(s.dropna(), 30)).reindex(C.index)
    bull = (C > trend_f) & (trend_f > trend_s) & ((C - trend_s) / trend_s >= 0.03)
    bear = (C < trend_f) & (trend_f < trend_s) & ((trend_s - C) / trend_s >= 0.03)
    warm = C.notna().cumsum() >= sq + 25
    return dict(vol_z=vol_z, accel=accel, squeeze_breakout=sq_bo.astype(float), z_ext=z_ext, rsi=rsi,
                funding=F, cv=cv, bull=bull, bear=bear, warm=warm)


def scores(feat, uni):
    r = lambda x: x.where(uni).rank(axis=1, pct=True)
    exp = (0.35 * r(feat["vol_z"]) + 0.30 * r(feat["accel"]) + 0.20 * feat["squeeze_breakout"].where(uni)
           + 0.15 * r(-feat["funding"])) * 100
    exh = (0.30 * r(feat["z_ext"]) + 0.20 * r(feat["rsi"]) + 0.20 * r(-feat["accel"]) + 0.15 * r(feat["funding"])
           + 0.15 * r(-feat["vol_z"])) * 100
    return exp, exh


def check_equivalence(bars, feat, uni, exp, exh, k=6, seed=0):
    """Spot-check the vectorised panel against b7.features()/score() on k random bars."""
    rng = np.random.default_rng(seed)
    idx = exp.index
    worst = 0.0
    for t in rng.choice(np.arange(200, len(idx)), size=k, replace=False):
        ts = idx[t]
        rows = {}
        for c in uni.columns[uni.loc[ts].values]:
            d = bars[c].loc[:ts].iloc[-CFG["bars"]:]
            f = b7.features(d, float(feat["funding"].at[ts, c]), CFG)
            if f:
                rows[c] = f
        if len(rows) < 20:
            continue
        s = b7.score(rows)
        worst = max(worst, float((s["explosion"] - exp.loc[ts, s.index]).abs().max()),
                    float((s["exhaustion"] - exh.loc[ts, s.index]).abs().max()))
    return worst


def build(bars, F, bar):
    n24 = max(1, int(pd.Timedelta("1D") / bar))
    C0, V0 = panel(bars, "c"), panel(bars, "v")
    dv0 = (V0 * C0).rolling(n24, min_periods=n24).sum()
    ever = ((dv0 >= CFG["min_day_vlm"]) & (dv0.rank(axis=1, ascending=False) <= CFG["top_n"])).any()
    bars = {c: bars[c] for c in ever.index[ever.values]}
    C, V, H, L, O = (panel(bars, k) for k in ("c", "v", "h", "l", "o"))
    F = F.reindex(index=C.index, columns=C.columns).fillna(0.0)
    feat = features_panel(C, V, F)
    dv = (V * C).rolling(n24, min_periods=n24).sum()
    uni = (dv >= CFG["min_day_vlm"]) & (dv.rank(axis=1, ascending=False) <= CFG["top_n"]) & feat["warm"]
    exp, exh = scores(feat, uni)
    dirn = pd.DataFrame(0, index=C.index, columns=C.columns)
    dirn = dirn.mask((exp >= CFG["explosion_min"]) & (exh < CFG["max_exh_for_long"]), 1)
    dirn = dirn.mask((exh >= CFG["exhaustion_min"]) & ~((exp >= CFG["explosion_min"]) & (exh < CFG["max_exh_for_long"])), -1)
    dirn = dirn.where(uni, 0)
    persist = dirn.where(dirn == dirn.shift(1), 0)
    rsi = feat["rsi"]
    ok = ~(((persist > 0) & (rsi > CFG["chase_rsi_max"])) | ((persist < 0) & (rsi < CFG["chase_rsi_min"])))
    ok &= ~(((persist > 0) & feat["bear"]) | ((persist < 0) & feat["bull"]))
    sig = persist.where(ok, 0)
    if SHORTS_ONLY:
        sig = sig.where(sig < 0, 0)
    hb = CFG["hold_bars"]
    stop_pct = (CFG["sl_mult"] * feat["cv"] * np.sqrt(hb)).clip(CFG["min_stop"], CFG["max_stop"])
    r_h = C.pct_change(hb, fill_method=None)
    win = TP_WIN or CFG["bars"] - hb                                       # 120 bars of closes -> 88 32-bar returns
    q = {}
    for w, tag in ((win, "short"), (LONG_WIN, "long")):
        q[(tag, 1)] = r_h.rolling(w, min_periods=21 if tag == "short" else w).quantile(CFG["tp_q"])
        q[(tag, -1)] = -r_h.rolling(w, min_periods=21 if tag == "short" else w).quantile(1 - CFG["tp_q"])
    fwd = C.shift(-hb) / C - 1
    return dict(bars=bars, C=C, H=H, L=L, O=O, uni=uni, exp=exp, exh=exh, sig=sig, stop_pct=stop_pct, q=q, fwd=fwd, feat=feat)


def walk(P, t, coin, side, sp, tp):
    """One trade from the close of bar t, exits on bars t+1..t+48 (core/paper.py rules)."""
    C, H, L, O = P["C"][coin].values, P["H"][coin].values, P["L"][coin].values, P["O"][coin].values
    px = C[t]
    stop = px * (1 - side * sp)
    target = px * (1 + side * tp) if tp is not None else None
    risk = abs(px - stop)
    entry = px * (1 + side * SLIPPAGE)
    best, worst, moved = entry, entry, False
    end = min(t + TIME_STOP_BARS, len(C) - 1)
    reason, exit_px, k = "time", None, end
    for k in range(t + 1, end + 1):
        o, h, l = O[k], H[k], L[k]
        if not np.isfinite(o):
            continue
        fav, adv = (h, l) if side > 0 else (l, h)
        if (adv - stop) * side <= 0:
            gap = (o - stop) * side < 0
            exit_px = (o if gap else stop) * (1 - side * SLIPPAGE)
            reason = "lock" if moved else "stop"
            worst = min(worst, stop) if side > 0 else max(worst, stop)
            break
        if (fav - best) * side > 0:
            best = fav
        if (adv - worst) * side < 0:
            worst = adv
        if target is not None and (fav - target) * side >= 0:
            exit_px = (o if (o - target) * side > 0 else target) * (1 - side * SLIPPAGE)
            reason = "target"
            break
        peak = (best - entry) * side
        if peak >= CFG["lock_arm_r"] * abs(entry - stop):
            new = entry + side * CFG["lock_keep"] * peak
            if (new - stop) * side > 0:
                stop, moved = new, True
    if exit_px is None:
        exit_px = C[end] * (1 - side * SLIPPAGE)
    net = side * (exit_px - entry) - PERP_TAKER * (entry + exit_px)
    return {"r": net / risk, "reason": reason, "exit_t": k, "mfe": side * (best - entry) / risk,
            "mae": side * (worst - entry) / risk}


def books(P):
    """Shadow (one per coin) and main (also max 5 open), scanning coins by explosion desc
    each bar as b7.on_cycle does. Outcomes are computed lazily and cached."""
    sig, exp = P["sig"], P["exp"]
    cols = list(sig.columns)
    S = sig.values
    rows, cache = [], {}
    held = {"shadow": {}, "main": {}}
    nz = np.nonzero(S.any(axis=1))[0]
    for t in nz:
        for b in held.values():
            for c in [c for c, e in b.items() if e <= t]:
                del b[c]
        js = np.nonzero(S[t])[0]
        if ORDER == "exh_asc":
            js = js[np.argsort(np.nan_to_num(P["exh"].values[t, js], nan=1e9), kind="stable")]
        else:
            js = js[np.argsort(-np.nan_to_num(exp.values[t, js], nan=-1))]
        for j in js:
            coin, side = cols[j], int(S[t, j])
            main_ok = len(held["main"]) < CFG["max_open"] and coin not in held["main"]
            sh_ok = coin not in held["shadow"]
            if not (main_ok or sh_ok):
                continue
            key = (t, coin)
            if key not in cache:
                sp = float(P["stop_pct"].iat[t, j])
                tpv = float(P["q"][("short", side)].iat[t, j])
                tp = tpv if np.isfinite(tpv) and tpv >= CFG["min_tp_r"] * sp else None
                out = walk(P, t, coin, side, sp, tp)
                fq_s, fq_l = P["q"][("short", side)].iat[t, j], P["q"][("long", side)].iat[t, j]
                fw = P["fwd"].iat[t, j]
                out.update(t=t, time=sig.index[t], exit_time=sig.index[out["exit_t"]], coin=coin, side=side, stop_pct=sp, tp=tp,
                           explosion=float(exp.iat[t, j]), exhaustion=float(P["exh"].iat[t, j]),
                           fwd_r=side * fw / sp if np.isfinite(fw) else np.nan,
                           beat_q_short=(side * fw >= fq_s) if np.isfinite(fw) and np.isfinite(fq_s) else np.nan,
                           beat_q_long=(side * fw >= fq_l) if np.isfinite(fw) and np.isfinite(fq_l) else np.nan)
                cache[key] = out
            out = cache[key]
            for name, ok in (("main", main_ok), ("shadow", sh_ok)):
                if ok:
                    held[name][coin] = out["exit_t"]
                    rows.append(dict(out, book=name))
    return pd.DataFrame(rows)


def ev_ci(tr):
    """Mean R with a CI clustered by day (trades on one day share the market)."""
    if len(tr) < 3:
        return np.nan, np.nan, np.nan
    m = tr["r"].mean()
    g = tr.assign(d=tr["time"].dt.floor("D")).groupby("d")["r"]
    s, n = g.sum(), g.size()
    resid = (s - m * n)
    se = np.sqrt((resid ** 2).sum()) / n.sum() * np.sqrt(len(s) / max(1, len(s) - 1))
    return m, m - 1.96 * se, m + 1.96 * se


def summarise(tf, tr):
    out = []
    for book in ("shadow", "main"):
        x = tr[tr.book == book]
        if x.empty:
            continue
        m, lo, hi = ev_ci(x)
        qs = x["r"].quantile([.05, .10, .25, .5, .75, .90, .95]).values
        mix = x["reason"].value_counts(normalize=True)
        days = (x["time"].max() - x["time"].min()).days
        out.append({"tf": tf, "book": book, "days": days, "trades": len(x), "per_day": round(len(x) / max(days, 1), 1),
                    "win%": round(100 * (x.r > 0).mean(), 1), "EV_R": round(m, 3), "CI95": f"[{lo:+.3f}, {hi:+.3f}]",
                    **{f"q{int(p * 100):02d}": round(v, 2) for p, v in zip([.05, .10, .25, .5, .75, .90, .95], qs)},
                    "skew": round(float(x.r.skew()), 2),
                    "stop%": round(100 * mix.get("stop", 0), 1), "lock%": round(100 * mix.get("lock", 0), 1),
                    "target%": round(100 * mix.get("target", 0), 1), "time%": round(100 * mix.get("time", 0), 1),
                    "fwd32_EV_R": round(float(x.fwd_r.mean()), 3),
                    "MFE_q50": round(float(x.mfe.median()), 2), "MAE_q50": round(float(x.mae.median()), 2),
                    "has_target%": round(100 * x.tp.notna().mean(), 1),
                    "beat_q85_120bar%": round(100 * x.beat_q_short.dropna().astype(float).mean(), 1),
                    "beat_q85_720bar%": round(100 * x.beat_q_long.dropna().astype(float).mean(), 1),
                    "long_EV": round(float(x[x.side > 0].r.mean()), 3), "short_EV": round(float(x[x.side < 0].r.mean()), 3),
                    "n_long": int((x.side > 0).sum()), "n_short": int((x.side < 0).sum())})
    return out


def by_score(tf, tr):
    x = tr[tr.book == "shadow"].copy()
    x["score"] = np.where(x.side > 0, x.explosion, x.exhaustion)
    x["bucket"] = pd.qcut(x["score"], 4, labels=["Q1 low", "Q2", "Q3", "Q4 high"], duplicates="drop")
    g = x.groupby(["bucket"], observed=True)["r"].agg(["size", "mean", "median"]).round(3).reset_index()
    g.insert(0, "tf", tf)
    return g


def density_plot(all_tr, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    tfs = list(dict.fromkeys(all_tr["tf"]))
    fig, axes = plt.subplots(1, len(tfs), figsize=(3.6 * len(tfs), 3.2), sharey=True)
    bins = np.linspace(-1.6, 3.0, 47)
    for ax, tf in zip(np.atleast_1d(axes), tfs):
        x = all_tr[(all_tr.tf == tf) & (all_tr.book == "shadow")]["r"].clip(-1.6, 3.0)
        ax.hist(x, bins=bins, density=True, color="#3f6fb5", edgecolor="white", linewidth=0.6)
        ax.axvline(0, color="#888", lw=1)
        ax.axvline(x.mean(), color="#c2513a", lw=2)
        ax.set_title(f"{tf}  EV {x.mean():+.3f}R  n={len(x)}", fontsize=10)
        ax.set_xlabel("net R per trade")
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    np.atleast_1d(axes)[0].set_ylabel("density")
    fig.tight_layout()
    fig.savefig(path, dpi=130)


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--tf", nargs="*", default=["15m", "1h", "4h", "1d"])
    ap.add_argument("--max-stop", type=float, default=None, help="override b7's 3%% stop cap")
    ap.add_argument("--tp-win", type=int, default=None, help="32-bar returns in the target quantile (b7: 88)")
    ap.add_argument("--tag", default="")
    ap.add_argument("--shorts-only", action="store_true")
    ap.add_argument("--order", default="exp_desc", choices=["exp_desc", "exh_asc"])
    a = ap.parse_args()
    global TP_WIN, SHORTS_ONLY, ORDER
    SHORTS_ONLY, ORDER = a.shorts_only, a.order
    if a.max_stop:
        CFG["max_stop"] = a.max_stop
    TP_WIN = a.tp_win
    sfx = f"_{a.tag}" if a.tag else ""
    os.makedirs(OUT, exist_ok=True)
    hl_coins = json.load(open(os.path.join(HL, "universe.json")))["coins"]
    bn_coins = json.load(open(os.path.join(BN, "universe.json")))["coins"]
    runs = []
    if "15m" in a.tf:
        runs.append(("15m", load(HL, "15m", hl_coins), HL, pd.Timedelta("15min")))
    if "1h" in a.tf or "4h" in a.tf:
        b1h = load(BN, "1h", bn_coins)
        if "1h" in a.tf:
            runs.append(("1h", b1h, BN, pd.Timedelta("1h")))
        if "4h" in a.tf:
            runs.append(("4h", resample(b1h, "4h"), BN, pd.Timedelta("4h")))
    if "1d" in a.tf:
        runs.append(("1d", load(BN, "1d", bn_coins), BN, pd.Timedelta("1D")))
    summ, buckets, trades, checks = [], [], [], {}
    print("max_stop", CFG["max_stop"], "tp window", TP_WIN or CFG["bars"] - CFG["hold_bars"],
          "shorts only", SHORTS_ONLY, "order", ORDER, flush=True)
    for tf, bars, root, bar in runs:
        idx = panel(bars, "c").index
        F = funding_panel(root, list(bars), idx, bar)
        P = build(bars, F, bar)
        checks[tf] = round(check_equivalence(P["bars"], P["feat"], P["uni"], P["exp"], P["exh"]), 4)
        tr = books(P)
        tr["tf"] = tf
        print(f"{tf}: {len(tr)} book entries, max |score - b7.score| on spot checks = {checks[tf]}", flush=True)
        summ += summarise(tf, tr)
        buckets.append(by_score(tf, tr))
        trades.append(tr)
    S = pd.DataFrame(summ)
    B = pd.concat(buckets)
    T = pd.concat(trades)
    S.to_csv(os.path.join(OUT, f"b7_timeframes_summary{sfx}.csv"), index=False)
    B.to_csv(os.path.join(OUT, f"b7_timeframes_by_score{sfx}.csv"), index=False)
    T.drop(columns=["t"]).to_csv(os.path.join(OUT, f"b7_timeframes_trades{sfx}.csv"), index=False)
    density_plot(T, os.path.join(OUT, f"b7_timeframes_density{sfx}.png"))
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 60)
    print(S.to_string(index=False))
    print(B.to_string(index=False))
    print("equivalence (max score diff, 0-100 scale):", checks)


if __name__ == "__main__":
    main()
