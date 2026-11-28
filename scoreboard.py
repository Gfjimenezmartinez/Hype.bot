"""Grade every bot the same way, against the random baseline and BTC.

    python scoreboard.py            # print table, write scoreboard.md

Per bot:
  trades      closed trades (or packages, for bots scored by group)
  mean R      net P&L per trade in units of initial risk, with a 95% CI
  vs random   mean R minus b0_random_baseline's mean R (Welch t)
  net $, return %, max drawdown -- from the bot's own equity log
  Sharpe      annualised, from daily equity returns
  n for 0.1R  roughly how many trades it takes for a 0.1R edge to be
              distinguishable from zero at this bot's R volatility
  ml          the bot's own shadow ML: WAITING (< 40 graded signals), FLAT
              (not better than a permutation test) or SIGNAL; ml_live_auc grades
              the probabilities it logged BEFORE each outcome was known
  psr         probabilistic Sharpe: P(true Sharpe > 0) given the sample size,
              skew and fat tails (Bailey & Lopez de Prado 2012). Per trade for
              trade bots, per day of equity for portfolio bots.
  dsr         deflated Sharpe: the same probability against the best Sharpe
              that N useless strategies would show by luck, N = every bot in
              the lab. This is the multiple-testing haircut for running 30+ bots.
  fdr         survives Benjamini-Hochberg at q=0.10 across all bots (p = 1 - psr)
  verdict     NOISE (fewer than 30 trades/days), no edge, LUCK? (psr >= 0.95 but
              not dsr), PROMISING (dsr >= 0.95), EDGE (dsr >= 0.95 AND beats random
              AND survives fdr)
Each bot has a main row and a shadow row (every signal, no position caps).
A bot has shown an edge only when its CI is above zero AND it beats random.
Before that, the numbers are noise -- do not change rules on them.
"""
import json
import math
import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
BASELINE = "b0_random_baseline"
MIN_UNITS = 30          # trades (or equity days) before a verdict means anything


def data_dir(name):
    import sys
    sys.path.insert(0, ROOT)
    from core.paths import bot_data_dir
    return bot_data_dir(name)


def load(name, sub=""):
    d = os.path.join(data_dir(name), sub) if sub else data_dir(name)
    tr = pd.read_csv(os.path.join(d, "trades.csv")) if os.path.exists(os.path.join(d, "trades.csv")) else pd.DataFrame()
    eq = pd.read_csv(os.path.join(d, "equity.csv"), parse_dates=["time"]) if os.path.exists(os.path.join(d, "equity.csv")) else pd.DataFrame()
    st = json.load(open(os.path.join(d, "state.json"))) if os.path.exists(os.path.join(d, "state.json")) else {}
    return tr, eq, st


def bot_config(name):
    import importlib.util
    spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, "bots", name, "bot.py"))
    m = importlib.util.module_from_spec(spec)
    import sys
    sys.path.insert(0, ROOT)
    spec.loader.exec_module(m)
    return m.CONFIG


def units(tr, score_by):
    """Per-unit (trade or package) net P&L and R."""
    if tr.empty:
        return pd.DataFrame(columns=["net_pnl", "r"])
    if score_by == "group":
        g = tr.groupby("group").agg(net_pnl=("net_pnl", "sum"))
        g["r"] = np.nan
        return g
    r = pd.to_numeric(tr["r_multiple"], errors="coerce")
    return pd.DataFrame({"net_pnl": tr["net_pnl"].astype(float), "r": r})


def mean_ci(x):
    x = pd.Series(x).dropna()
    if len(x) < 2:
        return (float(x.mean()) if len(x) else np.nan), np.nan, np.nan, np.nan
    m, se = x.mean(), x.std(ddof=1) / math.sqrt(len(x))
    return m, m - 1.96 * se, m + 1.96 * se, x.std(ddof=1)


def equity_stats(eq, start):
    if eq.empty:
        return np.nan, np.nan, np.nan, 0.0
    e = eq.set_index("time")["equity"].astype(float)
    dd = float((e / e.cummax() - 1).min())
    daily = e.resample("1D").last().dropna()
    rets = daily.pct_change().dropna()
    sharpe = float(rets.mean() / rets.std() * math.sqrt(365)) if len(rets) > 5 and rets.std() > 0 else np.nan
    days = (e.index[-1] - e.index[0]).total_seconds() / 86400
    return float(e.iloc[-1]), dd, sharpe, days


def ml_cols(name):
    import sys
    sys.path.insert(0, ROOT)
    from core import ml
    d = data_dir(name)
    rep_path = os.path.join(d, "ml", "report.json")
    rep = json.load(open(rep_path)) if os.path.exists(rep_path) else {}
    trades = [os.path.join(d, "trades.csv"), os.path.join(d, "shadow", "trades.csv")]
    lab = ml.labelled(os.path.join(d, "signals.csv"), trades)
    auc, n = np.nan, 0
    if not lab.empty and "proba" in lab:
        live = lab[pd.to_numeric(lab["proba"], errors="coerce").notna()]
        n = len(live)
        if n >= 10 and live["y"].nunique() == 2:
            auc = ml._auc(live["y"].values, live["proba"].astype(float).values)
    return {"ml": rep.get("status", "WAITING"), "ml_graded": len(lab), "ml_live_auc": round(auc, 3) if auc == auc else np.nan,
            "ml_live_n": n}


def sharpe_series(u, eq, score_by):
    """The series a bot's Sharpe is judged on: per-trade R for trade bots, daily equity returns
    for portfolio bots (and for trade bots with R missing)."""
    if score_by == "trade" and u["r"].notna().sum() > 0:
        return u["r"].dropna().astype(float).values, "trade"
    if eq.empty:
        return np.array([]), "day"
    daily = eq.set_index("time")["equity"].astype(float).resample("1D").last().dropna()
    return daily.pct_change().dropna().values, "day"


def add_multiple_testing(df, q=0.10):
    """psr, dsr, fdr and verdict columns. The DSR's trial count is every bot (main books); its
    SR variance is the cross-section of the bots' own Sharpe estimates of the same kind (per
    trade or per day), floored at one estimate's sampling variance."""
    import sys
    sys.path.insert(0, ROOT)
    from core import validation as V
    n_trials = int((~df["bot"].str.endswith("(shadow)")).sum())
    srs = {k: [V.sharpe(x) for x, kk in zip(df["_x"], df["_kind"]) if kk == k and len(x) >= MIN_UNITS]
           for k in ("trade", "day")}
    psr, dsr = [], []
    for x, k in zip(df["_x"], df["_kind"]):
        if len(x) < 3:
            psr.append(np.nan); dsr.append(np.nan); continue
        var = max(np.var(srs[k], ddof=1) if len(srs[k]) >= 5 else 0.0, 1.0 / (len(x) - 1))
        psr.append(V.probabilistic_sharpe(x))
        dsr.append(V.deflated_sharpe(x, n_trials, var))
    df["psr"], df["dsr"] = np.round(psr, 3), np.round(dsr, 3)
    small = (df["_x"].map(len) < MIN_UNITS).values                  # a 4-for-4 bot isn't a discovery
    p = np.where(np.isnan(df["psr"]) | small, 1.0, 1 - df["psr"].fillna(0))
    fdr = np.zeros(len(df), bool)
    for fam in (df["bot"].str.endswith("(shadow)").values,):      # main books and shadow books are separate
        for mask in (~fam, fam):                                    # families (a shadow repeats its main's signals)
            if mask.any():
                fdr[mask] = V.benjamini_hochberg(p[mask], q)
    df["fdr"] = fdr
    n_units = df["_x"].map(len)
    def verdict(i):
        if n_units[i] < MIN_UNITS:
            return "NOISE"
        d, ps = df.at[i, "dsr"], df.at[i, "psr"]
        if d == d and d >= 0.95:
            beats = df.at[i, "_kind"] == "day" or (df.at[i, "vs_random_R"] == df.at[i, "vs_random_R"] and df.at[i, "vs_random_R"] > 0)
            return "EDGE" if beats and bool(df.at[i, "fdr"]) else "PROMISING"
        return "LUCK?" if ps == ps and ps >= 0.95 else "no edge"
    df["verdict"] = [verdict(i) for i in range(len(df))]
    df["fdr"] = df["fdr"].map(lambda b: "yes" if b else "")
    return df.drop(columns=["_x", "_kind"])


def row(n, cfg, sub, base_r):
    tr, eq, st = load(n, sub)
    score_by = cfg.get("score_by", "trade")
    u = units(tr, score_by)
    start = st.get("start_equity", cfg.get("start_equity", 10_000))
    last_eq, dd, sharpe, days = equity_stats(eq, start)
    m, lo, hi, sd = mean_ci(u["r"]) if score_by == "trade" else (np.nan,) * 4
    vs = np.nan
    if score_by == "trade" and base_r is not None and n != BASELINE and len(u["r"].dropna()) > 1 and len(base_r) > 1:
        vs = m - base_r.mean()
    n_needed = math.ceil((1.96 * sd / 0.1) ** 2) if sd == sd and sd > 0 else np.nan
    x, kind = sharpe_series(u, eq, score_by)
    return {"_x": x, "_kind": kind, "bot": n + (" (shadow)" if sub else ""), "days": round(days, 1), "open": len(st.get("positions", [])),
            "trades": len(u), "win%": round(100 * (u["net_pnl"] > 0).mean(), 1) if len(u) else np.nan,
            "mean_R": round(m, 3) if m == m else np.nan, "R_95ci": f"[{lo:+.2f}, {hi:+.2f}]" if lo == lo else "",
            "vs_random_R": round(vs, 3) if vs == vs else np.nan,
            "net_$": round(float(u["net_pnl"].sum()), 2) if len(u) else 0.0,
            "equity": round(last_eq, 2) if last_eq == last_eq else start,
            "return%": round(100 * (last_eq / start - 1), 2) if last_eq == last_eq else 0.0,
            "max_dd%": round(100 * dd, 2) if dd == dd else np.nan,
            "sharpe": round(sharpe, 2) if sharpe == sharpe else np.nan, "n_for_0.1R": n_needed}


def main():
    names = sorted(d for d in os.listdir(os.path.join(ROOT, "bots"))
                   if os.path.exists(os.path.join(ROOT, "bots", d, "bot.py")))
    base = {}
    for sub in ("", "shadow"):
        tr, _, _ = load(BASELINE, sub)
        base[sub] = units(tr, "trade")["r"].dropna()
    rows = []
    for n in names:
        cfg = bot_config(n)
        mlc = ml_cols(n)
        for sub in ("",) + (("shadow",) if cfg.get("shadow", True) else ()):
            r = row(n, cfg, sub, base[sub])
            r.update(mlc if not sub else {k: "" for k in mlc})
            rows.append(r)
    df = add_multiple_testing(pd.DataFrame(rows))
    pd.set_option("display.width", 250)
    print(df.to_string(index=False))
    with open(os.path.join(ROOT, "scoreboard.md"), "w", encoding="utf-8") as f:
        f.write("# Bot scoreboard\n\n" + df.to_markdown(index=False) + "\n\n"
                f"Verdict: NOISE under {MIN_UNITS} trades/days; LUCK? = significant alone but not after "
                f"deflating for {int((~df['bot'].str.endswith('(shadow)')).sum())} bots; EDGE needs dsr >= 0.95, "
                "beating random and surviving the FDR check. "
                "An edge counts only when the R 95% CI is above zero AND vs_random_R > 0. "
                "Portfolio bots (b4, b6) are judged on Sharpe/drawdown over months. "
                "ML is shadow-only: it never blocks or sizes a trade.\n")


if __name__ == "__main__":
    main()
