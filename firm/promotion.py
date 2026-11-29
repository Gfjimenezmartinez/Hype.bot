"""Which bots have earned capital? The README's promotion rules, applied by code
so nobody (human or model) promotes a bot on a good-looking week.

A TRADE bot is PROVEN when, on its MAIN book:
  * at least MIN_TRADES closed trades,
  * the 95% CI of mean R is entirely above zero, and
  * its mean R beats b0_random_baseline's mean R (Welch t > 1.65, one-sided 5%).
A PORTFOLIO bot (score_by equity/group) is PROVEN when:
  * at least MIN_DAYS of daily equity,
  * annualised Sharpe > MIN_SHARPE with the 95% CI of mean daily return above zero, and
  * max drawdown no worse than MAX_DD.
AND, for both kinds (added 2026-11-28): the edge must survive hedging out BTC. A bot whose
profit is BTC exposure is graded BETA, not PROVEN: research/factors/btc_beta.py found b7's
short profits were entirely BTC falling (alpha -0.002R/trade, t -0.05, beta ~1).
  * trade bots: trade R regressed on BTC's move over the same holding window, in the trade's
    R units (side x BTC return / stop distance), day-clustered SEs; intercept t > 1.65
  * portfolio bots: daily return on BTC's daily return, Newey-West SEs; intercept t > 1.65
AND (added 2026-11-29): the edge must survive having tried ~60 bots. Each bot's hedged-alpha
t gives a one-sided p (a bot without one counts as p = 1: it was still a try), and the whole
lab is one Benjamini-Hochberg family at false discovery rate Q_FDR = 0.10. A bot that passes
every rule on its own but not the family test is UNCONFIRMED: at t > 1.65 each, about 3 of 64
bots with no edge at all would pass by luck.
Everything else is PROMISING (positive point estimate, not significant) or NOT YET.

TWINS (added 2026-11-29): a bot built as a one-rule change of another (b48 = b8 with EVT
stops, ...) is also compared HEAD TO HEAD with its parent: the daily return difference of the
two books over the same days, Newey-West t, on the main books and on the shadow books (a
shadow book takes every signal, so it isolates rules that act per trade; an ML gate acts on
the main book only). A verdict needs TWIN_MIN_DAYS overlapping days. Twins never promote a
bot; they say whether the change helped.

Only PROVEN bots go into the allocator's weights (run_firm.PROMOTED).
"""
import math
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

MIN_TRADES, MIN_DAYS, MIN_SHARPE, MAX_DD = 50, 60, 1.0, -0.25
ALPHA_T = 1.65
Q_FDR = 0.10
BASELINE = "b0_random_baseline"
TWIN_MIN_DAYS, TWIN_T = 60, 1.65
TWINS = {"b33_momentum_short_v2": "b7_momentum", "b44_donchian_pyramid": "b1_trend_donchian",
         "b45_donchian_calm": "b1_trend_donchian", "b49_donchian_calm_pyramid": "b1_trend_donchian",
         "b61_donchian_long_only": "b1_trend_donchian", "b48_meanrevert_evt": "b8_meanrevert",
         "b50_td_sequential_mlgate": "b31_td_sequential", "b51_spike_continuation_mlsize": "b19_spike_continuation",
         "b59_weekly_rsi_short_mlgate": "b21_weekly_rsi_short", "b60_pullback_mlgate": "b2_pullback_in_trend",
         "b62_drift_reversal_calm": "b17_drift_reversal", "b74_donchian_pyramid_bear_off": "b44_donchian_pyramid",
         "b85_anti_capitulation": "b13_capitulation_reversal", "b86_anti_zfade": "b5_xsec_zfade",
         "b87_anti_mayne": "b29_mayne_monday_range",
         "b102_garch_quiet_breakout": "b73_quiet_breakout", "b103_hmm_regime": "b14_regime_switching"}


def _r(trades):
    return pd.to_numeric(trades.get("r_multiple", pd.Series(dtype=float)), errors="coerce").dropna()


def btc_hourly():
    """BTC 1h closes indexed by bar CLOSE time (None if unavailable)."""
    try:
        from core import hl
        c = hl.candles("BTC", "1h", 5000)["c"]
        c.index = c.index + pd.Timedelta("1h")
        return c
    except Exception:
        return None


def trade_alpha(trades, btc):
    """(alpha R per trade, t) after removing BTC's move over each trade; nan if not computable."""
    import statsmodels.api as sm
    if btc is None or trades.empty:
        return np.nan, np.nan
    t = trades.copy()
    t["r"] = pd.to_numeric(t["r_multiple"], errors="coerce")
    t["init_stop"] = pd.to_numeric(t["init_stop"], errors="coerce")
    t = t.dropna(subset=["r", "init_stop"])
    if len(t) < 10:
        return np.nan, np.nan
    side = np.where(t["direction"].str.upper() == "LONG", 1.0, -1.0)
    stop = (t["entry_px"].astype(float) - t["init_stop"]).abs() / t["entry_px"].astype(float)
    b0 = btc.reindex(pd.to_datetime(t["entry_time"]), method="ffill").values
    b1 = btc.reindex(pd.to_datetime(t["exit_time"]), method="ffill").values
    x = pd.DataFrame({"r": t["r"].values, "btc_r": side * (b1 / b0 - 1) / stop.values,
                      "day": pd.to_datetime(t["entry_time"]).dt.floor("D").values}).replace([np.inf, -np.inf], np.nan).dropna()
    if len(x) < 10 or x["btc_r"].std() == 0:
        return np.nan, np.nan
    m = sm.OLS(x["r"], sm.add_constant(x[["btc_r"]])).fit(cov_type="cluster", cov_kwds={"groups": x["day"].factorize()[0]})
    return float(m.params["const"]), float(m.tvalues["const"])


def equity_alpha(rets, btc):
    import statsmodels.api as sm
    if btc is None or len(rets) < 10:
        return np.nan, np.nan
    b = btc.resample("1D").last().pct_change()
    j = pd.concat([rets.rename("y"), b.rename("b")], axis=1, join="inner").dropna()
    if len(j) < 10:
        return np.nan, np.nan
    m = sm.OLS(j["y"], sm.add_constant(j[["b"]])).fit(cov_type="HAC", cov_kwds={"maxlags": 5})
    return float(m.params["const"]), float(m.tvalues["const"])


def grade_trades(r, base_r, alpha=(np.nan, np.nan)):
    n = len(r)
    if n < 2:
        return "NOT YET", f"{n} closed trades (need {MIN_TRADES})"
    m, se = r.mean(), r.std(ddof=1) / math.sqrt(n)
    lo = m - 1.96 * se
    t = np.nan
    if len(base_r) > 1:
        t = (m - base_r.mean()) / math.sqrt(r.var(ddof=1) / n + base_r.var(ddof=1) / len(base_r))
    a, at = alpha
    detail = f"n={n} mean {m:+.3f}R CI low {lo:+.3f} vs random t={t:.2f} | BTC-hedged alpha {a:+.3f}R t={at:.2f}"
    if n >= MIN_TRADES and lo > 0 and t == t and t > 1.65:
        return ("PROVEN", detail) if at == at and at > ALPHA_T else ("BETA", detail)
    return ("PROMISING" if m > 0 else "NOT YET"), detail


def _daily(eq):
    daily = eq.set_index("time")["equity"].astype(float).resample("1D").last().dropna()
    return daily, daily.pct_change().dropna()


def grade_equity(eq, btc=None):
    if eq.empty:
        return "NOT YET", "no equity history"
    daily, rets = _daily(eq)
    days = len(rets)
    if days < 2:
        return "NOT YET", f"{days} days (need {MIN_DAYS})"
    sharpe = rets.mean() / rets.std() * math.sqrt(365) if rets.std() > 0 else 0.0
    lo = rets.mean() - 1.96 * rets.std(ddof=1) / math.sqrt(days)
    e = daily
    dd = float((e / e.cummax() - 1).min())
    a, at = equity_alpha(rets, btc)
    detail = (f"{days}d Sharpe {sharpe:.2f} CI low {lo * 100:+.3f}%/d maxDD {dd:.1%}"
              f" | BTC-hedged alpha {a * 1e4:+.1f}bp/d t={at:.2f}")
    if days >= MIN_DAYS and sharpe > MIN_SHARPE and lo > 0 and dd >= MAX_DD:
        return ("PROVEN", detail) if at == at and at > ALPHA_T else ("BETA", detail)
    return ("PROMISING" if sharpe > 0 else "NOT YET"), detail


def family_gate(graded, q=Q_FDR):
    """graded: {bot: (grade, detail, alpha_t)} -> {bot: (grade, detail)}. One BH family over
    every bot; PROVEN without a family discovery becomes UNCONFIRMED. alpha_t is nan (p = 1)
    until a bot has its minimum sample: a 10-trade t from 6 day-clusters is not evidence."""
    from scipy import stats
    from core.validation import benjamini_hochberg
    bots = sorted(graded)
    p = np.array([float(stats.norm.sf(graded[b][2])) if graded[b][2] == graded[b][2] else 1.0 for b in bots])
    keep = benjamini_hochberg(p, q)
    out = {}
    for b, k, pb in zip(bots, keep, p):
        g, d, _ = graded[b]
        if g == "PROVEN" and not k:
            g = "UNCONFIRMED"
        out[b] = (g, f"{d} | family p={pb:.3f} {'passes' if k else 'fails'} BH q={q} of {len(bots)}")
    return out


def daily_returns(bot, shadow=False):
    """Daily returns of a bot's main or shadow book; a main book is cut at its circuit-breaker
    halt (afterwards it is flat by rule, not by strategy). None if there is no history."""
    from core.paths import bot_data_dir
    import json
    d = os.path.join(bot_data_dir(bot), "shadow") if shadow else bot_data_dir(bot)
    p = os.path.join(d, "equity.csv")
    if not os.path.exists(p):
        return None
    eq = pd.read_csv(p, parse_dates=["time"])
    if eq.empty:
        return None
    _, r = _daily(eq)
    sp = os.path.join(d, "state.json")
    halted = json.load(open(sp)).get("halted") if os.path.exists(sp) else None
    if halted and not shadow:
        try:
            r = r[r.index <= pd.Timestamp(str(halted)[:10])]
        except ValueError:
            pass
    return r


def twin_compare(new_r, parent_r, min_days=TWIN_MIN_DAYS):
    """Head-to-head on the same days: mean daily return difference (new - parent), NW t."""
    import statsmodels.api as sm
    if new_r is None or parent_r is None:
        return {"days": 0, "diff_bp": np.nan, "t": np.nan, "verdict": "NO DATA"}
    j = pd.concat([new_r.rename("a"), parent_r.rename("b")], axis=1, join="inner").dropna()
    n = len(j)
    dif = j["a"] - j["b"]
    if n < 10 or dif.std() == 0:
        return {"days": n, "diff_bp": round(float(dif.mean() * 1e4), 2) if n else np.nan, "t": np.nan, "verdict": "TOO EARLY"}
    m = sm.OLS(dif.values, np.ones(n)).fit(cov_type="HAC", cov_kwds={"maxlags": 5})
    t = float(m.tvalues[0])
    v = ("TOO EARLY" if n < min_days else "NEW BETTER" if t > TWIN_T else "NEW WORSE" if t < -TWIN_T
         else "NO DIFFERENCE")
    return {"days": n, "diff_bp": round(float(dif.mean() * 1e4), 2), "t": round(t, 2), "verdict": v}


def twins():
    """One row per (twin, parent, book) for every twin whose folder exists."""
    rows = []
    for new, parent in TWINS.items():
        if not os.path.exists(os.path.join(ROOT, "bots", new)):
            continue
        for shadow in (False, True):
            c = twin_compare(daily_returns(new, shadow), daily_returns(parent, shadow))
            rows.append({"bot": new, "parent": parent, "book": "shadow" if shadow else "main", **c})
    return pd.DataFrame(rows)


def grade_all():
    from core.paths import bot_data_dir
    import importlib.util
    out = {}
    base_path = os.path.join(bot_data_dir(BASELINE), "trades.csv")
    base_r = _r(pd.read_csv(base_path)) if os.path.exists(base_path) else pd.Series(dtype=float)
    btc = btc_hourly()
    for name in sorted(os.listdir(os.path.join(ROOT, "bots"))):
        f = os.path.join(ROOT, "bots", name, "bot.py")
        if not os.path.exists(f) or name == BASELINE:
            continue
        spec = importlib.util.spec_from_file_location(name, f)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        d = bot_data_dir(name)
        if mod.CONFIG.get("score_by", "trade") == "trade":
            p = os.path.join(d, "trades.csv")
            tr = pd.read_csv(p) if os.path.exists(p) else pd.DataFrame()
            a = trade_alpha(tr, btc) if len(tr) else (np.nan, np.nan)
            out[name] = (*grade_trades(_r(tr), base_r, a), a[1] if len(_r(tr)) >= MIN_TRADES else np.nan)
        else:
            p = os.path.join(d, "equity.csv")
            eq = pd.read_csv(p, parse_dates=["time"]) if os.path.exists(p) else pd.DataFrame()
            rets = _daily(eq)[1] if not eq.empty else pd.Series(dtype=float)
            at = equity_alpha(rets, btc)[1] if len(rets) >= MIN_DAYS else np.nan
            out[name] = (*grade_equity(eq, btc), at)
    return family_gate(out)


def promoted():
    return sorted(b for b, (g, _) in grade_all().items() if g == "PROVEN")


if __name__ == "__main__":
    G = grade_all()
    for b, (g, d) in G.items():
        print(f"{g:11s} {b:30s} {d}")
    print("promoted:", sorted(b for b, (g, _) in G.items() if g == "PROVEN") or "none")
    tw = twins()
    if len(tw):
        print(f"\nTwins (new rule vs its parent, same days; verdict needs {TWIN_MIN_DAYS} days):")
        print(tw.to_string(index=False))
