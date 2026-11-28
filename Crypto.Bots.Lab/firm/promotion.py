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
Everything else is PROMISING (positive point estimate, not significant) or NOT YET.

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
BASELINE = "b0_random_baseline"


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


def grade_equity(eq, btc=None):
    if eq.empty:
        return "NOT YET", "no equity history"
    daily = eq.set_index("time")["equity"].astype(float).resample("1D").last().dropna()
    rets = daily.pct_change().dropna()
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
            out[name] = grade_trades(_r(tr), base_r, trade_alpha(tr, btc) if len(tr) else (np.nan, np.nan))
        else:
            p = os.path.join(d, "equity.csv")
            out[name] = grade_equity(pd.read_csv(p, parse_dates=["time"]) if os.path.exists(p) else pd.DataFrame(), btc)
    return out


def promoted():
    return sorted(b for b, (g, _) in grade_all().items() if g == "PROVEN")


if __name__ == "__main__":
    for b, (g, d) in grade_all().items():
        print(f"{g:10s} {b:26s} {d}")
    print("promoted:", promoted() or "none")
