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
BASELINE = "b0_random_baseline"


def _r(trades):
    return pd.to_numeric(trades.get("r_multiple", pd.Series(dtype=float)), errors="coerce").dropna()


def grade_trades(r, base_r):
    n = len(r)
    if n < 2:
        return "NOT YET", f"{n} closed trades (need {MIN_TRADES})"
    m, se = r.mean(), r.std(ddof=1) / math.sqrt(n)
    lo = m - 1.96 * se
    t = np.nan
    if len(base_r) > 1:
        t = (m - base_r.mean()) / math.sqrt(r.var(ddof=1) / n + base_r.var(ddof=1) / len(base_r))
    detail = f"n={n} mean {m:+.3f}R CI low {lo:+.3f} vs random t={t:.2f}"
    if n >= MIN_TRADES and lo > 0 and t == t and t > 1.65:
        return "PROVEN", detail
    return ("PROMISING" if m > 0 else "NOT YET"), detail


def grade_equity(eq):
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
    detail = f"{days}d Sharpe {sharpe:.2f} CI low {lo * 100:+.3f}%/d maxDD {dd:.1%}"
    if days >= MIN_DAYS and sharpe > MIN_SHARPE and lo > 0 and dd >= MAX_DD:
        return "PROVEN", detail
    return ("PROMISING" if sharpe > 0 else "NOT YET"), detail


def grade_all():
    from core.paths import bot_data_dir
    import importlib.util
    out = {}
    base_path = os.path.join(bot_data_dir(BASELINE), "trades.csv")
    base_r = _r(pd.read_csv(base_path)) if os.path.exists(base_path) else pd.Series(dtype=float)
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
            out[name] = grade_trades(_r(pd.read_csv(p)) if os.path.exists(p) else pd.Series(dtype=float), base_r)
        else:
            p = os.path.join(d, "equity.csv")
            out[name] = grade_equity(pd.read_csv(p, parse_dates=["time"]) if os.path.exists(p) else pd.DataFrame())
    return out


def promoted():
    return sorted(b for b, (g, _) in grade_all().items() if g == "PROVEN")


if __name__ == "__main__":
    for b, (g, d) in grade_all().items():
        print(f"{g:10s} {b:26s} {d}")
    print("promoted:", promoted() or "none")
