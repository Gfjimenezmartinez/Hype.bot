"""
Limit-entry study on FILLED bot trades (2026-11-04) -- read-only, public Hyperliquid 1h candles.

Question (user, after the CASHCAT 11/2 short filled near the bottom of a
rally): would our real trades have done better resting a limit some
distance away instead of entering at the signal price -- and if so, how far?

Differs from entry_level_study.py (10/31), which replayed every signal incl.
gate-skipped ones and tested structure levels. Here: only trades that were
actually live-filled (PLACED / SL_ONLY / TP_FAILED, not adopted), and the
limit distance is measured in units the bot already sizes in:
  market        enter at the open of the first full 1h bar after the signal
  stop_f        limit at P0 + f * (SL - P0), f = fraction of the way to the stop
  atr_k         limit at P0 + k * ATR14(1h)
  split_f       half at market, half rests at stop_f (the tranche-2 idea, nearer)
  mae_qXX       walk-forward: limit at the XXth percentile of the adverse
                excursion (in stop fractions) of EARLIER completed trades only
Exits, fees, TTL, hold, worst-case same-bar handling: identical to
entry_level_study._simulate (SL, half TP1 / half TP2, 72h time stop).

Descriptive part: the distribution of adverse excursion (MAE) in the first
ORDER_TTL_H hours, split by whether the market-entry trade won or lost --
the adverse-selection test: a limit fills mostly on trades that keep going
against you, and skips the ones that work straight away.

Score: R per trade (fixed $ risk, so a nearer-stop fill = bigger size) AND
% return at fixed notional (same size, the sizing-free check). Paired vs
market, day-clustered bootstrap, BH across rules, split halves.

Usage: python limit_entry_study.py
"""
import glob
import os

import numpy as np
import pandas as pd

import entry_level_study as els
from monte_carlo_robustness import multiple_testing_correction

SUITE_DIR = els.SUITE_DIR
FILLED = {"PLACED", "SL_ONLY", "TP_FAILED"}
TTL = els.ORDER_TTL_H
STOP_FRACS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6)
ATR_KS = (0.25, 0.5, 1, 1.5)
SPLIT_FRACS = (0.2, 0.4)
MAE_QS = (0.25, 0.5, 0.75)
MAE_MIN_HISTORY = 30


def _trades():
    files = [f for f in glob.glob(os.path.join(SUITE_DIR, "logs_archive", "*", "live_orders_log*.csv"))
             if "manual" not in os.path.basename(f)] + [os.path.join(SUITE_DIR, "live_orders_log.csv")]
    d = pd.concat([pd.read_csv(f, low_memory=False) for f in files], ignore_index=True)
    d["ts"] = pd.to_datetime(d["timestamp"], format="mixed")
    d["coin"] = d["coin"].fillna(d["ticker"])
    for c in ("entry_price", "sl1", "tp1", "tp2"):
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d = d[(d["mode"] == "LIVE") & d.status.isin(FILLED) & d.coin.notna() & d.direction.isin(["LONG", "SHORT"])
          & d.strategy.isin(["meanrevert", "momentum"]) & (d.origin.fillna("bot_entry") != "adopted")
          & (d.entry_price > 0) & (d.sl1 > 0) & (d.tp1 > 0)]
    short = d.direction == "SHORT"
    sane = np.where(short, (d.sl1 > d.entry_price) & (d.tp1 < d.entry_price),
                    (d.sl1 < d.entry_price) & (d.tp1 > d.entry_price))
    return d[sane].sort_values("ts").drop_duplicates(["ts", "coin", "direction"]).reset_index(drop=True)


def _mae_frac(hi, lo, short, p0, sl, tp1, ttl):
    """Max adverse move in the first ttl bars as a fraction of the way to SL (cap 1), stopping at TP1."""
    worst = 0.0
    for i in range(min(ttl, len(hi))):
        adv = (hi[i] - p0) if short else (p0 - lo[i])
        worst = max(worst, adv / abs(sl - p0))
        if worst >= 1 or ((lo[i] <= tp1) if short else (hi[i] >= tp1)):
            break
    return min(worst, 1.0)


def run(tr, bars):
    base, rows = [], []
    for sid, s in tr.iterrows():
        h = bars.get(s.coin)
        if h is None:
            continue
        fut = h[h.index >= s.ts.ceil("h")]
        if len(fut) < els.HOLD_H + TTL:
            continue
        short = s.direction == "SHORT"
        p0 = fut.open.iloc[0]
        # keep the plan's geometry but re-anchor to P0 (the logged price is mid-bar)
        sl = p0 + (s.sl1 - s.entry_price)
        tp1 = p0 + (s.tp1 - s.entry_price)
        tp2 = p0 + (s.tp2 - s.entry_price) if np.isfinite(s.tp2) and s.tp2 > 0 else np.nan
        past = h[h.index + pd.Timedelta(hours=1) <= s.ts]
        trng = pd.concat([past.high - past.low, (past.high - past.close.shift()).abs(),
                          (past.low - past.close.shift()).abs()], axis=1).max(axis=1)
        atr = trng.tail(14).mean()
        hi, lo, cl = fut.high.values, fut.low.values, fut.close.values
        sgn = 1 if short else -1
        _, Rm, pm, _ = els._simulate(hi, lo, cl, short, None, p0, sl, tp1, tp2, TTL)
        base.append(dict(sid=sid, ts=s.ts, coin=s.coin, direction=s.direction, strategy=s.strategy, p0=p0,
                         stop_dist_pct=abs(sl / p0 - 1) * 100, atr_pct=atr / p0 * 100,
                         mae=_mae_frac(hi, lo, short, p0, sl, tp1, TTL), R_mkt=Rm, win=Rm > 0,
                         geo=(hi, lo, cl, short, p0, sl, tp1, tp2, sgn, atr)))
    b = pd.DataFrame(base)
    for _, t in b.iterrows():
        hi, lo, cl, short, p0, sl, tp1, tp2, sgn, atr = t.geo
        dist = abs(sl - p0)
        lv = {"market": None}
        for f in STOP_FRACS + SPLIT_FRACS:
            lv[f"stop_{f:g}"] = p0 + sgn * f * dist
        for k in ATR_KS:
            lv[f"atr_{k:g}"] = p0 + sgn * k * atr if np.isfinite(atr) and k * atr < els.MAX_FRAC_TO_STOP * dist else None
        hist = b[b.ts + pd.Timedelta(hours=TTL) <= t.ts].mae
        for q in MAE_QS:
            off = min(hist.quantile(q), els.MAX_FRAC_TO_STOP) if len(hist) >= MAE_MIN_HISTORY else None
            lv[f"mae_q{int(q * 100)}"] = p0 + sgn * off * dist if off and off > 0 else None
        res = {}
        for rule, level in lv.items():
            res[rule] = els._simulate(hi, lo, cl, short, level, p0, sl, tp1, tp2, TTL)
        for f in SPLIT_FRACS:   # half market + half limit, each leg sized to half the $ risk
            fm, Rmk, pmk, _ = res["market"]
            fl, Rl, pl, _ = res[f"stop_{f:g}"]
            res[f"split_{f:g}"] = (True, 0.5 * Rmk + 0.5 * Rl, 0.5 * pmk + 0.5 * pl, np.nan)
        for rule, (filled, R, pct, entry) in res.items():
            if rule.startswith("stop_") and float(rule[5:]) in SPLIT_FRACS and float(rule[5:]) not in STOP_FRACS:
                continue
            rows.append(dict(sid=t.sid, ts=t.ts, coin=t.coin, strategy=t.strategy, rule=rule,
                             used_level=lv.get(rule) is not None or rule.startswith("split"), filled=filled, R=R, pct=pct,
                             win_mkt=t.win))
    return b.drop(columns="geo"), pd.DataFrame(rows)


def describe(b):
    print(f"\n=== {len(b)} filled bot trades, {b.coin.nunique()} coins, {b.ts.min():%Y-%m-%d} -> {b.ts.max():%Y-%m-%d} "
          f"({(b.strategy == 'meanrevert').sum()} meanrevert / {(b.strategy == 'momentum').sum()} momentum)")
    print(f"market-entry replay: win rate {b.win.mean():.0%}, mean {b.R_mkt.mean():+.3f}R")
    print(f"median stop distance {b.stop_dist_pct.median():.2f}%  median ATR14(1h) {b.atr_pct.median():.2f}%  "
          f"-> stop = {(b.stop_dist_pct / b.atr_pct).median():.1f} ATR")
    qs = [0.1, 0.25, 0.5, 0.75, 0.9]
    t = pd.DataFrame({
        "all": b.mae.quantile(qs), "winners": b[b.win].mae.quantile(qs), "losers": b[~b.win].mae.quantile(qs),
        "all_%": (b.mae * b.stop_dist_pct).quantile(qs), "all_ATR": (b.mae * b.stop_dist_pct / b.atr_pct).quantile(qs)})
    t.index = [f"q{int(q * 100)}" for q in qs]
    print(f"\nadverse excursion in first {TTL}h before TP1 (fraction of the way to SL; % of price; ATRs):")
    print(t.round(2).to_string())
    print("\nadverse selection -- P(a limit at stop_f fills) for trades that WON vs LOST at market:")
    for f in STOP_FRACS:
        print(f"  stop_{f:g}: winners {(b[b.win].mae >= f).mean():5.0%}   losers {(b[~b.win].mae >= f).mean():5.0%}")


def report(res, label):
    R = res.pivot(index="sid", columns="rule", values="R")
    pct = res.pivot(index="sid", columns="rule", values="pct")
    meta = res[res.rule == "market"].set_index("sid")
    days = meta.ts.dt.floor("D")
    half = meta.ts < meta.ts.median()
    rules = [r for r in R.columns if r != "market"]
    rules = ["market"] + sorted(rules, key=lambda r: (r.split("_")[0], r))
    out, pv = [], []
    for rule in rules:
        sub = res[res.rule == rule]
        d = R[rule] - R["market"]
        dp = pct[rule] - pct["market"]
        ci, p = els._boot_ci(d.values, days) if rule != "market" else ((0, 0), 1.0)
        _, pp = els._boot_ci(dp.values, days) if rule != "market" else ((0, 0), 1.0)
        out.append(dict(rule=rule, level=sub.used_level.mean(), fill=sub.filled.mean(),
                        fill_if_mkt_won=sub[sub.win_mkt].filled.mean(), fill_if_mkt_lost=sub[~sub.win_mkt].filled.mean(),
                        R_per_trade=R[rule].mean(), vs_mkt_R=d.mean(), ci_lo=ci[0], ci_hi=ci[1], p_R=p,
                        h1=d[half].mean(), h2=d[~half].mean(), mr=d[meta.strategy == "meanrevert"].mean(),
                        mom=d[meta.strategy == "momentum"].mean(), vs_mkt_pct=dp.mean(), p_pct=pp))
        if rule != "market":
            pv.append(p)
    t = pd.DataFrame(out).set_index("rule")
    bh = multiple_testing_correction(pv, labels=rules[1:])
    t["q_bh"] = [np.nan] + list(bh["q_value"].values)
    print(f"\n=== {label}: {len(R)} trades, {days.nunique()} days")
    with pd.option_context("display.width", 260, "display.max_columns", 30):
        print(t.round(3).to_string())
    return t


def main():
    tr = _trades()
    print(f"{len(tr)} filled bot trades in the logs")
    bars = {}
    for c in sorted(tr.coin.unique()):
        try:
            bars[c] = els._candles(c)
        except Exception as e:
            print(f"  {c}: candle fetch failed ({e})")
    b, res = run(tr, bars)
    describe(b)
    report(res, "all filled trades")
    since = res[res.ts >= "2026-10-09T19:26"]
    if since.sid.nunique() >= 30:
        report(since, "clean epoch since 2026-10-09")
    cc = b[b.coin == "CASHCAT"]
    if len(cc):
        print("\nCASHCAT trades:")
        piv = res[res.coin == "CASHCAT"].pivot(index="sid", columns="rule", values="R")
        show = cc.set_index("sid")[["ts", "direction", "strategy", "p0", "mae", "R_mkt"]].join(
            piv[["stop_0.2", "stop_0.4", "split_0.4", "mae_q50"]])
        print(show.round(3).to_string())


if __name__ == "__main__":
    main()
