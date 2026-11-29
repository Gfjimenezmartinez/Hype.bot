"""Extreme-value stops for the bots that have alpha (b21, b8) -- ESE 4261 / Carmona POT (2026-11-28).

Read-only. The bots' own replayed SHADOW trades (same entries, same targets rule, same time
stop) are re-walked on 1h bars with four stop rules, decided before looking at any result:

  S0     the bot's own stop (validates the re-walk against the replay's R)
  EMP95  stop beyond the move the coin made against this side within the bot's holding
         period only 5% of the time, over the 730 days before entry (empirical quantile)
  EVT95  the same 95% level from a Generalized Pareto fit to the excesses over the 90th
         percentile (peaks over threshold) -- tests whether the fitted tail beats counting
  EVT99  the GPD at 99%: a wider stop, smaller size, fewer noise stop-outs

Adverse move over the horizon H (b21: 28 days, b8: 3 days), for a short:
max(high over the next H days) / close - 1; for a long: 1 - min(low) / close. Only windows
that ended before the entry are used. Stops are clipped to 1-35% (b8's own rule caps at 10%;
the EVT variants may go wider -- that is the point). Targets follow each bot's rule: b21 = 2R of
the new stop; b8 = its fitted reversal target, at least 0.5R of the new stop, and its ratchet
(lock 80% of the gain once 2.5% in favour). Fees and slippage as core/paper.py; funding not
booked. Results are in R (net / stop distance) and as daily P&L at 1% risk per trade.

Compared per variant: mean R (day-clustered CI), paired difference to S0, daily-P&L Sharpe,
CVaR_95 of daily P&L, mean/CVaR (what the alpha book's LP buys), both halves of the sample.

    python research/evt/evt_stops.py
"""
import os
import sys

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
LAB = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, LAB)
from core.paper import PERP_TAKER, SLIPPAGE  # noqa: E402

HOME = os.path.expanduser("~")
SOURCES = {"binance": (os.path.join(HOME, ".cryptobotslab", "replay_bn", "runs", "2026-11-28_0213"),
                       os.path.join(HOME, ".cryptobotslab", "replay_bn", "hist")),
           "hyperliquid": (os.path.join(HOME, ".cryptobotslab", "replay", "runs", "2026-11-27_2012"),
                           os.path.join(HOME, ".cryptobotslab", "replay", "hist"))}
BOTS = {"b21_weekly_rsi_short": {"H": 28, "target": "2R"},
        "b8_meanrevert": {"H": 3, "target": "fixed", "ratchet": (0.025, 0.80)}}
OUT = os.path.join(HERE, "out")
LOOKBACK_D, U_Q, BAND = 730, 0.90, (0.01, 0.35)
VARIANTS = ["S0", "EMP95", "EVT95", "EVT99"]


class Bars:
    def __init__(self, root):
        self.root, self.d, self.h = root, {}, {}

    def daily(self, c):
        if c not in self.d:
            p = os.path.join(self.root, f"{c}_1d.pkl")
            self.d[c] = pd.read_pickle(p) if os.path.exists(p) else None
        return self.d[c]

    def hourly(self, c):
        if c not in self.h:
            p = os.path.join(self.root, f"{c}_1h.pkl")
            self.h[c] = pd.read_pickle(p) if os.path.exists(p) else None
        return self.h[c]


def adverse(daily, side, H):
    """Per day t: the worst move against `side` over days t+1..t+H, from close t. Indexed by the
    day the window ENDS (t+H), so a lookup '< entry' only sees completed windows."""
    c = daily["c"]
    if side < 0:
        m = daily["h"][::-1].rolling(H, min_periods=H).max()[::-1].shift(-1)
        a = m / c - 1
    else:
        m = daily["l"][::-1].rolling(H, min_periods=H).min()[::-1].shift(-1)
        a = 1 - m / c
    a.index = a.index + pd.Timedelta(days=H + 1)
    return a.dropna()


def stop_distance(sample, kind):
    x = np.asarray(sample, float)
    x = x[np.isfinite(x)]
    if len(x) < 120:
        return None
    if kind == "EMP95":
        return float(np.quantile(x, 0.95))
    q = 0.95 if kind == "EVT95" else 0.99
    u = np.quantile(x, U_Q)
    y = x[x > u] - u
    if len(y) < 20:
        return None
    try:
        xi, _, sc = stats.genpareto.fit(y, floc=0)
    except Exception:
        return None
    return float(u + stats.genpareto.ppf((q - U_Q) / (1 - U_Q), xi, 0, sc))


def walk(h1, side, entry_t, px, stop, target, hold_h, ratchet=None):
    """Exit on 1h bars after entry (stop first; gap fills at the open; target; ratchet; time)."""
    bars = h1[(h1.index >= entry_t.floor("h")) & (h1.index < entry_t + pd.Timedelta(hours=hold_h))]
    entry = px * (1 + side * SLIPPAGE)
    risk = abs(px - stop)
    best = entry
    exit_px = None
    for o, h, l, c in bars[["o", "h", "l", "c"]].itertuples(index=False):
        fav, adv = (h, l) if side > 0 else (l, h)
        if (adv - stop) * side <= 0:
            exit_px = (o if (o - stop) * side < 0 else stop) * (1 - side * SLIPPAGE)
            break
        if target is not None and (fav - target) * side >= 0:
            exit_px = (o if (o - target) * side > 0 else target) * (1 - side * SLIPPAGE)
            break
        if (fav - best) * side > 0:
            best = fav
        if ratchet:
            gain = (best / entry - 1) * side
            if gain >= ratchet[0]:
                new = entry * (1 + side * ratchet[1] * gain)
                if (new - stop) * side > 0:
                    stop = new
    if exit_px is None:
        if bars.empty:
            return None
        exit_px = float(bars["c"].iloc[-1]) * (1 - side * SLIPPAGE)
    net = side * (exit_px - entry) - PERP_TAKER * (entry + exit_px)
    return net / risk


def run(venue, bot):
    run_dir, hist = SOURCES[venue]
    p = os.path.join(run_dir, bot, "shadow", "trades.csv")
    if not os.path.exists(p):
        return pd.DataFrame()
    tr = pd.read_csv(p, parse_dates=["entry_time", "exit_time"])
    tr = tr[tr.exit_reason != "replay end"]
    spec, B = BOTS[bot], Bars(hist)
    rows, adv_cache = [], {}
    for t in tr.itertuples():
        d, h1 = B.daily(t.coin), B.hourly(t.coin)
        if d is None or h1 is None:
            continue
        side = 1 if t.direction == "LONG" else -1
        px, s0, tg0 = float(t.entry_px), float(t.init_stop), pd.to_numeric(t.target, errors="coerce")
        key = (t.coin, side)
        if key not in adv_cache:
            adv_cache[key] = adverse(d, side, spec["H"])
        a = adv_cache[key]
        sample = a[(a.index < t.entry_time) & (a.index >= t.entry_time - pd.Timedelta(days=LOOKBACK_D))]
        hold_h = 24 * spec["H"]
        row = {"venue": venue, "bot": bot, "coin": t.coin, "side": side, "entry_time": t.entry_time,
               "replay_R": pd.to_numeric(t.r_multiple, errors="coerce")}
        for v in VARIANTS:
            if v == "S0":
                dist = abs(s0 / px - 1)
            else:
                dd = stop_distance(sample.values, v)
                dist = None if dd is None else float(np.clip(dd, *BAND))
            if dist is None:
                row[v] = np.nan
                continue
            stop = px * (1 - side * dist)
            if spec["target"] == "2R":
                target = px * (1 + side * 2 * dist)
            else:
                tp = abs(tg0 / px - 1) if tg0 == tg0 else 0.5 * dist
                target = px * (1 + side * max(tp, 0.5 * dist))
            row[v] = walk(h1, side, t.entry_time, px, stop, target, hold_h, spec.get("ratchet"))
            row[v + "_stop%"] = 100 * dist
        rows.append(row)
    return pd.DataFrame(rows)


def daily_pnl(x, col):
    """1% risk per trade, booked on the entry day (the R is known from the walk); returns per day."""
    s = (0.01 * x[col]).groupby(x.entry_time.dt.floor("D")).sum()
    return s.reindex(pd.date_range(s.index.min(), s.index.max(), freq="D"), fill_value=0.0)


def summarise(df):
    out = []
    for (venue, bot), x in df.groupby(["venue", "bot"]):
        x = x.dropna(subset=VARIANTS)
        if len(x) < 30:
            continue
        day = x.entry_time.dt.floor("D").factorize()[0]
        half = x.entry_time < x.entry_time.quantile(0.5)
        for v in VARIANTS:
            m = sm.OLS(x[v], np.ones(len(x))).fit(cov_type="cluster", cov_kwds={"groups": day})
            dif = x[v] - x["S0"]
            md = sm.OLS(dif, np.ones(len(x))).fit(cov_type="cluster", cov_kwds={"groups": day}) if v != "S0" else None
            dp = daily_pnl(x, v)
            q = np.quantile(dp, 0.05)
            cvar = -dp[dp <= q].mean()
            out.append({"venue": venue, "bot": bot, "variant": v, "trades": len(x),
                        "med_stop%": round(float(x[v + "_stop%"].median()), 2) if v + "_stop%" in x else np.nan,
                        "mean_R": round(float(x[v].mean()), 3), "t": round(float(m.tvalues.iloc[0]), 2),
                        "vs_S0_R": round(float(dif.mean()), 3) if md is not None else 0.0,
                        "vs_S0_t": round(float(md.tvalues.iloc[0]), 2) if md is not None else np.nan,
                        "R_1st_half": round(float(x[v][half].mean()), 3), "R_2nd_half": round(float(x[v][~half].mean()), 3),
                        "daily_sharpe": round(float(dp.mean() / dp.std() * np.sqrt(365)), 2),
                        "cvar95_daily%": round(100 * cvar, 3),
                        "mean_over_cvar": round(float(dp.mean() / cvar), 4) if cvar > 0 else np.nan,
                        "win%": round(100 * float((x[v] > 0).mean()), 1)})
    return pd.DataFrame(out)


def main():
    os.makedirs(OUT, exist_ok=True)
    df = pd.concat([run(v, b) for v in SOURCES for b in BOTS], ignore_index=True)
    df.to_csv(os.path.join(OUT, "evt_stops_trades.csv"), index=False)
    chk = df.dropna(subset=["S0", "replay_R"])
    for (v, b), x in chk.groupby(["venue", "bot"]):
        print(f"re-walk check {v} {b}: n={len(x)} corr(S0, replay R)={x.S0.corr(x.replay_R):.3f} "
              f"mean S0 {x.S0.mean():+.3f} vs replay {x.replay_R.mean():+.3f}")
    S = summarise(df)
    S.to_csv(os.path.join(OUT, "evt_stops_summary.csv"), index=False)
    pd.set_option("display.width", 250)
    print(S.to_string(index=False))


if __name__ == "__main__":
    main()
