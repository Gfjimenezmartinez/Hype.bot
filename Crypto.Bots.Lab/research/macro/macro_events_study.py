"""Do BTC/ETH trade differently around US macro releases? (2026-11-29, for a macro-event bot.)
Read-only. Binance 1h bars 2022-01 -> 2026-11 (~/.cryptobotslab/replay_bn/hist).

Events (research/macro/data/, from the BLS release archive and the Fed / FOMC history):
  NFP   jobs report        08:30 ET     ~58 since 2022
  CPI   consumer prices    08:30 ET     ~58
  FOMC  rate decision      14:00 ET     ~39 (scheduled meetings only; 2024-11-07 was a Thursday)
Anchor A = the open of the hour bar holding the release (08:00 ET / 14:00 ET), DST-aware.

Rules -- fixed before any result; returns net of a round trip (2 x (0.045% taker + 0.02%)),
on the BTC+ETH average so each event counts once:
  PRE       long from A-24h to A                  (pre-announcement drift)
  DAY       long from A to A+24h                  (event-day direction)
  FOLLOW6   at A+2h take the side of the A->A+2h move, hold 6h   (negative mean = fade wins)
  FOLLOW24  the same, hold 24h
3 event types x 4 rules = 12 tests. Baseline for each: the same rule at the same clock time on
the same weekday, on days at least 2 days from ANY event. p = two-sided bootstrap (how often n
random baseline days average as far from the baseline mean as the events do); Benjamini-
Hochberg q across the 12. Also shown, not tested: |A->A+24h| move vs baseline (event volatility).

A rule earns a bot only if: q < 0.10, its event mean is > 0 net of costs (or < 0 for a fade),
and the sign holds in BOTH halves of the sample and for BTC and ETH separately.

    python research/macro/macro_events_study.py
"""
import os
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
HIST = os.path.join(os.path.expanduser("~"), ".cryptobotslab", "replay_bn", "hist")
OUT = os.path.join(HERE, "out")
ET = ZoneInfo("America/New_York")
COST = 2 * (0.00045 + 0.0002)
START = "2022-01-03"
B = 20000
RULES = ["PRE", "DAY", "FOLLOW6", "FOLLOW24"]


def events():
    d = os.path.join(HERE, "data")
    nfp = pd.read_csv(os.path.join(d, "nfp_release_dates.csv"))["release_date"]
    cpi = pd.read_csv(os.path.join(d, "cpi_release_dates.csv"))["release_date"]
    f = pd.read_csv(os.path.join(d, "fomc_decisions.csv"))
    fomc = f.loc[f["scheduled"] == "Y", "date"]
    rows = [(x, "NFP", 8) for x in nfp] + [(x, "CPI", 8) for x in cpi] + [(x, "FOMC", 14) for x in fomc]
    out = []
    for day, kind, hour in rows:
        local = pd.Timestamp(day).replace(hour=hour).tz_localize(ET)
        out.append({"kind": kind, "date": pd.Timestamp(day), "A": local.tz_convert("UTC").tz_localize(None)})
    e = pd.DataFrame(out)
    return e[e["date"] >= START].reset_index(drop=True)


def prices():
    o = {c: pd.read_pickle(os.path.join(HIST, f"{c}_1h.pkl"))["o"] for c in ("BTC", "ETH")}
    return pd.DataFrame(o).dropna()


def rule_returns(P, anchors):
    """DataFrame indexed like anchors: per-coin and basket net returns of each rule."""
    def px(t):
        return P.reindex(t)
    A = pd.DatetimeIndex(anchors)
    h = pd.Timedelta(hours=1)
    pA, pre0, d24 = px(A).values, px(A - 24 * h).values, px(A + 24 * h).values
    p2, p8, p26 = px(A + 2 * h).values, px(A + 8 * h).values, px(A + 26 * h).values
    first = np.sign(p2 / pA - 1)
    res = {"PRE": pA / pre0 - 1 - COST, "DAY": d24 / pA - 1 - COST,
           "FOLLOW6": first * (p8 / p2 - 1) - COST, "FOLLOW24": first * (p26 / p2 - 1) - COST,
           "ABS24": np.abs(d24 / pA - 1)}
    out = {}
    for k, v in res.items():
        for i, c in enumerate(P.columns):
            out[f"{k}_{c}"] = v[:, i]
        out[k] = np.nanmean(v, axis=1)
    return pd.DataFrame(out, index=A)


def baseline_anchors(P, e, kind_rows):
    """Same weekday and ET clock time as this event type, >= 2 days from any event."""
    hour = 14 if kind_rows["kind"].iloc[0] == "FOMC" else 8
    wds = set(kind_rows["date"].dt.weekday)
    days = pd.date_range(START, P.index[-1].normalize() - pd.Timedelta(days=2), freq="D")
    ev_days = e["date"].values
    keep = []
    for d in days:
        if d.weekday() not in wds:
            continue
        if np.min(np.abs((ev_days - np.datetime64(d)) / np.timedelta64(1, "D"))) < 2:
            continue
        keep.append(pd.Timestamp(d).replace(hour=hour).tz_localize(ET).tz_convert("UTC").tz_localize(None))
    return keep


def boot_p(ev, base, rng):
    ev, base = ev[np.isfinite(ev)], base[np.isfinite(base)]
    n = len(ev)
    draws = rng.choice(base, size=(B, n), replace=True).mean(axis=1)
    dev = abs(ev.mean() - base.mean())
    return float(np.mean(np.abs(draws - base.mean()) >= dev))


def bh(p):
    p = np.asarray(p)
    o = np.argsort(p)
    q = np.empty(len(p))
    q[o] = np.minimum.accumulate((p[o] * len(p) / np.arange(1, len(p) + 1))[::-1])[::-1]
    return np.minimum(q, 1)


def main():
    os.makedirs(OUT, exist_ok=True)
    rng = np.random.default_rng(7)
    P, e = prices(), events()
    rows, per_event = [], []
    for kind, g in e.groupby("kind"):
        R = rule_returns(P, g["A"]).assign(kind=kind, date=g["date"].values)
        Bs = rule_returns(P, baseline_anchors(P, e, g))
        per_event.append(R)
        mid = R["date"].quantile(0.5)
        for r in RULES:
            ev = R[r].values
            rows.append({"kind": kind, "rule": r, "n": int(np.isfinite(ev).sum()),
                         "event_mean_%": 100 * np.nanmean(ev), "base_mean_%": 100 * np.nanmean(Bs[r]),
                         "hit_%": 100 * np.nanmean(ev > 0), "p": boot_p(ev, Bs[r].values, rng),
                         "half1_%": 100 * np.nanmean(R.loc[R.date < mid, r]),
                         "half2_%": 100 * np.nanmean(R.loc[R.date >= mid, r]),
                         "BTC_%": 100 * np.nanmean(R[f"{r}_BTC"]), "ETH_%": 100 * np.nanmean(R[f"{r}_ETH"])})
        print(f"{kind}: n={len(g)}  |move A->A+24h| event {100 * np.nanmean(R['ABS24']):.2f}% vs normal "
              f"{100 * np.nanmean(Bs['ABS24']):.2f}%  (x{np.nanmean(R['ABS24']) / np.nanmean(Bs['ABS24']):.2f})")
    S = pd.DataFrame(rows)
    S["q"] = bh(S["p"].values)

    def verdict(x):
        sign = np.sign(x["event_mean_%"])
        same = all(np.sign(x[k]) == sign for k in ("half1_%", "half2_%", "BTC_%", "ETH_%"))
        return "BOT" if x["q"] < 0.10 and same and sign != 0 else ("consistent, not significant" if same else "")
    S["verdict"] = S.apply(verdict, axis=1)
    S = S.round(3)
    S.to_csv(os.path.join(OUT, "macro_events_summary.csv"), index=False)
    pd.concat(per_event).to_csv(os.path.join(OUT, "macro_events_per_event.csv"))
    pd.set_option("display.width", 250)
    print(S.to_string(index=False))


if __name__ == "__main__":
    main()
