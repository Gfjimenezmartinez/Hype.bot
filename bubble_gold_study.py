"""
Bubble-pop study: how gold (and PAXG / BTC) behaved before, during and after
past speculative-bubble tops, compared with the 2026 AI sell-off -- plus a
forward forecast for gold. Read-only, public data (Yahoo + datahub gold).

Episodes (peak = highest close of the index in a window around the known top;
trough = lowest close within 3 years after it, or "so far" if in progress):
  Nifty Fifty 1973     S&P 500     gold: monthly averages only
  Japan 1989           Nikkei 225  gold: monthly
  Dot-com 2000         Nasdaq Comp gold: monthly before Sep 2000, daily after
  Credit/GFC 2007      S&P 500     gold daily
  Growth/crypto 2021   Nasdaq Comp gold daily; BTC
  AI 2026 (current)    Nasdaq Comp gold daily; BTC, PAXG, NVDA, SOX

Gold phases per episode: lead-up (12m into the peak), crash (peak -> trough),
aftermath (trough -> +1y, and peak -> +1y / +2y / +3y).

Forecast for gold from today (three independent methods):
  1. depth-aligned analogs: in each past episode, the day the index first fell
     as far below its peak as it is now -> gold over the next 1m/3m/6m/1y.
  2. event study, every Nasdaq bear-market entry since 1971 (first close
     >= 20% below the running high; one per cycle) -> forward gold + Nasdaq.
     Plus every time gold itself fell >= 25% below its 2-year high (monthly).
  3. neutral GARCH(1,1)-t on 10y of gold daily returns, zero drift, 20k paths.

Usage: python bubble_gold_study.py [--refresh] [--fig-dir DIR]
Outputs: bubble_gold_study_*.csv, bubble_gold_study.json, figures in --fig-dir.
"""
import argparse
import io
import json
import os
import time

import numpy as np
import pandas as pd
import requests

SUITE_DIR = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(SUITE_DIR, ".cache")
OUT = os.path.join(SUITE_DIR, "bubble_gold_study")
TICKERS = ["^IXIC", "^GSPC", "^N225", "^NDX", "^SOX", "NVDA", "CSCO", "GC=F", "BTC-USD", "PAXG-USD"]
GOLD_DAILY_FROM = pd.Timestamp("2000-09-01")
EPISODES = [  # name, index, search window for the peak, leader stock
    ("Nifty Fifty 1973", "^GSPC", "1972-10-01", "1973-03-31", None),
    ("Japan 1989", "^N225", "1989-10-01", "1990-02-28", None),
    ("Dot-com 2000", "^IXIC", "2000-01-01", "2000-04-30", "CSCO"),
    ("Credit/GFC 2007", "^GSPC", "2007-07-01", "2007-12-31", None),
    ("Growth/crypto 2021", "^IXIC", "2021-10-01", "2022-01-31", None),
    ("AI 2026 (now)", "^IXIC", "2026-06-01", "2026-11-30", "NVDA"),
]
CURRENT = "AI 2026 (now)"
HZ = {"1m": 30, "3m": 91, "6m": 182, "1y": 365}
TODAY = pd.Timestamp.utcnow().tz_localize(None).normalize()


# ── data ─────────────────────────────────────────────────────
def yahoo(t, refresh=False):
    os.makedirs(CACHE, exist_ok=True)
    path = os.path.join(CACHE, f"bubble_{t.replace('^', '_').replace('=', '_')}.parquet")
    if not refresh and os.path.exists(path) and time.time() - os.path.getmtime(path) < 12 * 3600:
        return pd.read_parquet(path)["c"]
    import yfinance as yf
    s = yf.Ticker(t).history(period="max", auto_adjust=True)["Close"].astype(float)
    s.index = pd.to_datetime(s.index).tz_localize(None).normalize()
    s = s[~s.index.duplicated(keep="last")].dropna()
    s = s[s > 0]
    s.to_frame("c").to_parquet(path)
    return s


def gold_monthly(gd, refresh=False):
    """monthly average gold (datahub, 1833+), extended with GC=F monthly means
    for any month datahub hasn't published yet. Indexed at the 15th of the month."""
    path = os.path.join(CACHE, "bubble_gold_monthly.parquet")
    if not refresh and os.path.exists(path) and time.time() - os.path.getmtime(path) < 7 * 86400:
        m = pd.read_parquet(path)["c"]
    else:
        r = requests.get("https://raw.githubusercontent.com/datasets/gold-prices/main/data/monthly.csv", timeout=60)
        r.raise_for_status()
        df = pd.read_csv(io.StringIO(r.text))
        m = pd.Series(df["Price"].astype(float).values, index=pd.to_datetime(df["Date"]))
        m.to_frame("c").to_parquet(path)
    ext = gd.resample("MS").mean()
    ext = ext[ext.index > m.index[-1]]
    m = pd.concat([m, ext])
    m.index = m.index + pd.Timedelta(days=14)
    return m[m.index >= "1968-01-01"]


class Gold:
    def __init__(self, daily, monthly):
        self.d, self.m = daily, monthly

    def px(self, date, daily_ok=True):
        if daily_ok and date >= GOLD_DAILY_FROM:
            i = self.d.index.searchsorted(date, side="right") - 1
            return float(self.d.iloc[max(i, 0)])
        per = self.m.index.to_period("M")                            # month containing `date`
        i = min(per.searchsorted(pd.Period(date, "M"), side="left"), len(self.m) - 1)
        return float(self.m.iloc[i])

    def ret(self, d0, d1):
        """daily when both ends are in the daily era, else monthly averages for both
        (never mixes a monthly average with a daily close)."""
        if d1 > TODAY + pd.Timedelta(days=1):
            return np.nan
        daily = d0 >= GOLD_DAILY_FROM
        return self.px(d1, daily) / self.px(d0, daily) - 1

    def res(self, d0):
        return "daily" if d0 >= GOLD_DAILY_FROM else "monthly avg"


def px_at(s, date):
    i = s.index.searchsorted(date, side="right") - 1
    return float(s.iloc[i]) if i >= 0 else np.nan


def ret_s(s, d0, d1):
    if d1 > s.index[-1] + pd.Timedelta(days=3) or d0 < s.index[0]:
        return np.nan
    return px_at(s, d1) / px_at(s, d0) - 1


# ── 1. episodes ──────────────────────────────────────────────
def episodes(data, gold):
    rows, paths = [], []
    for name, idx, w0, w1, leader in EPISODES:
        s = data[idx]
        P = s[w0:w1].idxmax()
        post = s[P: P + pd.Timedelta(days=3 * 365)]
        T = post.idxmin()
        live = name == CURRENT
        dd = s[T] / s[P] - 1
        rec = s[T:][s[T:] >= s[P]]
        r = dict(episode=name, index=idx, peak=P.date(), peak_level=s[P], trough=T.date(), trough_level=s[T],
                 index_drawdown=dd, days_peak_to_trough=(T - P).days, in_progress=live,
                 recovered=str(rec.index[0].date()) if len(rec) else "not yet",
                 index_1y_into_peak=ret_s(s, P - pd.Timedelta(days=365), P),
                 index_3y_into_peak=ret_s(s, P - pd.Timedelta(days=3 * 365), P),
                 gold_res=gold.res(P - pd.Timedelta(days=365)),
                 gold_leadup_12m=gold.ret(P - pd.Timedelta(days=365), P),
                 gold_leadup_6m=gold.ret(P - pd.Timedelta(days=182), P),
                 gold_peak_to_trough=gold.ret(P, T),
                 gold_trough_plus_1y=gold.ret(T, T + pd.Timedelta(days=365)),
                 gold_peak_plus_1y=gold.ret(P, P + pd.Timedelta(days=365)),
                 gold_peak_plus_2y=gold.ret(P, P + pd.Timedelta(days=730)),
                 gold_peak_plus_3y=gold.ret(P, P + pd.Timedelta(days=1095)),
                 index_peak_plus_1y=ret_s(s, P, P + pd.Timedelta(days=365)),
                 index_peak_plus_3y=ret_s(s, P, P + pd.Timedelta(days=1095)))
        if leader:
            ls = data[leader]
            r.update(leader=leader, leader_1y_into_peak=ret_s(ls, P - pd.Timedelta(days=365), P),
                     leader_peak_to_trough=ret_s(ls, P, T), leader_max_dd=float(ls[P:T].min() / ls[:P].tail(60).max() - 1))
        if P >= GOLD_DAILY_FROM:                              # daily co-movement in the crash
            g = np.log(gold.d).diff()
            x = np.log(s).diff()
            j = pd.concat([x, g], axis=1, keys=["i", "g"]).dropna()[P:T]
            j_up = pd.concat([x, g], axis=1, keys=["i", "g"]).dropna()[P - pd.Timedelta(days=365):P]
            r.update(corr_gold_index_crash=j.i.corr(j.g), corr_gold_index_leadup=j_up.i.corr(j_up.g),
                     gold_maxdd_in_crash=float((gold.d[P:T] / gold.d[P:T].cummax() - 1).min()))
        for extra in ("BTC-USD", "PAXG-USD"):
            if extra in data and data[extra].index[0] <= P - pd.Timedelta(days=365):
                r[f"{extra[:4].strip('-')}_leadup_12m"] = ret_s(data[extra], P - pd.Timedelta(days=365), P)
                r[f"{extra[:4].strip('-')}_peak_to_trough"] = ret_s(data[extra], P, T)
        rows.append(r)
        # aligned paths: calendar days from the peak, rebased to 100 at the peak
        for day in range(-365, 1096, 7):
            d = P + pd.Timedelta(days=day)
            if d > TODAY:
                break
            gv = gold.px(d, P >= GOLD_DAILY_FROM)
            paths.append(dict(episode=name, day=day, index=100 * px_at(s, d) / s[P],
                              gold=100 * gv / gold.px(P, P >= GOLD_DAILY_FROM)))
        # make sure the live path ends exactly today
        if live:
            paths.append(dict(episode=name, day=(s.index[-1] - P).days, index=100 * s.iloc[-1] / s[P],
                              gold=100 * gold.d.iloc[-1] / gold.px(P)))
    return pd.DataFrame(rows), pd.DataFrame(paths)


# ── 2a. depth-aligned analogs ────────────────────────────────
def depth_analogs(data, gold, ep):
    cur = ep[ep.episode == CURRENT].iloc[0]
    s = data[cur["index"]]
    depth = s.iloc[-1] / cur.peak_level - 1                 # index drawdown today
    rows = []
    for _, e in ep[ep.episode != CURRENT].iterrows():
        si = data[e["index"]]
        P = pd.Timestamp(e.peak)
        after = si[P:]
        hit = after[after / e.peak_level - 1 <= depth]
        if hit.empty:
            continue
        d0 = hit.index[0]
        r = dict(episode=e.episode, date_reached=d0.date(), days_after_peak=(d0 - P).days,
                 gold_res=gold.res(d0), gold_from_peak_to_then=gold.ret(P, d0))
        for k, h in HZ.items():
            d1 = d0 + pd.Timedelta(days=h)
            r[f"gold_{k}"] = gold.ret(d0, d1)
            r[f"index_{k}"] = ret_s(si, d0, d1)
        rows.append(r)
    return pd.DataFrame(rows), depth


# ── 2b. event studies ────────────────────────────────────────
def bear_entries(data, gold):
    s = data["^IXIC"]
    cm = s.cummax()
    dd = s / cm - 1
    rows, armed = [], True
    for i in range(1, len(s)):
        if dd.iloc[i] == 0:
            armed = True
        if armed and dd.iloc[i] <= -0.20 < dd.iloc[i - 1]:
            d0 = s.index[i]
            armed = False
            r = dict(date=d0.date(), nasdaq_peak=cm.index[cm == cm.iloc[i]][0].date(),
                     days_peak_to_entry=(d0 - cm.index[cm == cm.iloc[i]][0]).days, gold_res=gold.res(d0))
            for k, h in HZ.items():
                d1 = d0 + pd.Timedelta(days=h)
                r[f"gold_{k}"] = gold.ret(d0, d1)
                r[f"nasdaq_{k}"] = ret_s(s, d0, d1)
                r[f"nasdaq_minret_{k}"] = (s[d0:d1].min() / s[d0] - 1) if d1 <= s.index[-1] else np.nan
            rows.append(r)
    return pd.DataFrame(rows)


def gold_drawdown_events(gold, thresh=-0.25):
    m = gold.m[gold.m.index >= "1971-01-01"]
    hi = m.rolling(24, min_periods=6).max()
    dd = m / hi - 1
    rows, last = [], None
    for i in range(1, len(m)):
        if dd.iloc[i] <= thresh < dd.iloc[i - 1] and (last is None or (m.index[i] - last).days > 730):
            d0 = m.index[i]
            last = d0
            r = dict(month=d0.strftime("%Y-%m"), gold_dd_from_2y_high=dd.iloc[i])
            for k, h in (("3m", 3), ("6m", 6), ("1y", 12), ("2y", 24)):
                r[f"gold_{k}"] = m.iloc[i + h] / m.iloc[i] - 1 if i + h < len(m) else np.nan
            rows.append(r)
    return pd.DataFrame(rows), float(dd.iloc[-1])


# ── 2c. neutral GARCH forecast ───────────────────────────────
def garch_forecast(series, years=10, sims=20000, seed=3):
    from arch import arch_model
    r = 100 * np.log(series).diff().dropna()
    r = r[r.index >= r.index[-1] - pd.Timedelta(days=365 * years)]
    am = arch_model(r, mean="Zero", vol="GARCH", p=1, q=1, dist="t")
    res = am.fit(disp="off")
    fc = res.forecast(horizon=252, method="simulation", simulations=sims, reindex=False,
                      random_state=np.random.default_rng(seed))
    paths = fc.simulations.values[-1] / 100                # (sims, 252) daily log returns
    cum = np.cumsum(paths, axis=1)
    p0 = float(series.iloc[-1])
    out = []
    for k, h in (("1m", 21), ("3m", 63), ("6m", 126), ("1y", 252)):
        q = np.quantile(cum[:, h - 1], [0.05, 0.25, 0.5, 0.75, 0.95])
        out.append(dict(horizon=k, **{f"q{int(p * 100):02d}": p0 * np.exp(v) for p, v in
                                      zip((0.05, 0.25, 0.5, 0.75, 0.95), q)}))
    params = res.params
    persist = float(params["alpha[1]"] + params["beta[1]"])
    vol_now = float(np.sqrt(res.conditional_volatility.iloc[-1] ** 2) * np.sqrt(252))
    return pd.DataFrame(out), dict(nu=float(params["nu"]), persistence=persist, ann_vol_now_pct=vol_now,
                                   ann_vol_longrun_pct=float(np.sqrt(params["omega"] / max(1 - persist, 1e-6) * 252)))


# ── figures ──────────────────────────────────────────────────
def figures(paths, ep, data, gold, fc_gold, analogs, bears, fig_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(fig_dir, exist_ok=True)
    INK, MUTED, GRIDC = "#1b2330", "#6b7280", "#d9dee6"
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": MUTED, "axes.grid": True, "grid.color": GRIDC, "grid.linewidth": 0.6,
                         "xtick.color": MUTED, "ytick.color": MUTED, "axes.labelcolor": MUTED, "text.color": INK})
    COL = {"Nifty Fifty 1973": "#9aa5b1", "Japan 1989": "#b08bd6", "Dot-com 2000": "#eb6834",
           "Credit/GFC 2007": "#3a9e6f", "Growth/crypto 2021": "#2a78d6", CURRENT: "#111111"}

    fig, axs = plt.subplots(1, 2, figsize=(7.4, 3.2))
    for name, g in paths.groupby("episode", sort=False):
        lw = 2.4 if name == CURRENT else 1.2
        axs[0].plot(g.day / 30.4, g["index"], color=COL[name], lw=lw, label=name)
        axs[1].plot(g.day / 30.4, g["gold"], color=COL[name], lw=lw)
    for ax, t in zip(axs, ("Bubble index (peak = 100)", "Gold (index peak date = 100)")):
        ax.axvline(0, color=INK, lw=0.7)
        ax.axhline(100, color=MUTED, lw=0.6, ls=":")
        ax.set_title(t, fontsize=9, loc="left")
        ax.set_xlabel("months from the index peak")
        ax.set_xlim(-12, 36)
    fig.legend(fontsize=6.8, frameon=False, loc="upper center", ncol=6)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(os.path.join(fig_dir, "bubble_paths.png"), dpi=190)
    plt.close(fig)

    # zoom: -12m..+6m daily for the episodes with daily gold + current
    fig, axs = plt.subplots(1, 2, figsize=(7.4, 3.0))
    for name in ("Dot-com 2000", "Credit/GFC 2007", "Growth/crypto 2021", CURRENT):
        g = paths[(paths.episode == name) & (paths.day <= 200)]
        lw = 2.4 if name == CURRENT else 1.2
        axs[0].plot(g.day, g["index"], color=COL[name], lw=lw, label=name)
        axs[1].plot(g.day, g["gold"], color=COL[name], lw=lw)
    for ax, t in zip(axs, ("Index, first 6 months after the peak", "Gold, same window")):
        ax.axvline(0, color=INK, lw=0.7)
        ax.set_title(t, fontsize=9, loc="left")
        ax.set_xlabel("days from the index peak")
    axs[0].legend(fontsize=6.5, frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "bubble_zoom.png"), dpi=190)
    plt.close(fig)

    # gold forecast fan
    fig, ax = plt.subplots(figsize=(7.4, 2.9))
    hist = gold.d[gold.d.index >= TODAY - pd.Timedelta(days=500)]
    ax.plot(hist.index, hist.values, color=INK, lw=1.2, label="gold (GC=F)")
    x = [hist.index[-1]] + [hist.index[-1] + pd.Timedelta(days=d) for d in (30, 91, 182, 365)]
    p0 = hist.iloc[-1]
    q = lambda c: [p0] + list(fc_gold[c])
    ax.fill_between(x, q("q05"), q("q95"), color="#2a78d6", alpha=0.15, label="GARCH-t 90%")
    ax.fill_between(x, q("q25"), q("q75"), color="#2a78d6", alpha=0.3, label="GARCH-t 50%")
    ax.plot(x, q("q50"), color="#2a78d6", lw=1, ls="--")
    for col, lab, c in (("gold_", "depth analogs (median)", "#eb6834"),):
        med = [p0] + [p0 * (1 + analogs[f"gold_{k}"].median()) for k in HZ]
        ax.plot(x, med, color=c, lw=1.6, marker="o", ms=3, label=lab)
    med = [p0] + [p0 * (1 + bears[f"gold_{k}"].median()) for k in HZ]
    ax.plot(x, med, color="#3a9e6f", lw=1.6, marker="s", ms=3, label="Nasdaq bear entries (median)")
    ax.set_title("Gold: last 16 months and the 1-year forecast", fontsize=9, loc="left")
    ax.legend(fontsize=6.5, frameon=False, loc="lower left")
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "gold_forecast.png"), dpi=190)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description="Bubble-pop vs gold study")
    ap.add_argument("--refresh", action="store_true")
    ap.add_argument("--fig-dir", default=os.path.join(CACHE, "bubble_gold_figs"))
    a = ap.parse_args()

    data = {}
    for t in TICKERS:
        data[t] = yahoo(t, a.refresh)
    gold = Gold(data["GC=F"], gold_monthly(data["GC=F"], a.refresh))

    ep, paths = episodes(data, gold)
    analogs, depth = depth_analogs(data, gold, ep)
    bears = bear_entries(data, gold)
    gdd, gdd_now = gold_drawdown_events(gold)
    fc_gold, gparams = garch_forecast(data["GC=F"])
    fc_ndx, nparams = garch_forecast(data["^IXIC"])
    figures(paths, ep, data, gold, fc_gold, analogs, bears, a.fig_dir)

    ep.to_csv(f"{OUT}_episodes.csv", index=False)
    paths.to_csv(f"{OUT}_paths.csv", index=False)
    analogs.to_csv(f"{OUT}_depth_analogs.csv", index=False)
    bears.to_csv(f"{OUT}_nasdaq_bear_entries.csv", index=False)
    gdd.to_csv(f"{OUT}_gold_drawdown_events.csv", index=False)
    fc = pd.concat([fc_gold.assign(series="GOLD"), fc_ndx.assign(series="NASDAQ")])
    fc.to_csv(f"{OUT}_garch_forecast.csv", index=False)

    g = data["GC=F"]
    gpk = g[g.index >= "2025-06-01"].idxmax()
    now = dict(asof=str(TODAY.date()), nasdaq=float(data["^IXIC"].iloc[-1]), nasdaq_depth=depth,
               gold=float(g.iloc[-1]), gold_peak=float(g[gpk]), gold_peak_date=str(gpk.date()),
               gold_dd_from_peak=float(g.iloc[-1] / g[gpk] - 1), gold_monthly_dd_2y=gdd_now,
               gold_garch=gparams, nasdaq_garch=nparams,
               paxg=float(data["PAXG-USD"].iloc[-1]), btc=float(data["BTC-USD"].iloc[-1]),
               nvda=float(data["NVDA"].iloc[-1]), sox=float(data["^SOX"].iloc[-1]))
    for tk in ("NVDA", "^SOX", "^NDX", "BTC-USD", "PAXG-USD"):
        s = data[tk]
        pk = s[s.index >= "2025-01-01"].idxmax()
        now[f"{tk}_peak"] = [str(pk.date()), float(s[pk]), float(s.iloc[-1] / s[pk] - 1)]
    json.dump(now, open(f"{OUT}.json", "w"), indent=1, default=str)

    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 40)
    fmt = lambda df: df.map(lambda v: f"{v:+.1%}" if isinstance(v, float) and abs(v) < 20 else v)
    print("=" * 80 + "\nBUBBLE POPS vs GOLD\n" + "=" * 80)
    print(fmt(ep.T).to_string(header=False) if False else fmt(ep).T.to_string())
    print(f"\nDEPTH-ALIGNED ANALOGS (index first {depth:+.1%} below its peak, like today):")
    print(fmt(analogs).to_string(index=False))
    print("\nNASDAQ BEAR-MARKET ENTRIES since 1971 (first close 20% below the running high):")
    print(fmt(bears).to_string(index=False))
    num = bears.select_dtypes("number").drop(columns=["days_peak_to_entry"])
    print("  medians:", {c: f"{num[c].median():+.1%}" for c in num.columns})
    print(f"\nGOLD >=25% BELOW ITS 2-YEAR HIGH (monthly avg; now {gdd_now:+.1%}):")
    print(fmt(gdd).to_string(index=False))
    print("\nGARCH(1,1)-t neutral forecast, gold:", {k: round(v, 3) for k, v in gparams.items()})
    print(fc_gold.round(0).to_string(index=False))
    print("Nasdaq:", {k: round(v, 3) for k, v in nparams.items()})
    print(fc_ndx.round(0).to_string(index=False))
    print("\nNOW:", json.dumps(now, default=str))
    print(f"\nSaved {OUT}_*.csv, {OUT}.json, figures -> {a.fig_dir}")


if __name__ == "__main__":
    main()
