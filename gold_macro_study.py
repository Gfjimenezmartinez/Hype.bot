"""
Gold macro / political event study -- read-only, public data.

Crypto has ~3 midterms, ~3 presidential elections and ~130 CPI prints of
history, too few to say anything. Gold (and PAXG, which tracks it 1:1) has
decades. This study measures how gold -- with the S&P 500, dollar index,
10y yield, BTC and PAXG as comparison series -- behaves around:

  1. US elections (presidential + midterm, 1950-2024), split by OUTCOME:
     which party took the White House / House / Senate, unified vs divided
     government, whether control changed, and the 2026 setup specifically
     (midterm where the president's party lost both chambers: 1954, 1994,
     2006; and unified -> divided midterms: 1954, 1994, 2006, 2010, 2018, 2022).
  2. CPI and PPI release days (2000-2026), split hot / cool / inline.
  3. FOMC decision days (2000-2026), split hike / cut / hold, scheduled or not.
  4. Party regimes: calendar-year returns by government configuration,
     president's party and presidential-cycle year (1951+ SPX, 1972+ gold).

Data
  Yahoo daily: GC=F (gold front-month futures, 2000-08+), ^GSPC (1927+),
    DX-Y.NYB (1971+), ^TNX (10y yield, changes in bp), BTC-USD, PAXG-USD.
  Gold monthly average price 1833+ (datahub.io core/gold-prices) for the
    pre-2000 election and regime history (monthly resolution, post-1971).
  BLS public API v1 (no key): CPI-U NSA headline + core, PPI final demand
    (finished goods before 2014, when it was the headline index).
  Release / decision dates in macro_hist_*.csv (repo root):
    CPI, PPI   -- BLS news-release archive (bls.gov/bls/news-release/*.htm)
    FOMC       -- federalreserve.gov fomchistorical{YEAR}.htm 2000-2019,
                  Wikipedia "History of FOMC actions" 2020-2026 (+ changes)
    elections  -- party control after each election; 2026 = early AP results.

Method
  Event returns are log returns (yield: bp change). Elections use the
  election-day close as the base (results come after it, so 1d includes the
  reaction). Releases use the previous close (CPI/PPI print 08:30 ET before
  the open). Every group is compared against the same-horizon return from
  ALL days (bootstrap of random dates, two-sided p), and q-values apply
  Benjamini-Hochberg across every test in a table -- with this many groups,
  a lone p<0.05 is expected by chance.
  "Hot"/"cool" = the published YoY rate (1 decimal) rose / fell vs the prior
  month. There is no free consensus-forecast history, so this is a proxy for
  surprise, not the surprise itself.

Caveats printed with the results: GC=F is a rolled futures series; gold
futures settle 13:30 ET, BEFORE the 14:00 FOMC statement, so the gold
FOMC reaction mostly shows up on day 1 (the S&P and BTC catch it on day 0).

Usage: python gold_macro_study.py [--refresh] [--boot 10000]
Outputs: gold_macro_study_*.csv and gold_macro_study.md (repo root).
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
OUT = os.path.join(SUITE_DIR, "gold_macro_study")

YAHOO = {"GOLD": "GC=F", "SPX": "^GSPC", "DXY": "DX-Y.NYB", "US10Y": "^TNX",
         "BTC": "BTC-USD", "PAXG": "PAXG-USD"}
CRYPTO = {"BTC", "PAXG"}            # trade 7 days a week: horizons in calendar days
YIELD = {"US10Y"}                   # returns = change in bp, not log return
H = {"1d": 1, "1w": 5, "1m": 21, "3m": 63, "6m": 126, "1y": 252}
H_CAL = {1: 1, 5: 7, 21: 30, 63: 91, 126: 182, 252: 365}
H_MONTHLY = {"1m": 1, "3m": 3, "6m": 6, "1y": 12}
GOLD_MONTHLY_START = "1971-01"      # post Bretton-Woods; sensitivity: 1980+
BLS_SERIES = {"cpi": "CUUR0000SA0", "core_cpi": "CUUR0000SA0L1E",
              "ppi_fg": "WPUSOP3000", "ppi_fd": "WPUFD4"}
TODAY = pd.Timestamp.utcnow().tz_localize(None).normalize()


# ── data ─────────────────────────────────────────────────────
def _cache_path(name, ext="parquet"):
    os.makedirs(CACHE, exist_ok=True)
    return os.path.join(CACHE, f"goldmacro_{name}.{ext}")


def _fresh(path, hours):
    return os.path.exists(path) and time.time() - os.path.getmtime(path) < hours * 3600


def yahoo(name, refresh=False):
    path = _cache_path(name)
    if not refresh and _fresh(path, 12):
        return pd.read_parquet(path)["c"]
    import yfinance as yf
    h = yf.Ticker(YAHOO[name]).history(period="max", auto_adjust=False)
    s = h["Close"].astype(float)
    s.index = pd.to_datetime(s.index).tz_localize(None).normalize()
    s = s[~s.index.duplicated(keep="last")].dropna()
    s = s[s > 0] if name not in YIELD else s
    s.to_frame("c").to_parquet(path)
    return s


def gold_monthly(refresh=False):
    path = _cache_path("gold_monthly")
    if not refresh and _fresh(path, 24 * 7):
        return pd.read_parquet(path)["c"]
    r = None
    for url in ("https://raw.githubusercontent.com/datasets/gold-prices/main/data/monthly.csv",
                "https://datahub.io/core/gold-prices/r/monthly.csv"):
        try:
            r = requests.get(url, timeout=60)
            r.raise_for_status()
            break
        except Exception:
            r = None
    if r is None:
        raise RuntimeError("gold monthly history unavailable")
    df = pd.read_csv(io.StringIO(r.text))
    s = pd.Series(df["Price"].astype(float).values, index=pd.to_datetime(df["Date"]), name="c")
    s.to_frame("c").to_parquet(path)
    return s


def bls(refresh=False):
    """Monthly BLS index levels (NSA). API v1: <=10 years per request, 25 req/day."""
    path = _cache_path("bls", "json")
    if not refresh and _fresh(path, 24 * 7):
        raw = json.load(open(path))
    else:
        raw = {}
        for y0, y1 in ((1998, 2007), (2008, 2017), (2017, 2026)):
            r = requests.post("https://api.bls.gov/publicAPI/v1/timeseries/data/", timeout=60,
                              json={"seriesid": list(BLS_SERIES.values()),
                                    "startyear": str(y0), "endyear": str(y1)})
            r.raise_for_status()
            j = r.json()
            if j.get("status") != "REQUEST_SUCCEEDED":
                raise RuntimeError(f"BLS API: {j.get('message')}")
            for s in j["Results"]["series"]:
                for d in s["data"]:
                    if d["period"].startswith("M") and d["period"] != "M13" and d["value"] not in ("-", ""):
                        raw.setdefault(s["seriesID"], {})[f"{d['year']}-{d['period'][1:]}"] = float(d["value"])
            time.sleep(1)
        json.dump(raw, open(path, "w"))
    out = {}
    for key, sid in BLS_SERIES.items():
        s = pd.Series(raw.get(sid, {}))
        s.index = pd.PeriodIndex(s.index, freq="M")
        out[key] = s.sort_index()
    return out


# ── events ───────────────────────────────────────────────────
def election_date(y):
    for d in range(2, 9):                       # Tuesday after the first Monday
        if pd.Timestamp(y, 11, d).weekday() == 1:
            return pd.Timestamp(y, 11, d)


def load_elections():
    df = pd.read_csv(os.path.join(SUITE_DIR, "macro_hist_us_elections.csv"))
    df["date"] = df["year"].map(election_date)
    for c in ("president", "house", "senate"):
        df[f"{c}_before"] = df[f"{c}_after"].shift(1)
    df.loc[df.year == 1950, ["president_before", "house_before", "senate_before"]] = ["D", "D", "D"]
    df.loc[df.year == 2002, "senate_before"] = "D"          # Jeffords switch, June 2001

    def cfg(p, h, s):
        return f"unified_{p}" if p == h == s else "divided"

    df["config_before"] = [cfg(*r) for r in df[["president_before", "house_before", "senate_before"]].values]
    df["config_after"] = [cfg(*r) for r in df[["president_after", "house_after", "senate_after"]].values]
    for c in ("president", "house", "senate"):
        df[f"flip_{c}"] = df[f"{c}_after"] != df[f"{c}_before"]
    df["n_flips"] = df[["flip_president", "flip_house", "flip_senate"]].sum(axis=1)
    pp = df["president_before"]                 # party holding the White House going in
    df["wh_party_lost_chambers"] = (((df.house_before == pp) & (df.house_after != pp)).astype(int)
                                    + ((df.senate_before == pp) & (df.senate_after != pp)).astype(int))
    return df


ELECTION_GROUPS = {
    "all": lambda e: e.index == e.index,
    "presidential": lambda e: e.type == "P",
    "midterm": lambda e: e.type == "M",
    "result_unified_R": lambda e: e.config_after == "unified_R",
    "result_unified_D": lambda e: e.config_after == "unified_D",
    "result_divided": lambda e: e.config_after == "divided",
    "pres_won_R": lambda e: (e.type == "P") & (e.president_after == "R"),
    "pres_won_D": lambda e: (e.type == "P") & (e.president_after == "D"),
    "WH_changed_party": lambda e: (e.type == "P") & e.flip_president,
    "WH_kept_party": lambda e: (e.type == "P") & ~e.flip_president,
    "any_control_change": lambda e: e.n_flips > 0,
    "no_control_change": lambda e: e.n_flips == 0,
    "house_to_D": lambda e: e.flip_house & (e.house_after == "D"),
    "house_to_R": lambda e: e.flip_house & (e.house_after == "R"),
    "midterm_WH_party_lost_a_chamber": lambda e: (e.type == "M") & (e.wh_party_lost_chambers >= 1),
    "midterm_WH_party_lost_both (2026 setup)": lambda e: (e.type == "M") & (e.wh_party_lost_chambers == 2),
    "midterm_unified_to_divided (2026 setup)": lambda e: ((e.type == "M") & (e.config_before != "divided")
                                                         & (e.config_after == "divided")),
}


def load_dates(name):
    df = pd.read_csv(os.path.join(SUITE_DIR, f"macro_hist_{name}.csv"))
    return df


def classify_prints(dates, levels_by_ref):
    """hot / cool / inline from the change in the PUBLISHED (1-decimal) YoY rate."""
    labels = []
    for ref in dates["ref_month"]:
        p = pd.Period(ref, "M")
        s = levels_by_ref(p)
        try:
            y0 = round((s[p] / s[p - 12] - 1) * 100, 1)
            y1 = round((s[p - 1] / s[p - 13] - 1) * 100, 1)
            d = y0 - y1
            labels.append(("hot" if d > 0.05 else "cool" if d < -0.05 else "inline", y0, round(d, 1)))
        except KeyError:
            labels.append((None, np.nan, np.nan))
    return labels


# ── returns ──────────────────────────────────────────────────
def _steps(name, h):
    return H_CAL[h] if name in CRYPTO else h


def _ret(name, a, b):
    return (b - a) * 100 if name in YIELD else np.log(b / a)


def all_fwd(name, s, h):
    st = _steps(name, h)
    v = s.values
    return _ret(name, v[:-st], v[st:])


def event_ret(name, s, date, h, base="close_on"):
    """base='close_on': base = close ON the event day (or the last one before);
    base='prev_close': base = the close BEFORE the event day, end counted from the event day."""
    idx = s.index
    st = _steps(name, h)
    if base == "close_on":
        i0 = idx.searchsorted(date, side="right") - 1
        i1 = i0 + st
    else:
        i_ev = idx.searchsorted(date, side="left")      # first bar on/after the event
        i0, i1 = i_ev - 1, i_ev - 1 + st
    if i0 < 0 or i1 >= len(s) or (date - idx[i0]).days > 5:
        return np.nan
    return float(_ret(name, s.values[i0], s.values[i1]))


# ── stats ────────────────────────────────────────────────────
def boot_p(obs_mean, n, dist, rng, B):
    """two-sided p: how often a mean of n random-day returns is as far from the
    all-days mean as the event mean is."""
    if n == 0 or len(dist) < 50 or not np.isfinite(obs_mean):
        return np.nan
    means = dist[rng.integers(0, len(dist), size=(B, n))].mean(axis=1)
    mu = dist.mean()
    return float((np.abs(means - mu) >= abs(obs_mean - mu)).mean())


def bh_q(p):
    p = np.asarray(p, float)
    q = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    if ok.sum() == 0:
        return q
    pv = p[ok]
    order = np.argsort(pv)
    ranked = pv[order] * ok.sum() / (np.arange(ok.sum()) + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1].clip(max=1)
    out = np.empty_like(pv)
    out[order] = ranked
    q[ok] = out
    return q


# ── 1. elections ─────────────────────────────────────────────
def election_study(series, gmon, el, rng, B):
    hist = el[el.year < TODAY.year]              # the 2026 event is still unfolding
    rows = []
    for name, s in series.items():
        for _, e in hist.iterrows():
            if e.date < s.index[0]:
                continue
            for hl, h in H.items():
                rows.append(dict(series=name, year=e.year, type=e.type, horizon=hl,
                                 ret=event_ret(name, s, e.date, h, "close_on")))
    # monthly gold: base = October monthly average (month before the election)
    g = gmon[gmon.index >= GOLD_MONTHLY_START]
    for _, e in hist.iterrows():
        base = pd.Timestamp(e.year, 10, 1)
        if base not in g.index:
            continue
        i0 = g.index.get_loc(base)
        for hl, h in H_MONTHLY.items():
            if i0 + h < len(g):
                rows.append(dict(series="GOLD_monthly", year=e.year, type=e.type, horizon=hl,
                                 ret=float(np.log(g.iloc[i0 + h] / g.iloc[i0]))))
    ev = pd.DataFrame(rows).dropna(subset=["ret"])
    ev = ev.merge(el.drop(columns=["date", "type"]), on="year", how="left")

    out = []
    dists = {}
    for name in ev.series.unique():
        for hl in ev[ev.series == name].horizon.unique():
            if name == "GOLD_monthly":
                hm = H_MONTHLY[hl]
                v = g.values
                dist = np.log(v[hm:] / v[:-hm])
            else:
                dist = all_fwd(name, series[name], H[hl])
            dists[(name, hl)] = dist
            sub = ev[(ev.series == name) & (ev.horizon == hl)]
            elx = sub.set_index("year")
            for gname, fn in ELECTION_GROUPS.items():
                m = fn(elx)
                vals = elx.loc[np.asarray(m), "ret"].values
                if len(vals) == 0:
                    continue
                out.append(dict(series=name, group=gname, horizon=hl, n=len(vals),
                                years=" ".join(str(y) for y in elx.index[np.asarray(m)]),
                                mean=vals.mean(), median=np.median(vals), hit=(vals > 0).mean(),
                                min=vals.min(), max=vals.max(),
                                base_mean=dist.mean(), base_hit=(dist > 0).mean(),
                                p_boot=boot_p(vals.mean(), len(vals), dist, rng, B)))
    summ = pd.DataFrame(out)
    summ["q_bh"] = bh_q(summ["p_boot"])
    return ev, summ


# ── 2/3. releases + FOMC ─────────────────────────────────────
def release_study(series, events, rng, B):
    """events: DataFrame(date, event, label, ...extra). Day0 vs prev close, day1 = next
    day, 5d = prev close -> 5 bars after."""
    rows = []
    for name, s in series.items():
        idx, v = s.index, s.values
        for _, e in events.iterrows():
            i_ev = idx.searchsorted(e.date, side="left")
            if i_ev < 1 or i_ev + 5 >= len(s) or (idx[i_ev] - e.date).days > 3:
                continue
            d0 = _ret(name, v[i_ev - 1], v[i_ev])
            d1 = _ret(name, v[i_ev], v[i_ev + 1])
            st5 = 7 if name in CRYPTO else 5
            d5 = _ret(name, v[i_ev - 1], v[min(i_ev - 1 + st5, len(v) - 1)])
            rows.append(dict(series=name, date=e.date.date(), event=e.event, label=e.label,
                             label2=e.get("label2"), d0=d0, d1=d1, d0_d1=d0 + d1, d5=d5))
    ev = pd.DataFrame(rows)
    out = []
    for name, s in series.items():
        v = s.values
        r1 = _ret(name, v[:-1], v[1:])
        st5 = 7 if name in CRYPTO else 5
        r2 = _ret(name, v[:-2], v[2:])
        r5 = _ret(name, v[:-st5], v[st5:])
        base_rev = float((np.sign(r1[1:]) != np.sign(r1[:-1])).mean())
        for evname in ev.event.unique() if len(ev) else []:
            sub = ev[(ev.series == name) & (ev.event == evname)]
            groups = {"all": sub}
            for lab in sorted(sub.label.dropna().unique()):
                groups[lab] = sub[sub.label == lab]
            for lab in sorted(sub.label2.dropna().unique()):
                groups[lab] = sub[sub.label2 == lab]
            for gname, g in groups.items():
                if len(g) < 3:
                    continue
                d0, d1, d5, d01 = g.d0.values, g.d1.values, g.d5.values, g.d0_d1.values
                out.append(dict(
                    series=name, event=evname, group=gname, n=len(g),
                    first=str(g.date.min()), d0_mean=d0.mean(), d0_hit=(d0 > 0).mean(),
                    d0_p=boot_p(d0.mean(), len(d0), r1, rng, B),
                    abs_d0_vs_normal=np.abs(d0).mean() / np.abs(r1).mean(),
                    abs_p=boot_p(np.abs(d0).mean(), len(d0), np.abs(r1), rng, B),
                    d1_mean=d1.mean(), d0_d1_mean=d01.mean(),
                    d0_d1_p=boot_p(d01.mean(), len(d01), r2, rng, B),
                    reversal_rate=float((np.sign(d0) != np.sign(d1)).mean()), base_reversal=base_rev,
                    d5_mean=d5.mean(), d5_hit=(d5 > 0).mean(),
                    d5_p=boot_p(d5.mean(), len(d5), r5, rng, B)))
    summ = pd.DataFrame(out)
    if len(summ):
        allp = np.concatenate([summ.d0_p, summ.abs_p, summ.d0_d1_p, summ.d5_p])
        q = bh_q(allp).reshape(4, -1)
        summ["d0_q"], summ["abs_q"], summ["d0_d1_q"], summ["d5_q"] = q
    return ev, summ


# ── 4. regimes (calendar years) ──────────────────────────────
def regime_study(series, gmon, el, rng, B):
    gov = {}
    for _, e in el.iterrows():
        for y in (e.year + 1, e.year + 2):
            gov[y] = e
    yearly = {}
    s = series["SPX"]
    ye = s.groupby(s.index.year).last()
    yearly["SPX"] = np.log(ye / ye.shift(1)).dropna()
    gm = gmon[gmon.index >= GOLD_MONTHLY_START]
    dec = gm[gm.index.month == 12]
    yearly["GOLD_monthly"] = pd.Series(np.log(dec.values[1:] / dec.values[:-1]), index=dec.index.year[1:])
    rows, out = [], []
    for name, yr in yearly.items():
        for y, r in yr.items():
            if y not in gov or y > TODAY.year - 1:
                continue
            e = gov[y]
            rows.append(dict(series=name, year=y, ret=r, config=e.config_after,
                             president=e.president_after, cycle_year=(y - 1953) % 4 + 1,
                             since_1980=y >= 1980))
    df = pd.DataFrame(rows)
    for (name, era), sub in [((n, "all"), d) for n, d in df.groupby("series")] + \
                            [((n, "1980+"), d[d.since_1980]) for n, d in df.groupby("series")]:
        for dim in ("config", "president", "cycle_year"):
            vals_all = sub.ret.values
            for gval, g in sub.groupby(dim):
                x = g.ret.values
                rest = sub[sub[dim] != gval].ret.values
                obs = x.mean() - rest.mean()
                lab = sub[dim].values
                perm = np.empty(B // 5)
                for b in range(len(perm)):
                    pl = rng.permutation(lab)
                    perm[b] = vals_all[pl == gval].mean() - vals_all[pl != gval].mean()
                out.append(dict(series=name, era=era, dimension=dim, group=str(gval), n_years=len(x),
                                mean=x.mean(), median=np.median(x), hit=(x > 0).mean(),
                                rest_mean=rest.mean(), p_perm=float((np.abs(perm) >= abs(obs)).mean())))
    summ = pd.DataFrame(out)
    summ["q_bh"] = bh_q(summ["p_perm"])
    return df, summ


# ── now: the 2026 midterm ────────────────────────────────────
def now_section(series, gmon, el, elec_summary):
    e26 = el[el.year == 2026].iloc[0]
    rows = []
    for name, s in series.items():
        i0 = s.index.searchsorted(e26.date, side="right") - 1
        if i0 < 0:
            continue
        rows.append(dict(kind="realized_since_2026_midterm", series=name, horizon="so_far",
                         value=float(_ret(name, s.values[i0], s.values[-1])),
                         note=f"{s.index[i0].date()} -> {s.index[-1].date()}, "
                              f"{len(s) - 1 - i0} bars, last={s.values[-1]:.4g}"))
    for gname in ("midterm_WH_party_lost_both (2026 setup)", "midterm_unified_to_divided (2026 setup)",
                  "midterm"):
        for name in ("GOLD", "GOLD_monthly", "SPX", "BTC", "PAXG"):
            sub = elec_summary[(elec_summary.series == name) & (elec_summary.group == gname)]
            for _, r in sub.iterrows():
                last = series["GOLD"].values[-1] if name.startswith("GOLD") else \
                       (series[name].values[-1] if name in series else np.nan)
                rows.append(dict(kind=f"analog:{gname}", series=name, horizon=r.horizon, value=r["median"],
                                 note=f"n={r.n} ({r.years}) mean={r['mean']:+.2%} range "
                                      f"{r['min']:+.2%}..{r['max']:+.2%} hit={r.hit:.0%}; "
                                      f"all-days mean {r.base_mean:+.2%}; median applied to now -> "
                                      f"{last * np.exp(r['median']):.4g}"))
    return pd.DataFrame(rows)


# ── report ───────────────────────────────────────────────────
MIN_N_STAR = 3                      # never flag a group with fewer events than this


def pct(x, series=None):
    if pd.isna(x):
        return ""
    return f"{x:+.0f}bp" if series in YIELD else f"{x:+.2%}"


def build_report(el, elec_s, rel_s, reg_s, now):
    L = ["# Gold macro & political event study", "",
         f"Generated {pd.Timestamp.utcnow():%Y-%m-%d %H:%M} UTC by gold_macro_study.py. "
         "Gold applies directly to PAXG (tracks spot 1:1). `*` = p<0.10 vs random days, "
         "`**` = also BH-FDR q<0.10. Everything else is indistinguishable from an ordinary day "
         "at this sample size.", ""]

    def star(p, q, n=99):
        if n < MIN_N_STAR or pd.isna(p):
            return ""
        return "**" if (q is not None and q < 0.10) else ("*" if p < 0.10 else "")

    L += ["## 1. Elections -- gold (daily 2000+ and monthly 1972+), S&P 500 1950+", ""]
    groups = list(ELECTION_GROUPS)
    for name in ("GOLD", "GOLD_monthly", "SPX", "DXY", "BTC", "PAXG"):
        sub = elec_s[elec_s.series == name]
        if sub.empty:
            continue
        hz = [h for h in list(H) if h in sub.horizon.unique()]
        L += [f"### {name}", "", "| group | n | " + " | ".join(hz) + " |",
              "|---|---|" + "---|" * len(hz)]
        for gname in groups:
            g = sub[sub.group == gname].set_index("horizon")
            if g.empty:
                continue
            cells = []
            for h in hz:
                if h in g.index:
                    r = g.loc[h]
                    cells.append(f"{pct(r['median'], name)} ({r.hit:.0%}){star(r.p_boot, r.q_bh, r.n)}")
                else:
                    cells.append("")
            L.append(f"| {gname} | {int(g.n.max())} | " + " | ".join(cells) + " |")
        base = sub[sub.group == "all"].set_index("horizon")
        L.append("| _all days (baseline)_ | | " +
                 " | ".join(f"{pct(base.loc[h, 'base_mean'], name)} ({base.loc[h, 'base_hit']:.0%})"
                            if h in base.index else "" for h in hz) + " |")
        L += ["", "cells = median return (share of events up)", ""]

    L += ["## 2. CPI / PPI / FOMC days", "",
          "| series | event | group | n | day0 mean | day0 up | |day0| vs normal | day0+1 | reversal d0->d1 (base) | 5d mean |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for _, r in rel_s.iterrows():
        s_ = r.series
        L.append(f"| {s_} | {r.event} | {r.group} | {r.n} | {pct(r.d0_mean, s_)}{star(r.d0_p, r.d0_q)} | "
                 f"{r.d0_hit:.0%} | {r.abs_d0_vs_normal:.2f}x{star(r.abs_p, r.abs_q)} | "
                 f"{pct(r.d0_d1_mean, s_)}{star(r.d0_d1_p, r.d0_d1_q)} | {r.reversal_rate:.0%} ({r.base_reversal:.0%}) | "
                 f"{pct(r.d5_mean, s_)}{star(r.d5_p, r.d5_q)} |")
    L += ["", "Gold futures settle 13:30 ET, before the 14:00 FOMC statement: for GOLD read FOMC "
          "on `day0+1`. US10Y values are bp changes.", ""]

    L += ["## 3. Party regimes -- calendar-year returns", "",
          "| series | era | by | group | years | mean | median | up | rest mean | p |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for _, r in reg_s.iterrows():
        L.append(f"| {r.series} | {r.era} | {r.dimension} | {r.group} | {r.n_years} | {pct(r['mean'])} | "
                 f"{pct(r['median'])} | {r.hit:.0%} | {pct(r.rest_mean)} | {r.p_perm:.2f}{star(r.p_perm, r.q_bh)} |")
    L += ["", "cycle_year: 1 = inauguration year, 2 = midterm year, 3 = pre-election, 4 = election year. "
          "2027 is cycle year 3 under divided government (R president, D Congress).", ""]

    e26 = el[el.year == 2026].iloc[0]
    L += ["## 4. Now -- 2026 midterm", "",
          f"Result (early AP): House {e26.house_after}, Senate {e26.senate_after}, President "
          f"{e26.president_after} -> {e26.config_after}; White-House party lost "
          f"{e26.wh_party_lost_chambers} chamber(s). Closest history: 1954, 1994, 2006 "
          "(president's party lost both chambers).", "",
          "| kind | series | horizon | value | detail |", "|---|---|---|---|---|"]
    for _, r in now.iterrows():
        L.append(f"| {r.kind} | {r.series} | {r.horizon} | {pct(r.value, r.series)} | {r.note} |")
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--refresh", action="store_true", help="ignore the data cache")
    ap.add_argument("--boot", type=int, default=10000)
    a = ap.parse_args()
    rng = np.random.default_rng(11)

    print("=" * 72 + "\nGOLD MACRO & POLITICAL EVENT STUDY\n" + "=" * 72)
    series = {}
    for name in YAHOO:
        try:
            series[name] = yahoo(name, a.refresh)
            s = series[name]
            print(f"  {name:<6} {YAHOO[name]:<9} {s.index[0].date()} -> {s.index[-1].date()}  ({len(s)} bars)")
        except Exception as e:
            print(f"  {name:<6} unavailable: {e}")
    gmon = gold_monthly(a.refresh)
    print(f"  GOLD monthly avg {gmon.index[0]:%Y-%m} -> {gmon.index[-1]:%Y-%m} (study uses {GOLD_MONTHLY_START}+)")
    el = load_elections()

    # 1. elections
    elec_ev, elec_s = election_study(series, gmon, el, rng, a.boot)

    # 2/3. CPI / PPI / FOMC
    lv = bls(a.refresh)
    cpi = load_dates("cpi_release_dates")
    ppi = load_dates("ppi_release_dates")
    fomc = load_dates("fomc_decisions")
    c_lab = classify_prints(cpi, lambda p: lv["cpi"])
    cc_lab = classify_prints(cpi, lambda p: lv["core_cpi"])
    p_lab = classify_prints(ppi, lambda p: lv["ppi_fg"] if p < pd.Period("2014-01", "M") else lv["ppi_fd"])
    ev = [pd.DataFrame(dict(date=pd.to_datetime(cpi.release_date), event="CPI",
                            label=[x[0] for x in c_lab],
                            label2=[f"core_{x[0]}" if x[0] else None for x in cc_lab])),
          pd.DataFrame(dict(date=pd.to_datetime(ppi.release_date), event="PPI",
                            label=[x[0] for x in p_lab], label2=None)),
          pd.DataFrame(dict(date=pd.to_datetime(fomc.date), event="FOMC",
                            label=np.where(fomc.change_bp > 0, "hike",
                                           np.where(fomc.change_bp < 0, "cut", "hold")),
                            label2=np.where(fomc.scheduled == "Y", "scheduled", "unscheduled")))]
    events = pd.concat(ev, ignore_index=True)
    n_lab = events[events.event != "FOMC"].label.value_counts().to_dict()
    print(f"  events: {len(cpi)} CPI, {len(ppi)} PPI, {len(fomc)} FOMC; print labels {n_lab}")
    rel_ev, rel_s = release_study(series, events, rng, a.boot)

    # 4. regimes
    reg_df, reg_s = regime_study(series, gmon, el, rng, a.boot)

    now = now_section(series, gmon, el, elec_s)

    # save
    elec_ev.to_csv(f"{OUT}_elections_events.csv", index=False)
    elec_s.to_csv(f"{OUT}_elections_summary.csv", index=False)
    rel_ev.to_csv(f"{OUT}_releases_events.csv", index=False)
    rel_s.to_csv(f"{OUT}_releases_summary.csv", index=False)
    reg_s.to_csv(f"{OUT}_regimes.csv", index=False)
    now.to_csv(f"{OUT}_now.csv", index=False)
    rep = build_report(el, elec_s, rel_s, reg_s, now)
    with open(f"{OUT}.md", "w", encoding="utf-8") as f:
        f.write(rep)

    # console digest (what research_digest.py captures)
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 30)
    print("\n" + "-" * 72 + "\n1. ELECTIONS -- GOLD median return (share up) by outcome\n" + "-" * 72)
    for name in ("GOLD", "GOLD_monthly", "SPX"):
        sub = elec_s[elec_s.series == name]
        pv = sub.pivot_table(index="group", columns="horizon", values="median", sort=False)
        pv = pv[[h for h in H if h in pv.columns]]
        nn = sub.groupby("group", sort=False).n.max()
        print(f"\n  {name}")
        print((pv.map(lambda x: f"{x:+.2%}")).assign(n=nn).to_string())
    tested = elec_s[(elec_s.group != "all") & (elec_s.n >= MIN_N_STAR)]
    sig = tested[tested.p_boot < 0.10]
    print(f"\n  groups (n>={MIN_N_STAR}) with p<0.10 vs random days: {len(sig)} of {len(tested)} tests "
          f"(~{0.10 * len(tested):.0f} expected by chance); BH q<0.10: {(elec_s.q_bh < 0.10).sum()}")
    for _, r in sig.sort_values("p_boot").head(12).iterrows():
        s_ = r.series
        print(f"    {s_:<12} {r.group:<42} {r.horizon:>3}  median {pct(r['median'], s_)}  "
              f"mean {pct(r['mean'], s_)} vs {pct(r.base_mean, s_)}  n={r.n}  p={r.p_boot:.3f} q={r.q_bh:.2f}")

    print("\n" + "-" * 72 + "\n2. CPI / PPI / FOMC -- day-of (d0), d0+d1, 5d; |d0| vs a normal day\n" + "-" * 72)
    cols = ["series", "event", "group", "n", "d0_mean", "d0_hit", "d0_q", "abs_d0_vs_normal", "abs_q",
            "d0_d1_mean", "reversal_rate", "base_reversal", "d5_mean", "d5_q"]
    show = rel_s[rel_s.series.isin(["GOLD", "PAXG", "BTC", "SPX"])][cols].copy()
    for c in ("d0_mean", "d0_d1_mean", "d5_mean"):
        show[c] = show[c].map(lambda x: f"{x:+.2%}")
    for c in ("d0_hit", "reversal_rate", "base_reversal"):
        show[c] = show[c].map(lambda x: f"{x:.0%}")
    show["abs_d0_vs_normal"] = show["abs_d0_vs_normal"].map(lambda x: f"{x:.2f}x")
    show[["d0_q", "abs_q", "d5_q"]] = show[["d0_q", "abs_q", "d5_q"]].round(2)
    print(show.to_string(index=False))

    print("\n" + "-" * 72 + "\n3. PARTY REGIMES -- calendar-year returns\n" + "-" * 72)
    show = reg_s.copy()
    for c in ("mean", "median", "rest_mean"):
        show[c] = show[c].map(lambda x: f"{x:+.1%}")
    show["hit"] = show["hit"].map(lambda x: f"{x:.0%}")
    print(show.round(3).to_string(index=False))

    print("\n" + "-" * 72 + "\n4. NOW -- 2026 midterm (D took House + Senate, R president -> divided)\n" + "-" * 72)
    for _, r in now.iterrows():
        print(f"  {r.kind:<58} {r.series:<12} {r.horizon:>6}  {pct(r.value, r.series):>8}  {r.note}")
    print(f"\nSaved {OUT}.md and {OUT}_*.csv")


if __name__ == "__main__":
    main()
