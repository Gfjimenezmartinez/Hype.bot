"""
Part 5 research pack -- twelve follow-up studies plus a Dec 2026 / early-2027 outlook.
Read-only: public market data + the bot's own trade log (current epoch only,
since data_epochs.CLEAN_DATA_START). Each section is independent; one failing
section is reported and skipped, it never stops the others.

  1  CPI playbook          PAXG / BTC hourly (Binance) around CPI prints, by core hot/cool
  2  PAXG as diversifier   rolling correlation with BTC and the Nasdaq, hedge switch
  3  Exit tuning           replay of every main-book trade on 5m bars: partial take-profits
  4  Meanrevert autopsy    where the meanrevert losses come from
  5  Crypto in Nasdaq sell-offs  2018-2026 episodes, betas, recovery, lead-lag
  6  Funding extremes      Hyperliquid funding percentile -> next-week return
  7  Liquidation cascades  4h crashes: how far they extend, where they stop, rebound
  8  Token unlocks         abnormal return around past unlocks; upcoming for our coins
  9  Gold drivers          dollar and 10y yield vs gold; what led past gold lows
  10 Rate-cut cycles       gold / S&P / Nasdaq / BTC after first and emergency cuts
  11 Year 3 of the cycle   presidential year 3 (2027), split government, BTC
  12 Forecast scorecard    registry of published forecasts + backtest of the range method
  O  Outlook               Dec/Jan seasonality, BTC 4-year-cycle alignment, GARCH ranges

Usage: python part5_research_pack.py [--only 1 3 O] [--fig-dir DIR]
Outputs: part5_*.csv, part5.json (repo root), figures in --fig-dir.
"""
import argparse
import json
import os
import re
import time
import traceback
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests

SUITE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(SUITE, ".cache")
OUT = os.path.join(SUITE, "part5")
ASSETS = ["BTC", "ETH", "SOL", "XRP", "HYPE", "ZEC", "PAXG"]
YAHOO = {"BTC": "BTC-USD", "ETH": "ETH-USD", "SOL": "SOL-USD", "XRP": "XRP-USD", "ZEC": "ZEC-USD",
         "PAXG": "PAXG-USD", "HYPE": "HYPE32196-USD", "NASDAQ": "^IXIC", "SPX": "^GSPC", "GOLD": "GC=F",
         "DXY": "DX-Y.NYB", "US10Y": "^TNX", "NDX": "^NDX"}
COST_RT = 2 * (0.00045 + 0.0002)        # taker fee + slippage, both sides (same as fomc_fade_study)
TODAY = pd.Timestamp.utcnow().tz_localize(None).normalize()
RNG = np.random.default_rng(5)
os.makedirs(CACHE, exist_ok=True)


# ── data helpers ─────────────────────────────────────────────
def yahoo(name, hours=12):
    t = YAHOO.get(name, name)
    path = os.path.join(CACHE, f"p5_{re.sub(r'[^A-Za-z0-9]', '_', t)}.parquet")
    if os.path.exists(path) and time.time() - os.path.getmtime(path) < hours * 3600:
        return pd.read_parquet(path)["c"]
    import yfinance as yf
    s = yf.Ticker(t).history(period="max", auto_adjust=True)["Close"].astype(float)
    s.index = pd.to_datetime(s.index).tz_localize(None).normalize()
    s = s[~s.index.duplicated(keep="last")].dropna()
    s = s[s > 0]
    if len(s):
        s.to_frame("c").to_parquet(path)
    return s


def crypto_daily(a):
    s = None
    try:
        s = yahoo(a)
    except Exception:
        pass
    if s is None or len(s) < 300:                     # HYPE: Yahoo id unstable -> Hyperliquid daily
        import data_loader as dl
        df = dl.fetch_ohlcv(f"{a}/USDC:USDC", 900)
        s = df["close"].astype(float)
        s.index = pd.to_datetime(s.index).tz_localize(None).normalize()
    return s


def binance_1h(sym, start="2019-09-01"):
    path = os.path.join(CACHE, f"p5_binance_{sym}_1h.parquet")
    if os.path.exists(path) and time.time() - os.path.getmtime(path) < 12 * 3600:
        return pd.read_parquet(path)
    rows, t = [], int(pd.Timestamp(start).timestamp() * 1000)
    while True:
        batch = None
        for host in ("https://api.binance.com", "https://data-api.binance.vision"):
            try:
                r = requests.get(f"{host}/api/v3/klines", timeout=30,
                                 params={"symbol": sym, "interval": "1h", "startTime": t, "limit": 1000})
                r.raise_for_status()
                batch = r.json()
                break
            except Exception:
                continue
        if not batch:
            break
        rows += batch
        if len(batch) < 1000:
            break
        t = batch[-1][0] + 3600_000
    df = pd.DataFrame(rows, columns=list("tohlcv") + ["ct", "qv", "n", "tb", "tq", "x"])
    df.index = pd.to_datetime(df["t"], unit="ms")
    df = df[["o", "h", "l", "c"]].astype(float)
    df = df[~df.index.duplicated()]
    df.to_parquet(path)
    return df


def garch_q(series, horizons, sims=20000, years=4):
    from arch import arch_model
    r = 100 * np.log(series).diff().dropna()
    r = r[r.index >= r.index[-1] - pd.Timedelta(days=365 * years)]
    res = arch_model(r, mean="Zero", vol="GARCH", p=1, q=1, dist="t").fit(disp="off")
    H = max(horizons.values())
    fc = res.forecast(horizon=H, method="simulation", simulations=sims, reindex=False,
                      random_state=np.random.default_rng(9))
    cum = np.cumsum(fc.simulations.values[-1] / 100, axis=1)
    p0 = float(series.iloc[-1])
    out = {}
    for k, h in horizons.items():
        q = np.quantile(cum[:, h - 1], [0.05, 0.25, 0.5, 0.75, 0.95])
        out[k] = [p0 * np.exp(v) for v in q]
    return out


def tstat(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return float(x.mean() / (x.std(ddof=1) / np.sqrt(len(x)))) if len(x) > 2 and x.std() > 0 else np.nan


def boot_p(obs, n, pool, B=10000):
    pool = np.asarray(pool, float)
    pool = pool[np.isfinite(pool)]
    if n < 2 or len(pool) < 30:
        return np.nan
    m = pool[RNG.integers(0, len(pool), size=(B, n))].mean(1)
    return float((np.abs(m - pool.mean()) >= abs(obs - pool.mean())).mean())


R = {}          # json results


# ── 1. CPI playbook ──────────────────────────────────────────
def s1_cpi():
    import gold_macro_study as gm
    cpi = pd.read_csv(os.path.join(SUITE, "macro_hist_cpi_release_dates.csv"))
    lv = gm.bls()
    head = gm.classify_prints(cpi, lambda p: lv["cpi"])
    core = gm.classify_prints(cpi, lambda p: lv["core_cpi"])
    cpi["head"] = [x[0] for x in head]
    cpi["core"] = [x[0] for x in core]
    cpi["core_yoy"] = [x[1] for x in core]
    ny = ZoneInfo("America/New_York")
    cpi["rel_utc"] = [datetime(*map(int, d.split("-")), 8, 30, tzinfo=ny).astimezone(timezone.utc).replace(tzinfo=None)
                      for d in cpi.release_date]
    rows = []
    for sym, name in (("PAXGUSDT", "PAXG"), ("BTCUSDT", "BTC")):
        k = binance_1h(sym)
        o, c = k["o"], k["c"]
        for _, e in cpi[cpi.rel_utc >= k.index[0] + pd.Timedelta(days=2)].iterrows():
            rel = pd.Timestamp(e.rel_utc)
            hb = rel.floor("h")                      # bar containing the release
            if hb not in k.index or hb + pd.Timedelta(hours=121) > k.index[-1]:
                continue
            pre = float(o.loc[hb - pd.Timedelta(hours=1)]) if hb - pd.Timedelta(hours=1) in k.index else np.nan
            entry_t = hb + pd.Timedelta(hours=1)    # first full bar after the print (~30 min later)
            entry = float(o.loc[entry_t])
            r = dict(asset=name, date=e.release_date, core=e.core, head=e["head"],
                     first_30m=entry / pre - 1 if pre else np.nan)
            for lab, h in (("6h", 6), ("24h", 24), ("5d", 120)):
                t1 = entry_t + pd.Timedelta(hours=h - 1)
                r[f"ret_{lab}"] = float(c.loc[t1]) / entry - 1 if t1 in c.index else np.nan
            rows.append(r)
    ev = pd.DataFrame(rows)
    # baseline: same entry hour on every non-CPI day
    base = {}
    for sym, name in (("PAXGUSDT", "PAXG"), ("BTCUSDT", "BTC")):
        k = binance_1h(sym)
        b = {}
        for lab, h in (("6h", 6), ("24h", 24), ("5d", 120)):
            fwd = k["c"].shift(-(h - 1)) / k["o"] - 1
            hrs = fwd[(fwd.index.hour.isin([13, 14])) & (fwd.index >= "2019-10-01")]
            b[lab] = hrs.dropna().values
        base[name] = b
    summ = []
    for (a, grp), g in list(ev.groupby(["asset", "core"])) + [((a, "all"), g) for a, g in ev.groupby("asset")]:
        for lab in ("6h", "24h", "5d"):
            x = g[f"ret_{lab}"].dropna().values
            for side, sgn in (("long", 1), ("short", -1)):
                net = sgn * x - COST_RT
                summ.append(dict(asset=a, core=grp, hold=lab, side=side, n=len(x), mean_net=net.mean(),
                                 hit=(net > 0).mean(), t=tstat(net), total=net.sum(),
                                 first_30m=g.first_30m.mean(),
                                 p_vs_random=boot_p(x.mean(), len(x), base[a][lab])))
    summ = pd.DataFrame(summ)
    # stability by year for the headline rule
    rule = ev[(ev.asset == "PAXG") & (ev.core == "cool")].copy()
    rule["year"] = rule.date.str[:4]
    by_year = rule.groupby("year").agg(n=("ret_24h", "size"), mean_24h=("ret_24h", "mean"),
                                       hit_24h=("ret_24h", lambda s: (s - COST_RT > 0).mean()))
    ev.to_csv(f"{OUT}_1_cpi_events.csv", index=False)
    summ.to_csv(f"{OUT}_1_cpi_summary.csv", index=False)
    by_year.to_csv(f"{OUT}_1_cpi_paxg_cool_by_year.csv")
    last = cpi.iloc[-1]
    R["1"] = dict(n_prints=int(ev[ev.asset == "PAXG"].shape[0]), last_print=last.release_date,
                  last_core_yoy=last.core_yoy, last_core_label=last.core)
    return summ


# ── 2. PAXG as a diversifier ─────────────────────────────────
def s2_paxg():
    p, b, n = crypto_daily("PAXG"), crypto_daily("BTC"), yahoo("NASDAQ")
    rp, rb = np.log(p).diff(), np.log(b).diff()
    d = pd.concat([rp, rb], axis=1, keys=["paxg", "btc"]).dropna()
    rn = np.log(n).diff()
    dn = pd.concat([rp, rn], axis=1, keys=["paxg", "ndx"]).dropna()
    c_b = d.paxg.rolling(60).corr(d.btc)
    c_n = dn.paxg.rolling(60).corr(dn.ndx)
    # hedge test: weekly returns, regime known at the start of the week
    w = pd.concat([np.log(p).resample("W").last().diff(), np.log(b).resample("W").last().diff()],
                  axis=1, keys=["paxg", "btc"]).dropna()
    w["corr_prev"] = c_b.resample("W").last().shift(1)
    worst = w[w.btc <= w.btc.quantile(0.15)]
    rows = []
    for lab, m in (("corr60 < 0", worst.corr_prev < 0), ("0 <= corr60 < 0.3", (worst.corr_prev >= 0) & (worst.corr_prev < 0.3)),
                   ("corr60 >= 0.3", worst.corr_prev >= 0.3)):
        g = worst[m]
        rows.append(dict(regime=lab, n_weeks=len(g), btc_mean=g.btc.mean(), paxg_mean=g.paxg.mean(),
                         paxg_up=(g.paxg > 0).mean(), offset_ratio=-g.paxg.mean() / g.btc.mean() if len(g) else np.nan))
    tab = pd.DataFrame(rows)
    tab.to_csv(f"{OUT}_2_paxg_hedge.csv", index=False)
    roll = pd.concat([c_b, c_n], axis=1, keys=["corr60_btc", "corr60_nasdaq"])
    roll.to_csv(f"{OUT}_2_paxg_rolling_corr.csv")
    R["2"] = dict(corr60_btc_now=float(c_b.dropna().iloc[-1]), corr60_ndx_now=float(c_n.dropna().iloc[-1]),
                  share_days_corr_btc_neg=float((c_b.dropna() < 0).mean()),
                  corr_btc_full=float(d.paxg.corr(d.btc)), corr60_btc_min=float(c_b.min()), corr60_btc_max=float(c_b.max()),
                  paxg_vol_60d=float(rp.tail(60).std() * np.sqrt(365)), since=str(d.index[0].date()))
    return tab, roll


# ── 3 + 4. trades: exit tuning and meanrevert autopsy ────────
def load_trades():
    from data_epochs import CLEAN_DATA_START
    t = pd.read_csv(os.path.join(SUITE, "main_trades_log.csv"))
    t["opened"] = pd.to_datetime(t.opened_utc)
    t["closed"] = pd.to_datetime(t.closed_utc)
    t = t[t.opened >= pd.Timestamp(CLEAN_DATA_START)]
    f = lambda pat, s: (float(m.group(1)) if (m := re.search(pat, str(s))) else np.nan)
    t["mfe"] = t.setup.map(lambda s: f(r"MFE ([\d.]+)%", s))
    t["mae"] = t.setup.map(lambda s: f(r"MAE ([\d.]+)%", s))
    t["conviction"] = t.setup.map(lambda s: f(r"conviction ([\d.]+)", s))
    t["regime"] = t.setup.map(lambda s: (m.group(1).strip() if (m := re.search(r"regime ([^;]+)", str(s))) else "n/a"))
    t["tranche2"] = t.setup.str.contains("tranche 2 FILLED", na=False)
    t["sgn"] = np.where(t.direction.str.upper().str.startswith("LONG"), 1, -1)
    t["ret"] = t.sgn * (t.exit_px / t.entry_px - 1)
    return t


def s3_exits():
    import data_loader as dl
    t = load_trades()
    m = t[(t.book == "main") & t.entry_px.notna() & t.exit_px.notna()].copy()
    paths = {}
    for k in m.key.unique():
        try:
            df = dl.fetch_intraday(f"{k}/USDC:USDC", "5m")
            df.index = pd.to_datetime(df.index).tz_localize(None) if df.index.tz is not None else pd.to_datetime(df.index)
            paths[k] = df
        except Exception as e:
            print(f"   5m bars unavailable for {k}: {e}")
    rows = []
    for _, r in m.iterrows():
        df = paths.get(r.key)
        if df is None:
            continue
        w = df[(df.index >= r.opened.floor("5min")) & (df.index <= r.closed)]
        if w.empty:
            continue
        fav = (w.high / r.entry_px - 1) if r.sgn == 1 else (1 - w.low / r.entry_px)
        adv_back = (w.low <= r.entry_px) if r.sgn == 1 else (w.high >= r.entry_px)
        notional = r["size"] * r.entry_px
        row = dict(trade_id=r.trade_id, key=r.key, strategy=r.strategy, dir=r.direction, pnl=r.pnl,
                   ret=r.ret, notional=notional, mfe_path=float(fav.max()))
        for x in (0.01, 0.015, 0.02, 0.025, 0.03):
            hit = fav[fav >= x]
            if hit.empty:
                row[f"d_partial_{x}"] = 0.0
                row[f"d_partial_be_{x}"] = 0.0
                continue
            t_hit = hit.index[0]
            d1 = 0.5 * notional * (x - r.ret)                       # half closed at +x instead of the real exit
            back = adv_back[adv_back.index > t_hit]
            d2 = d1
            if back.any() and r.ret < 0.0:   # price came back to entry: the rest is stopped at breakeven --
                d2 = d1 + 0.5 * notional * (0 - r.ret)   # saves losers, but also cuts short winners that dipped
            elif back.any():
                d2 = d1 + 0.5 * notional * (0 - r.ret)
            row[f"d_partial_{x}"] = d1
            row[f"d_partial_be_{x}"] = d2
        rows.append(row)
    sim = pd.DataFrame(rows)
    res = []
    for x in (0.01, 0.015, 0.02, 0.025, 0.03):
        for v, lab in ((f"d_partial_{x}", "half off at +x, rest unchanged"),
                       (f"d_partial_be_{x}", "half off at +x, rest stop to breakeven")):
            d = sim[v]
            res.append(dict(take_profit=x, variant=lab, trades_touched=int((d != 0).sum()), n=len(sim),
                            pnl_actual=sim.pnl.sum(), pnl_change=d.sum(), pnl_new=sim.pnl.sum() + d.sum(),
                            winners_hurt=int(((d < 0)).sum()), losers_helped=int(((d > 0)).sum())))
    res = pd.DataFrame(res)
    # where do losers peak?
    los = sim[sim.pnl < 0]
    R["3"] = dict(n_replayed=len(sim), n_main=len(m), pnl_actual=float(sim.pnl.sum()),
                  losers=len(los), losers_mfe_median=float(los.mfe_path.median()),
                  losers_mfe_ge_1pct=int((los.mfe_path >= 0.01).sum()), losers_mfe_ge_2pct=int((los.mfe_path >= 0.02).sum()),
                  winners_mfe_median=float(sim[sim.pnl > 0].mfe_path.median()))
    sim.to_csv(f"{OUT}_3_exit_replay.csv", index=False)
    res.to_csv(f"{OUT}_3_exit_variants.csv", index=False)
    return res, sim


def s4_meanrevert():
    t = load_trades()
    t["hour"] = t.opened.dt.hour
    t["session"] = pd.cut(t.hour, [-1, 7, 13, 20, 24], labels=["Asia 00-07", "Europe 08-13", "US 14-20", "Late 21-23"])
    t["conv_bin"] = pd.cut(t.conviction, [0, 0.6, 0.8, 1.01], labels=["<0.6", "0.6-0.8", ">=0.8"])
    t["hold_bin"] = pd.cut(t.hours_open, [0, 6, 24, 72, 1e4], labels=["<6h", "6-24h", "24-72h", ">72h"])
    out = []
    for strat in ("meanrevert", "momentum"):
        g = t[(t.book == "main") & (t.strategy == strat)]
        for dim in ("key", "direction", "regime", "conv_bin", "session", "hold_bin", "tranche2", "exit_type"):
            for val, h in g.groupby(dim, observed=True):
                out.append(dict(strategy=strat, dim=dim, value=str(val), n=len(h), pnl=h.pnl.sum(),
                                win=(h.pnl > 0).mean(), avg_r=h.r_multiple.mean(), fees=h.fees.sum()))
    out = pd.DataFrame(out)
    out.to_csv(f"{OUT}_4_strategy_breakdown.csv", index=False)
    mr = t[(t.book == "main") & (t.strategy == "meanrevert")]
    mo = t[(t.book == "main") & (t.strategy == "momentum")]
    R["4"] = dict(mr_n=len(mr), mr_pnl=float(mr.pnl.sum()), mr_win=float((mr.pnl > 0).mean()),
                  mr_avg_win=float(mr[mr.pnl > 0].pnl.mean()), mr_avg_loss=float(mr[mr.pnl < 0].pnl.mean()),
                  mr_avg_r=float(mr.r_multiple.mean()), mr_fees=float(mr.fees.sum()),
                  mo_n=len(mo), mo_pnl=float(mo.pnl.sum()), mo_win=float((mo.pnl > 0).mean()),
                  mo_avg_win=float(mo[mo.pnl > 0].pnl.mean()), mo_avg_loss=float(mo[mo.pnl < 0].pnl.mean()),
                  mr_tranche2_n=int(mr.tranche2.sum()), mr_tranche2_pnl=float(mr[mr.tranche2].pnl.sum()),
                  mr_long_pnl=float(mr[mr.sgn == 1].pnl.sum()), mr_short_pnl=float(mr[mr.sgn == -1].pnl.sum()),
                  mr_long_n=int((mr.sgn == 1).sum()), mr_short_n=int((mr.sgn == -1).sum()))
    return out


# ── 5. crypto during Nasdaq sell-offs ────────────────────────
def nasdaq_episodes(s, thresh=-0.10, start="2018-01-01"):
    s = s[s.index >= start]
    cm = s.cummax()
    dd = s / cm - 1
    eps, in_ep = [], False
    for d, v in dd.items():
        if not in_ep and v <= thresh:
            in_ep, pk = True, cm.index[(cm == cm.loc[d])][0]
        if in_ep and v == 0:
            seg = s[pk:d]
            eps.append((pk, seg.idxmin(), d))
            in_ep = False
    if in_ep:
        seg = s[pk:]
        eps.append((pk, seg.idxmin(), None))
    return eps


def s5_crypto_nasdaq():
    n = yahoo("NASDAQ")
    px = {a: crypto_daily(a) for a in ASSETS}
    rows = []
    for pk, tr, rec in nasdaq_episodes(n):
        base = dict(peak=pk.date(), trough=tr.date(), recovered=rec.date() if rec is not None else "not yet",
                    nasdaq_dd=n[tr] / n[pk] - 1, days=(tr - pk).days)
        for a, s in px.items():
            if s.index[0] > pk - pd.Timedelta(days=30):
                continue
            def at(d):
                return float(s.iloc[s.index.searchsorted(d, side="right") - 1])
            j = pd.concat([np.log(s).diff(), np.log(n).diff()], axis=1, keys=["c", "n"]).dropna()[pk:tr]
            beta = float(np.cov(j.c, j.n)[0, 1] / j.n.var()) if len(j) > 10 else np.nan
            rebound = at(tr + pd.Timedelta(days=90)) / at(tr) - 1 if tr + pd.Timedelta(days=90) <= s.index[-1] else np.nan
            own_pk = s[pk - pd.Timedelta(days=200): tr].idxmax()
            rows.append(dict(**base, asset=a, ret_peak_to_trough=at(tr) / at(pk) - 1, beta_in_selloff=beta,
                             rebound_90d=rebound, own_peak=own_pk.date(), own_peak_lead_days=(pk - own_pk).days,
                             own_dd_from_own_peak=at(tr) / s[own_pk] - 1))
    ep = pd.DataFrame(rows)
    ep.to_csv(f"{OUT}_5_nasdaq_selloffs.csv", index=False)
    # lead-lag: does BTC lead the Nasdaq? (daily, Nasdaq trading days, 2021+)
    j = pd.concat([np.log(px["BTC"]).diff(), np.log(n).diff()], axis=1, keys=["btc", "ndx"]).dropna()
    j = j[j.index >= "2021-01-01"]
    ll = {lag: float(j.btc.shift(lag).corr(j.ndx)) for lag in range(-5, 6)}
    # weekly too
    wk = pd.concat([np.log(px["BTC"]).resample("W").last().diff(), np.log(n).resample("W").last().diff()],
                   axis=1, keys=["btc", "ndx"]).dropna()
    wk = wk[wk.index >= "2021-01-01"]
    llw = {lag: float(wk.btc.shift(lag).corr(wk.ndx)) for lag in range(-4, 5)}
    R["5"] = dict(leadlag_daily=ll, leadlag_weekly=llw,
                  corr_btc_ndx_90d=float(j.tail(90).btc.corr(j.tail(90).ndx)),
                  corr_btc_ndx_2y=float(j.tail(500).btc.corr(j.tail(500).ndx)))
    return ep


# ── 6. funding extremes ──────────────────────────────────────
def s6_funding():
    import data_loader as dl
    rows, now = [], {}
    for a in ASSETS:
        try:
            f = dl.fetch_funding_history(f"{a}/USDC:USDC", days=730)
            p = dl.fetch_ohlcv(f"{a}/USDC:USDC", 900)["close"]
        except Exception as e:
            print(f"   funding {a}: {e}")
            continue
        f.index = pd.to_datetime(f.index).tz_localize(None).normalize() if getattr(f.index, "tz", None) else pd.to_datetime(f.index).normalize()
        p.index = pd.to_datetime(p.index).tz_localize(None).normalize() if getattr(p.index, "tz", None) else pd.to_datetime(p.index).normalize()
        fa = (f * 24 * 365).rename("fund_ann")
        f7 = fa.rolling(3).mean()
        pct = f7.rolling(180, min_periods=60).apply(lambda x: (x[:-1] < x[-1]).mean(), raw=True)
        d = pd.concat([fa, f7.rename("fund3"), pct.rename("pct"), p.rename("px")], axis=1).dropna()
        d["fwd7"] = d.px.shift(-7) / d.px - 1
        d["asset"] = a
        rows.append(d)
        now[a] = dict(fund_ann_3d=float(f7.dropna().iloc[-1]), pct_180d=float(pct.dropna().iloc[-1]))
    d = pd.concat(rows)
    d["bucket"] = pd.cut(d.pct, [-0.01, 0.1, 0.9, 1.01], labels=["bottom 10% (shorts crowded)", "middle", "top 10% (longs crowded)"])
    # non-overlapping: sample every 7th day per asset
    dd = d.groupby("asset", group_keys=False).apply(lambda g: g.iloc[::7])
    out = []
    for (b), g in dd.groupby("bucket", observed=True):
        out.append(dict(asset="ALL", bucket=b, n=g.fwd7.notna().sum(), fwd7_mean=g.fwd7.mean(), fwd7_median=g.fwd7.median(),
                        up=(g.fwd7 > 0).mean(), t=tstat(g.fwd7)))
    for (a, b), g in dd.groupby(["asset", "bucket"], observed=True):
        out.append(dict(asset=a, bucket=b, n=g.fwd7.notna().sum(), fwd7_mean=g.fwd7.mean(), fwd7_median=g.fwd7.median(),
                        up=(g.fwd7 > 0).mean(), t=tstat(g.fwd7)))
    out = pd.DataFrame(out)
    out.to_csv(f"{OUT}_6_funding.csv", index=False)
    R["6"] = dict(now=now, base_fwd7=float(dd.fwd7.mean()))
    return out


# ── 7. liquidation cascades ──────────────────────────────────
def s7_cascades():
    import data_loader as dl
    rows = []
    for a in ("BTC", "ETH", "SOL", "XRP", "HYPE", "ZEC"):
        try:
            h = dl.fetch_intraday_full_history(f"{a}/USDC:USDC", "1h", since_days_ago=730)
        except Exception as e:
            print(f"   1h {a}: {e}")
            continue
        h.index = pd.to_datetime(h.index).tz_localize(None) if getattr(h.index, "tz", None) else pd.to_datetime(h.index)
        c, lo, hi = h.close, h.low, h.high
        r4 = np.log(c).diff(4)
        sd = np.log(c).diff().rolling(24 * 30).std() * 2          # 4h sd from 30d of hourly returns
        z = r4 / sd
        atr = (hi - lo).rolling(24 * 14).mean() * np.sqrt(24)     # ~daily range
        last = None
        for t in z[z <= -4].index:
            if last is not None and (t - last) < pd.Timedelta(hours=24):
                continue
            last = t
            i = c.index.get_loc(t)
            if i + 72 >= len(c):
                continue
            p0 = c.iloc[i]
            nxt = lo.iloc[i + 1:i + 49]
            ext = nxt.min() / p0 - 1
            prior_low = lo.iloc[max(0, i - 24 * 30):i - 4].min()
            stop_px = nxt.min()
            rows.append(dict(asset=a, t=t, drop_4h=c.iloc[i] / c.iloc[i - 4] - 1, z=float(z.iloc[i]),
                             extension_48h=ext, extension_in_drops=ext / (c.iloc[i] / c.iloc[i - 4] - 1),
                             low_vs_prior30d_low=stop_px / prior_low - 1,
                             low_within_1atr_of_prior_low=abs(stop_px - prior_low) <= atr.iloc[i],
                             broke_prior_low=stop_px < prior_low,
                             hours_to_low=int(np.argmin(nxt.values)) + 1,
                             ret_24h=c.iloc[i + 24] / p0 - 1, ret_72h=c.iloc[i + 72] / p0 - 1,
                             bounce_from_low_24h=c.iloc[i + 24] / stop_px - 1))
    ev = pd.DataFrame(rows)
    ev.to_csv(f"{OUT}_7_cascades.csv", index=False)
    R["7"] = dict(n=len(ev), ext_median=float(ev.extension_48h.median()), ext_q90=float(ev.extension_48h.quantile(0.1)),
                  ext_ratio_median=float(ev.extension_in_drops.median()), hours_to_low_median=float(ev.hours_to_low.median()),
                  ret24_median=float(ev.ret_24h.median()), ret72_median=float(ev.ret_72h.median()),
                  ret72_up=float((ev.ret_72h > 0).mean()), broke_prior_low=float(ev.broke_prior_low.mean()),
                  near_prior_low=float(ev.low_within_1atr_of_prior_low.mean()))
    return ev


# ── 8. token unlocks ─────────────────────────────────────────
def s8_unlocks():
    import data_loader as dl
    cal = pd.read_csv(os.path.join(SUITE, "token_unlock_calendar.csv"))
    cal["date"] = pd.to_datetime(cal.date)
    past = cal[(cal.date < TODAY - pd.Timedelta(days=8)) & (cal.date >= TODAY - pd.Timedelta(days=700))]
    rows, cache = [], {}
    for c_ in cal.coin.unique():                      # load every calendar coin first (peer benchmark)
        try:
            s = dl.fetch_ohlcv(f"{c_}/USDC:USDC", 900)["close"]
            s.index = pd.to_datetime(s.index).normalize()
            cache[c_] = s
        except Exception:
            cache[c_] = None
    for _, e in past.iterrows():
        sym = f"{e.coin}/USDC:USDC"
        if e.coin not in cache:
            try:
                s = dl.fetch_ohlcv(sym, 900)["close"]
                s.index = pd.to_datetime(s.index).normalize()
                cache[e.coin] = s
            except Exception:
                cache[e.coin] = None
        s = cache[e.coin]
        if s is None or e.date - pd.Timedelta(days=8) < s.index[0]:
            continue
        def ar(d0, d1):
            # abnormal = coin minus the MEDIAN calendar coin over the same window (the calendar only
            # covers one month of an alt sell-off, so BTC as the benchmark would blame unlocks for it)
            try:
                own = s.loc[d1] / s.loc[d0] - 1
            except KeyError:
                return np.nan
            peers = [v.loc[d1] / v.loc[d0] - 1 for c_, v in cache.items()
                     if v is not None and c_ != e.coin and d0 in v.index and d1 in v.index]
            return own - np.median(peers) if len(peers) >= 5 else np.nan
        d = e.date.normalize()
        rows.append(dict(coin=e.coin, date=d.date(), pct_supply=e.pct_supply, usd_vs_day_volume=e.usd_vs_day_volume,
                         ar_pre7=ar(d - pd.Timedelta(days=7), d - pd.Timedelta(days=1)),
                         ar_post7=ar(d - pd.Timedelta(days=1), d + pd.Timedelta(days=7)),
                         ar_window=ar(d - pd.Timedelta(days=7), d + pd.Timedelta(days=7))))
    ev = pd.DataFrame(rows)
    ev["size"] = pd.cut(ev.usd_vs_day_volume, [-1, 0.25, 1, 1e9], labels=["small (<25% of a day's volume)",
                                                                       "medium (25-100%)", "large (>1 day's volume)"])
    summ = ev.groupby("size", observed=True).agg(n=("coin", "size"), pre7=("ar_pre7", "median"),
                                                 post7=("ar_post7", "median"), window=("ar_window", "median"),
                                                 post7_down=("ar_post7", lambda s: (s < 0).mean())).reset_index()
    up = cal[(cal.date >= TODAY) & (cal.coin.isin(ASSETS))].sort_values("date")
    ev.to_csv(f"{OUT}_8_unlock_events.csv", index=False)
    summ.to_csv(f"{OUT}_8_unlock_summary.csv", index=False)
    up.to_csv(f"{OUT}_8_unlocks_upcoming_ours.csv", index=False)
    R["8"] = dict(n=len(ev), coins=int(ev.coin.nunique()), calendar_range=[str(cal.date.min().date()), str(cal.date.max().date())],
                  ours_in_calendar=sorted(cal[cal.coin.isin(ASSETS)].coin.unique().tolist()),
                  upcoming_ours=up[["coin", "date", "pct_supply", "usd_est", "usd_vs_day_volume"]].astype(str).values.tolist()[:12])
    return summ, up


# ── 9. gold drivers ──────────────────────────────────────────
def s9_gold_drivers():
    g, dx, ty = yahoo("GOLD"), yahoo("DXY"), yahoo("US10Y")
    m = pd.concat([g.resample("ME").last(), dx.resample("ME").last(), ty.resample("ME").last()], axis=1,
                  keys=["gold", "dxy", "y10"]).dropna()
    m = m[m.index >= "2001-01-01"]
    x = pd.DataFrame({"g": np.log(m.gold).diff(), "dx": np.log(m.dxy).diff(), "dy": m.y10.diff()}).dropna()
    import numpy.linalg as la
    X = np.c_[np.ones(len(x)), x.dx, x.dy]
    beta, *_ = la.lstsq(X, x.g.values, rcond=None)
    resid = x.g.values - X @ beta
    r2 = 1 - resid.var() / x.g.var()
    # rolling 3y betas
    rb = []
    for i in range(36, len(x)):
        w = x.iloc[i - 36:i]
        Xw = np.c_[np.ones(36), w.dx, w.dy]
        b, *_ = la.lstsq(Xw, w.g.values, rcond=None)
        rb.append((x.index[i], b[1], b[2]))
    rb = pd.DataFrame(rb, columns=["date", "beta_dxy", "beta_10y"]).set_index("date")
    # past major gold lows (>= 15% decline before, >= 25% rally after, 2001+)
    lows = ["2001-04-02", "2008-10-24", "2015-12-17", "2018-08-16", "2022-09-28"]
    rows = []
    for d in lows:
        d = pd.Timestamp(d)
        def ch(s, a, b, log=True):
            v0 = float(s.iloc[s.index.searchsorted(d + pd.Timedelta(days=a), side="right") - 1])
            v1 = float(s.iloc[s.index.searchsorted(d + pd.Timedelta(days=b), side="right") - 1])
            return np.log(v1 / v0) if log else v1 - v0
        rows.append(dict(gold_low=d.date(), gold_next_12m=ch(g, 0, 365) if d >= g.index[0] else np.nan,
                         dxy_3m_before=ch(dx, -91, 0), dxy_3m_after=ch(dx, 0, 91),
                         y10_3m_before_bp=100 * ch(ty, -91, 0, False), y10_3m_after_bp=100 * ch(ty, 0, 91, False)))
    lows_t = pd.DataFrame(rows)
    lows_t.to_csv(f"{OUT}_9_gold_lows.csv", index=False)
    rb.to_csv(f"{OUT}_9_gold_rolling_betas.csv")
    now = dict(dxy=float(dx.iloc[-1]), dxy_3m=float(np.log(dx.iloc[-1] / dx.iloc[-64])), y10=float(ty.iloc[-1]),
               y10_3m_bp=float(100 * (ty.iloc[-1] - ty.iloc[-64])), gold_3m=float(np.log(g.iloc[-1] / g.iloc[-64])),
               fitted_gold_3m=float(beta[1] * np.log(dx.iloc[-1] / dx.iloc[-64]) + beta[2] * (ty.iloc[-1] - ty.iloc[-64])))
    R["9"] = dict(beta_dxy=float(beta[1]), beta_10y_per_pt=float(beta[2]), r2=float(r2), n_months=len(x),
                  rolling_beta_dxy_now=float(rb.beta_dxy.iloc[-1]), rolling_beta_10y_now=float(rb.beta_10y.iloc[-1]), **now)
    return lows_t


# ── 10. rate-cut cycles ──────────────────────────────────────
def s10_cuts():
    f = pd.read_csv(os.path.join(SUITE, "macro_hist_fomc_decisions.csv"), parse_dates=["date"])
    cuts = f[f.change_bp < 0]
    first = []
    for _, c in cuts.iterrows():
        prev = cuts[(cuts.date < c.date) & (cuts.date >= c.date - pd.Timedelta(days=183))]
        if prev.empty:
            first.append(c.date)
    emerg = cuts[cuts.scheduled == "N"].date.tolist()
    series = {"GOLD": yahoo("GOLD"), "SPX": yahoo("SPX"), "NASDAQ": yahoo("NASDAQ"), "BTC": crypto_daily("BTC")}
    rows = []
    for kind, dates in (("first cut after 6+ months without one", first), ("emergency cut", emerg)):
        for d in dates:
            r = dict(kind=kind, date=d.date())
            for n, s in series.items():
                if s.index[0] > d:
                    continue
                for lab, h in (("1m", 30), ("3m", 91), ("6m", 182), ("1y", 365)):
                    d1 = d + pd.Timedelta(days=h)
                    if d1 > s.index[-1]:
                        continue
                    v0 = float(s.iloc[s.index.searchsorted(d, side="left") - 1])
                    v1 = float(s.iloc[s.index.searchsorted(d1, side="right") - 1])
                    r[f"{n}_{lab}"] = v1 / v0 - 1
            rows.append(r)
    ev = pd.DataFrame(rows)
    ev.to_csv(f"{OUT}_10_cut_cycles.csv", index=False)
    last_moves = f.tail(6)[["date", "change_bp"]].astype(str).values.tolist()
    R["10"] = dict(first_cuts=[str(d.date()) for d in first], emergency=[str(d.date()) for d in emerg], last_moves=last_moves)
    return ev


# ── 11. presidential year 3 ──────────────────────────────────
def s11_year3():
    el = pd.read_csv(os.path.join(SUITE, "macro_hist_us_elections.csv"))
    spx = yahoo("SPX")
    ye = spx.groupby(spx.index.year).last()
    yr = (ye / ye.shift(1) - 1).dropna()
    gm = pd.read_parquet(os.path.join(CACHE, "goldmacro_gold_monthly.parquet"))["c"] if os.path.exists(
        os.path.join(CACHE, "goldmacro_gold_monthly.parquet")) else None
    gy = None
    if gm is not None:
        dec = gm[(gm.index.month == 12) & (gm.index.year >= 1971)]
        gy = pd.Series(dec.values[1:] / dec.values[:-1] - 1, index=dec.index.year[1:])
    btc = crypto_daily("BTC")
    by = btc.groupby(btc.index.year).last()
    byr = (by / by.shift(1) - 1).dropna()
    cfg = {}
    for _, e in el.iterrows():
        c = f"unified_{e.president_after}" if e.president_after == e.house_after == e.senate_after else "divided"
        for y in (e.year + 1, e.year + 2):
            cfg[y] = c
    rows = []
    for y in range(1951, TODAY.year):
        if y not in yr.index:
            continue
        rows.append(dict(year=y, cycle_year=(y - 1953) % 4 + 1, config=cfg.get(y), spx=yr[y],
                         gold=gy.get(y, np.nan) if gy is not None else np.nan, btc=byr.get(y, np.nan)))
    df = pd.DataFrame(rows)
    y3 = df[df.cycle_year == 3]
    summ = []
    for lab, g in (("all years", df), ("year 3", y3), ("year 3, split government", y3[y3.config == "divided"]),
                   ("year 3, since 1980", y3[y3.year >= 1980]), ("other years", df[df.cycle_year != 3])):
        summ.append(dict(group=lab, n=len(g), spx_mean=g.spx.mean(), spx_median=g.spx.median(), spx_up=(g.spx > 0).mean(),
                         gold_mean=g.gold.mean(), gold_up=(g.gold > 0).mean(), years=" ".join(str(v) for v in g.year)
                         if len(g) <= 20 else ""))
    summ = pd.DataFrame(summ)
    df.to_csv(f"{OUT}_11_years.csv", index=False)
    summ.to_csv(f"{OUT}_11_year3_summary.csv", index=False)
    R["11"] = dict(btc_year3={str(y): float(byr.get(y, np.nan)) for y in (2015, 2019, 2023)},
                   spx_year3_split_years=y3[y3.config == "divided"].year.tolist())
    return summ


# ── 12. forecast scorecard ───────────────────────────────────
REGISTRY = [  # (published, source, asset, horizon_days, kind, low, high)  -- Part 3 table (Nov 21 06:07 UTC), Part 4
    ("2026-11-21", "Part 3 quantile ladder 1w q05-q95", "BTC", 7, "band90", 49105, 60216),
    ("2026-11-21", "Part 3 quantile ladder 1w q05-q95", "ETH", 7, "band90", 1345, 1735),
    ("2026-11-21", "Part 3 quantile ladder 1w q05-q95", "SOL", 7, "band90", 56.40, 74.64),
    ("2026-11-21", "Part 3 quantile ladder 1w q05-q95", "XRP", 7, "band90", 0.7599, 0.9770),
    ("2026-11-21", "Part 3 quantile ladder 1w q05-q95", "HYPE", 7, "band90", 47.69, 72.04),
    ("2026-11-21", "Part 3 quantile ladder 1w q05-q95", "ZEC", 7, "band90", 515.5, 994.3),
    ("2026-11-21", "Part 3 quantile ladder 1w q05-q95", "PAXG", 7, "band90", 3292, 3707),
    ("2026-11-21", "Part 3 quantile ladder 1m q05-q95", "BTC", 30, "band90", 42575, 77777),
    ("2026-11-21", "Part 3 quantile ladder 1m q05-q95", "ETH", 30, "band90", 1108, 2371),
    ("2026-11-21", "Part 3 quantile ladder 1m q05-q95", "SOL", 30, "band90", 40.94, 144.3),
    ("2026-11-21", "Part 3 quantile ladder 1m q05-q95", "XRP", 30, "band90", 0.5939, 1.631),
    ("2026-11-21", "Part 3 quantile ladder 1m q05-q95", "HYPE", 30, "band90", 38.01, 93.63),
    ("2026-11-21", "Part 3 quantile ladder 1m q05-q95", "ZEC", 30, "band90", 474.7, 1415),
    ("2026-11-21", "Part 3 quantile ladder 1m q05-q95", "PAXG", 30, "band90", 3165, 3914),
    ("2026-11-21", "Part 4 gold GARCH-t 1m q05-q95", "GOLD", 30, "band90", 3087, 4005),
    ("2026-11-21", "Part 4 gold GARCH-t 3m q05-q95", "GOLD", 91, "band90", 2831, 4377),
]


def s12_scorecard():
    reg = pd.DataFrame(REGISTRY, columns=["published", "source", "asset", "horizon_days", "kind", "low", "high"])
    reg["due"] = pd.to_datetime(reg.published) + pd.to_timedelta(reg.horizon_days, unit="D")
    px = {}
    for a in reg.asset.unique():
        px[a] = yahoo("GOLD") if a == "GOLD" else crypto_daily(a)
    reg["last_px"] = [float(px[a].iloc[-1]) for a in reg.asset]
    reg["status"] = np.where(reg.due <= TODAY, "matured", "open")
    reg["inside_now"] = (reg.last_px >= reg.low) & (reg.last_px <= reg.high)
    reg["position_in_band"] = (np.log(reg.last_px) - np.log(reg.low)) / (np.log(reg.high) - np.log(reg.low))
    reg.to_csv(os.path.join(SUITE, "forecast_registry.csv"), index=False)
    # method backtest: trailing-365d empirical q05/q95 of 7d and 30d moves, scored on the last 730 days
    rows = []
    for a in ASSETS:
        s = crypto_daily(a)
        lr = np.log(s)
        for h in (7, 30):
            fwd = lr.shift(-h) - lr
            hist = lr - lr.shift(h)
            lo = hist.rolling(365, min_periods=200).quantile(0.05)
            hi = hist.rolling(365, min_periods=200).quantile(0.95)
            d = pd.concat([fwd, lo, hi], axis=1, keys=["f", "lo", "hi"]).dropna()
            d = d[d.index >= TODAY - pd.Timedelta(days=730)]
            if d.empty:
                continue
            d = d.iloc[::h]                                   # non-overlapping
            rows.append(dict(asset=a, horizon_days=h, tests=len(d), below_q05=(d.f < d.lo).mean(),
                             above_q95=(d.f > d.hi).mean(), inside=((d.f >= d.lo) & (d.f <= d.hi)).mean()))
    bt = pd.DataFrame(rows)
    bt.to_csv(f"{OUT}_12_band_backtest.csv", index=False)
    R["12"] = dict(registry_rows=len(reg), matured=int((reg.status == "matured").sum()),
                   inside_now=int(reg.inside_now.sum()), coverage_mean=float(bt.inside.mean()),
                   below_mean=float(bt.below_q05.mean()), above_mean=float(bt.above_q95.mean()))
    return reg, bt


# ── outlook ──────────────────────────────────────────────────
def s_outlook():
    # seasonality
    out = []
    gm = pd.read_parquet(os.path.join(CACHE, "goldmacro_gold_monthly.parquet"))["c"]
    gm = gm[gm.index >= "1971-01-01"]
    series = {"BTC (2014+)": crypto_daily("BTC").resample("ME").last(), "Nasdaq (1971+)": yahoo("NASDAQ").resample("ME").last(),
              "S&P 500 (1950+)": yahoo("SPX")[lambda s: s.index >= "1950-01-01"].resample("ME").last(),
              "Gold (1971+, monthly avg)": gm, "ETH (2017+)": crypto_daily("ETH").resample("ME").last()}
    for n, s in series.items():
        r = s.pct_change().dropna()
        for mo, lab in ((12, "December"), (1, "January"), (11, "November")):
            x = r[r.index.month == mo]
            if mo == 11:
                x = x[x.index.year < TODAY.year]
            out.append(dict(series=n, month=lab, n=len(x), mean=x.mean(), median=x.median(), up=(x > 0).mean(),
                            all_months_mean=r.mean()))
    seas = pd.DataFrame(out)
    seas.to_csv(f"{OUT}_O_seasonality.csv", index=False)
    # BTC 4-year cycle: aligned on cycle tops
    bs_path = os.path.join(CACHE, "midterm_bitstamp_btcusd_1d.parquet")
    btc = pd.read_parquet(bs_path)["c"] if os.path.exists(bs_path) else crypto_daily("BTC")
    btc = pd.concat([btc[btc.index < "2014-09-17"], crypto_daily("BTC")]).sort_index()
    btc = btc[~btc.index.duplicated(keep="last")]
    tops = ["2013-12-04", "2017-12-17", "2021-11-10", "2025-10-06"]
    cyc, paths = [], []
    for t in tops:
        t = pd.Timestamp(t)
        w = btc[t - pd.Timedelta(days=20): t + pd.Timedelta(days=20)]
        pk = w.idxmax()
        after = btc[pk: pk + pd.Timedelta(days=900)]
        days_now = (btc.index[-1] - pk).days if pk.year == 2025 else None
        tr = after.idxmin()
        r = dict(top=pk.date(), top_px=float(btc[pk]), bottom=tr.date(), bottom_dd=float(after.min() / btc[pk] - 1),
                 days_to_bottom=(tr - pk).days)
        for d in (300, 411, 450, 540, 730):
            dd_ = pk + pd.Timedelta(days=d)
            r[f"dd_day{d}"] = float(btc.iloc[btc.index.searchsorted(dd_, side="right") - 1] / btc[pk] - 1) if dd_ <= btc.index[-1] else np.nan
        cyc.append(r)
        for d in range(0, 901, 3):
            dd_ = pk + pd.Timedelta(days=d)
            if dd_ > btc.index[-1]:
                break
            paths.append(dict(top=str(pk.date()), day=d, rel=float(btc.iloc[btc.index.searchsorted(dd_, side="right") - 1] / btc[pk])))
    cyc = pd.DataFrame(cyc)
    pd.DataFrame(paths).to_csv(f"{OUT}_O_btc_cycle_paths.csv", index=False)
    cyc.to_csv(f"{OUT}_O_btc_cycles.csv", index=False)
    # GARCH ranges to Dec 31 and Mar 31
    d_dec = max((pd.Timestamp("2026-12-31") - TODAY).days, 1)
    d_mar = max((pd.Timestamp("2027-03-31") - TODAY).days, 1)
    rows = []
    for a in ASSETS + ["GOLD", "NASDAQ"]:
        s = yahoo(a) if a in ("GOLD", "NASDAQ") else crypto_daily(a)
        tdays = (lambda d: int(d * 252 / 365)) if a in ("GOLD", "NASDAQ") else (lambda d: d)
        try:
            q = garch_q(s, {"dec31": tdays(d_dec), "mar31": tdays(d_mar)})
        except Exception as e:
            print(f"   garch {a}: {e}")
            continue
        for k, v in q.items():
            rows.append(dict(asset=a, to=k, last=float(s.iloc[-1]), q05=v[0], q25=v[1], q50=v[2], q75=v[3], q95=v[4]))
    gq = pd.DataFrame(rows)
    gq.to_csv(f"{OUT}_O_garch_ranges.csv", index=False)
    cur = cyc.iloc[-1]
    R["O"] = dict(btc_days_since_top=int((btc.index[-1] - pd.Timestamp(cur.top)).days),
                  btc_dd_now=float(btc.iloc[-1] / cur.top_px - 1), btc_last=float(btc.iloc[-1]))
    return seas, cyc, gq


# ── figures ──────────────────────────────────────────────────
def figures(fig_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(fig_dir, exist_ok=True)
    INK, MUTED, GRIDC = "#1b2330", "#6b7280", "#d9dee6"
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": MUTED,
                         "axes.grid": True, "grid.color": GRIDC, "grid.linewidth": 0.6, "xtick.color": MUTED,
                         "ytick.color": MUTED, "axes.labelcolor": MUTED, "text.color": INK})
    C = ["#2a78d6", "#eb6834", "#3a9e6f", "#b08bd6", "#111111"]
    made = []
    try:   # PAXG rolling correlation
        r = pd.read_csv(f"{OUT}_2_paxg_rolling_corr.csv", index_col=0, parse_dates=True)
        fig, ax = plt.subplots(figsize=(7.4, 2.4))
        ax.plot(r.index, r.corr60_btc, color=C[0], lw=1.1, label="PAXG vs BTC")
        ax.plot(r.index, r.corr60_nasdaq, color=C[1], lw=1.1, label="PAXG vs Nasdaq")
        ax.axhline(0, color=INK, lw=0.7)
        ax.set_title("PAXG: 60-day correlation of daily returns", fontsize=9, loc="left")
        ax.legend(fontsize=7, frameon=False, ncol=2, loc="upper left")
        fig.tight_layout(); fig.savefig(os.path.join(fig_dir, "p5_paxg_corr.png"), dpi=190); plt.close(fig)
        made.append("p5_paxg_corr.png")
    except Exception as e:
        print("   fig paxg:", e)
    try:   # BTC cycle paths
        p = pd.read_csv(f"{OUT}_O_btc_cycle_paths.csv")
        fig, ax = plt.subplots(figsize=(7.4, 2.8))
        for i, (t, g) in enumerate(p.groupby("top")):
            ax.plot(g.day, 100 * g.rel, color=C[i if t < "2025" else 4], lw=2.2 if t >= "2025" else 1.2, label=f"top {t}")
        ax.set_yscale("log"); ax.set_yticks([10, 20, 30, 50, 70, 100]); ax.set_yticklabels(["10", "20", "30", "50", "70", "100"])
        ax.set_xlabel("days after the cycle top"); ax.set_title("BTC after each 4-year-cycle top (top = 100, log scale)", fontsize=9, loc="left")
        ax.legend(fontsize=7, frameon=False, ncol=4, loc="lower left")
        fig.tight_layout(); fig.savefig(os.path.join(fig_dir, "p5_btc_cycles.png"), dpi=190); plt.close(fig)
        made.append("p5_btc_cycles.png")
    except Exception as e:
        print("   fig cycles:", e)
    try:   # exit variants
        v = pd.read_csv(f"{OUT}_3_exit_variants.csv")
        fig, ax = plt.subplots(figsize=(7.4, 2.3))
        for i, (lab, g) in enumerate(v.groupby("variant")):
            ax.plot(100 * g.take_profit, g.pnl_change, marker="o", color=C[i], lw=1.4, label=lab)
        ax.axhline(0, color=INK, lw=0.7)
        ax.set_xlabel("partial take-profit level (% in our favor)"); ax.set_ylabel("$ change vs actual")
        ax.set_title("Main book since Nov 10: P&L change from a 50% partial take-profit", fontsize=9, loc="left")
        ax.legend(fontsize=7, frameon=False)
        fig.tight_layout(); fig.savefig(os.path.join(fig_dir, "p5_exits.png"), dpi=190); plt.close(fig)
        made.append("p5_exits.png")
    except Exception as e:
        print("   fig exits:", e)
    return made


SECTIONS = {"1": s1_cpi, "2": s2_paxg, "3": s3_exits, "4": s4_meanrevert, "5": s5_crypto_nasdaq, "6": s6_funding,
            "7": s7_cascades, "8": s8_unlocks, "9": s9_gold_drivers, "10": s10_cuts, "11": s11_year3,
            "12": s12_scorecard, "O": s_outlook}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="+", default=None)
    ap.add_argument("--fig-dir", default=os.path.join(CACHE, "part5_figs"))
    a = ap.parse_args()
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 30)
    jpath = f"{OUT}.json"
    if os.path.exists(jpath) and a.only:
        R.update(json.load(open(jpath)))
    status = {}
    for k, fn in SECTIONS.items():
        if a.only and k not in a.only:
            continue
        t0 = time.time()
        print(f"\n{'=' * 78}\nSECTION {k}: {fn.__name__}\n{'=' * 78}")
        try:
            res = fn()
            for x in (res if isinstance(res, tuple) else (res,)):
                if isinstance(x, pd.DataFrame):
                    print(x.head(40).to_string(index=False, float_format=lambda v: f"{v:.4g}"))
            print("  ->", json.dumps(R.get(k, {}), default=str)[:1500])
            status[k] = f"ok {time.time() - t0:.0f}s"
        except Exception as e:
            traceback.print_exc()
            status[k] = f"FAILED: {e}"
    R["_status"] = status
    R["_asof"] = str(TODAY.date())
    json.dump(R, open(jpath, "w"), indent=1, default=str)
    print("\nfigures:", figures(a.fig_dir))
    print("\nSTATUS:", status)


if __name__ == "__main__":
    main()
