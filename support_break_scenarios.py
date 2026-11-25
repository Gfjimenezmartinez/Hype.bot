"""
Support-break scenario study, 2026-11-24 -- read-only, public data.

Answers: if BTC/ETH support breaks, where is the next support, what becomes
resistance, how often breaks in a bear market are fake (fake dump / fake pump),
and what the 1-day / 1-week / 1-month ranges and level-touch odds are.

Parts
  1. Level map: key_levels.json (Nov 22 rebuild) + swing pivots from full daily
     history + the 2026 low + MA200, merged within 1.2%.
  2. Ranges: quantile_ladder.build (1d/1w/1m quantiles, dip/spike stops), not
     written to the ladder CSV (that file stays multi-coin).
  3. Touch odds: stationary block bootstrap of the last 365 daily bars
     (high/low/close relative to the prior close, block 5, 20,000 paths) ->
     P(touch) and P(close beyond) for every level at 1d, 7d, 30d.
  4. Event study, bear regime only (close < MA200 and >= 40% under the running
     high): first daily close through an unbroken swing pivot (5 bars each
     side, formed 10-180 days earlier). Fake = closed back through within 3
     closes. Held = 3 closes through. For held support breaks: did price retest
     the level from below (broken support -> resistance) and get rejected or
     reclaim it? Mirror for resistance breaks (fake pumps).
  5. 2018 path: BTC's post-midterm 2018 path continued from day 17 (Nov 20,
     2026 close), raw and vol-scaled, with dated checkpoints.

Writes support_break_scenarios_*.csv/json and the report PDF via
support_break_scenarios_pdf.py.
"""
import json
import os
import time

import numpy as np
import pandas as pd
import requests

SUITE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(SUITE, "cache")
OUT = os.path.join(SUITE, "support_break_scenarios")
os.makedirs(OUT, exist_ok=True)
RNG = np.random.default_rng(20261124)
COINS = ("BTC", "ETH")
PIVOT_W = 5


# ── data ─────────────────────────────────────────────────────
def bitstamp_ohlc(pair, start="2011-09-01"):
    path = os.path.join(CACHE, f"sbs_bitstamp_{pair}_ohlc.parquet")
    if os.path.exists(path) and time.time() - os.path.getmtime(path) < 6 * 3600:
        return pd.read_parquet(path)
    rows, t = [], int(pd.Timestamp(start).timestamp())
    while True:
        r = requests.get(f"https://www.bitstamp.net/api/v2/ohlc/{pair}/", timeout=30,
                         params={"step": 86400, "limit": 1000, "start": t})
        r.raise_for_status()
        batch = r.json()["data"]["ohlc"]
        if not batch and not rows and t < time.time() - 86400 * 30:
            t += 1000 * 86400                       # pair listed later (ETH: Aug 2017)
            continue
        if not batch:
            break
        rows += batch
        t = int(batch[-1]["timestamp"]) + 86400
        if t > time.time():
            break
        time.sleep(0.5)
    df = pd.DataFrame(rows)
    df.index = pd.to_datetime(df["timestamp"].astype(int), unit="s")
    df = df[["open", "high", "low", "close", "volume"]].astype(float)
    df = df[~df.index.duplicated()].sort_index()
    df = df[(df["close"] > 0) & (df["low"] > 0)]
    df.to_parquet(path)
    return df


def hl_mid(coin):
    r = requests.post("https://api.hyperliquid.xyz/info", json={"type": "allMids"}, timeout=30)
    return float(r.json()[coin])


def load(coin):
    df = bitstamp_ohlc("btcusd" if coin == "BTC" else "ethusd")
    today = pd.Timestamp.utcnow().tz_localize(None).normalize()
    closed = df[df.index < today].copy()           # drop the forming bar
    return closed


def regime(df):
    ma200 = df["close"].rolling(200).mean()
    dd = df["close"] / df["close"].cummax() - 1
    return (df["close"] < ma200) & (dd <= -0.40), ma200, dd


# ── 1. level map ─────────────────────────────────────────────
def pivots(df, w=PIVOT_W):
    hi, lo = df["high"], df["low"]
    ph = hi[(hi == hi.rolling(2 * w + 1, center=True).max())]
    pl = lo[(lo == lo.rolling(2 * w + 1, center=True).min())]
    return ph, pl


def cluster(levels, tol=0.012):
    """levels: list of (price, label). Merge within tol, keep labels."""
    levels = sorted(levels, key=lambda x: x[0])
    out = []
    for p, lab in levels:
        if out and p / out[-1]["hi"] - 1 <= tol:
            g = out[-1]
            g["hi"] = max(g["hi"], p)
            g["items"].append((p, lab))
        else:
            out.append({"lo": p, "hi": p, "items": [(p, lab)]})
    for g in out:
        g["mid"] = float(np.mean([p for p, _ in g["items"]]))
        g["sources"] = "; ".join(f"{lab} {p:,.0f}" if p > 100 else f"{lab} {p:,.2f}" for p, lab in g["items"])
        g["n_sources"] = len(g["items"])
    return out


def level_map(coin, df, px, ladder):
    kl = json.load(open(os.path.join(SUITE, "key_levels.json")))["coins"][coin]
    items = [(float(x), "key S") for x in kl["supports"]] + [(float(x), "key R") for x in kl["resistances"]]
    ph, pl = pivots(df)
    recent = df.index[-1] - pd.Timedelta(days=900)
    for t, v in pl[pl.index >= recent].items():
        if 0.55 * px < v < 1.30 * px:
            items.append((float(v), f"swing low {t:%b %d %Y}"))
    for t, v in ph[ph.index >= recent].items():
        if 0.55 * px < v < 1.30 * px:
            items.append((float(v), f"swing high {t:%b %d %Y}"))
    y = df.loc["2026-01-01":]
    items.append((float(y["low"].min()), f"2026 low ({y['low'].idxmin():%b %d})"))
    items.append((float(df["close"].rolling(200).mean().iloc[-1]), "200-day avg"))
    items.append((float(df["close"].rolling(50).mean().iloc[-1]), "50-day avg"))
    ath = float(df["high"].max())
    for d in (0.60, 0.70, 0.75):
        if 0.55 * px < ath * (1 - d) < 1.3 * px:
            items.append((ath * (1 - d), f"-{int(d * 100)}% from top"))
    for _, r in ladder.iterrows():
        h = {"1 day": "1d", "1 week": "1w", "1 month": "1m"}.get(r["horizon"])
        if h:
            items += [(r["long_stop_beyond_dip_q10"], f"{h} long-stop"), (r["q05_price"], f"{h} q05"),
                      (r["short_stop_beyond_spike_q90"], f"{h} short-stop"), (r["q95_price"], f"{h} q95")]
    groups = cluster([(p, l) for p, l in items if 0.55 * px < p < 1.30 * px])
    rows = []
    for g in groups:
        # pivot "touches": how many swing points sit in the zone (+-1.2%)
        touches = int(((pl >= g["lo"] * 0.988) & (pl <= g["hi"] * 1.012)).sum()
                      + ((ph >= g["lo"] * 0.988) & (ph <= g["hi"] * 1.012)).sum())
        rows.append({"coin": coin, "zone_lo": g["lo"], "zone_hi": g["hi"], "mid": g["mid"],
                     "pct_from_px": 100 * (g["mid"] / px - 1), "side": "support" if g["mid"] < px else "resistance",
                     "n_sources": g["n_sources"], "swing_touches_all_history": touches, "sources": g["sources"]})
    return pd.DataFrame(rows)


# ── 3. touch odds (block bootstrap with intraday extremes) ────
def touch_odds(df, px, levels, horizons=(1, 7, 30), n=20000, block=5, window=365):
    d = df.tail(window + 1)
    pc = d["close"].shift(1)
    rh = np.log(d["high"] / pc).dropna().values
    rl = np.log(d["low"] / pc).dropna().values
    rc = np.log(d["close"] / pc).dropna().values
    mu = rc.mean()                                  # zero drift: the last year fell ~45%
    rh, rl, rc = rh - mu, rl - mu, rc - mu
    m = len(rc)
    H = max(horizons)
    idx = np.empty((n, H), dtype=int)
    for i in range(0, H, block):
        start = RNG.integers(0, m - block, size=n)
        for j in range(min(block, H - i)):
            idx[:, i + j] = start + j
    c = np.cumsum(rc[idx], axis=1)
    prev = np.hstack([np.zeros((n, 1)), c[:, :-1]])
    hi = prev + rh[idx]
    lo = prev + rl[idx]
    out = []
    for h in horizons:
        mx = np.exp(hi[:, :h].max(axis=1)) * px
        mn = np.exp(lo[:, :h].min(axis=1)) * px
        end = np.exp(c[:, h - 1]) * px
        cmin = np.exp(c[:, :h].min(axis=1)) * px
        cmax = np.exp(c[:, :h].max(axis=1)) * px
        for lv in levels:
            if lv < px:
                out.append({"horizon_days": h, "level": lv, "side": "below",
                            "p_touch": (mn <= lv).mean(), "p_any_close_beyond": (cmin < lv).mean(),
                            "p_close_beyond": (end < lv).mean()})
            else:
                out.append({"horizon_days": h, "level": lv, "side": "above",
                            "p_touch": (mx >= lv).mean(), "p_any_close_beyond": (cmax > lv).mean(),
                            "p_close_beyond": (end > lv).mean()})
        out.append({"horizon_days": h, "level": np.nan, "side": "quantiles",
                    **{f"q{q:02d}": float(np.quantile(end, q / 100)) for q in (5, 10, 25, 50, 75, 90, 95)},
                    "dip_q10": float(np.quantile(mn, 0.10)), "spike_q90": float(np.quantile(mx, 0.90))})
    return pd.DataFrame(out)


# ── 4. event study: pivot breaks in bear regime ───────────────
def break_events(df, side, bear_only=True):
    """side='support': close below an unbroken swing low. 'resistance': close above swing high."""
    bear, ma200, dd = regime(df)
    ph, pl = pivots(df)
    piv = pl if side == "support" else ph
    cl, hi, lo = df["close"].values, df["high"].values, df["low"].values
    vol = df["volume"].values
    vol20 = pd.Series(vol).rolling(20).mean().shift(1).values
    rng = (df["high"] - df["low"]).values
    clv = np.where(rng > 0, (cl - lo) / np.where(rng > 0, rng, 1), 0.5)   # close location in bar
    pos = {t: i for i, t in enumerate(df.index)}
    piv_i = [(pos[t], float(v)) for t, v in piv.items() if t in pos]
    broken = set()
    events = []
    last_evt = -99
    for i in range(210, len(df) - 31):
        if bear_only and not bear.iloc[i]:
            continue
        # unbroken pivots formed 10-180 days ago (pivot confirmed PIVOT_W bars after it)
        cands = [(j, v) for j, v in piv_i if i - 180 <= j <= i - 10 and (j, v) not in broken]
        if not cands:
            continue
        if side == "support":
            # still unbroken: no close below since formed
            cands = [(j, v) for j, v in cands if cl[j + 1:i].min() >= v] if True else cands
            hits = [(j, v) for j, v in cands if cl[i] < v and cl[i - 1] >= v]
            if not hits:
                continue
            j, lv = max(hits, key=lambda x: x[1])          # the highest level just broken
        else:
            cands = [(j, v) for j, v in cands if cl[j + 1:i].max() <= v]
            hits = [(j, v) for j, v in cands if cl[i] > v and cl[i - 1] <= v]
            if not hits:
                continue
            j, lv = min(hits, key=lambda x: x[1])
        for h in hits:
            broken.add(h)
        if i - last_evt < 5:
            continue
        last_evt = i
        s = 1 if side == "resistance" else -1
        through = lambda k: (cl[i + k] - lv) * s > 0
        fake = not all(through(k) for k in (1, 2))      # day 0 is through by definition
        held3 = all(through(k) for k in (0, 1, 2))
        ev = {"date": df.index[i].date().isoformat(), "level": lv, "close": cl[i],
              "depth_pct": 100 * s * (cl[i] / lv - 1), "vol_ratio": vol[i] / vol20[i] if vol20[i] > 0 else np.nan,
              "close_loc": clv[i], "fake": fake, "held3": held3,
              "ret7": 100 * (cl[i + 7] / cl[i] - 1), "ret30": 100 * (cl[i + 30] / cl[i] - 1),
              "max_adverse30": 100 * ((hi[i + 1:i + 31].max() if s < 0 else lo[i + 1:i + 31].min()) / cl[i] - 1),
              "max_favor30": 100 * ((lo[i + 1:i + 31].min() if s < 0 else hi[i + 1:i + 31].max()) / cl[i] - 1)}
        if held3:
            # role reversal: after day 3, does price come back to the level within 30 days?
            seg_hi = hi[i + 3:i + 31] if s < 0 else lo[i + 3:i + 31]
            retest = np.where((seg_hi >= lv * 0.995) if s < 0 else (seg_hi <= lv * 1.005))[0]
            ev["retest30"] = len(retest) > 0
            if len(retest):
                k0 = i + 3 + retest[0]
                after = cl[k0:min(k0 + 15, len(cl))]
                above = (after - lv) * (-s) > 0                   # back on the old side
                run = np.convolve(above.astype(int), np.ones(3, int), "valid")
                ev["reclaimed_3closes_15d"] = bool((run == 3).any())
                ev["rejected"] = not ev["reclaimed_3closes_15d"]
                ev["retest_day"] = int(k0 - i)
                ev["after_retest_ret10"] = 100 * (cl[min(k0 + 10, len(cl) - 1)] / cl[k0] - 1)
        events.append(ev)
    return pd.DataFrame(events)


def summarize(ev):
    if ev.empty:
        return {}
    held = ev[ev["held3"]]
    out = {"n": len(ev), "fake_pct": 100 * ev["fake"].mean(), "held3_pct": 100 * ev["held3"].mean(),
           "ret7_med_all": ev["ret7"].median(), "ret30_med_all": ev["ret30"].median(),
           "ret7_med_held": held["ret7"].median() if len(held) else np.nan,
           "ret30_med_held": held["ret30"].median() if len(held) else np.nan,
           "ret7_med_fake": ev[ev["fake"]]["ret7"].median(), "ret30_med_fake": ev[ev["fake"]]["ret30"].median(),
           "favor30_med_held": held["max_favor30"].median() if len(held) else np.nan,
           "adverse30_med_held": held["max_adverse30"].median() if len(held) else np.nan}
    if "retest30" in held:
        rt = held[held["retest30"] == True]
        out.update({"n_held": len(held), "retest30_pct": 100 * held["retest30"].fillna(False).mean(),
                    "rejected_pct_of_retests": 100 * rt["rejected"].mean() if len(rt) else np.nan,
                    "after_retest_ret10_med_rejected": rt[rt["rejected"] == True]["after_retest_ret10"].median()
                    if len(rt) else np.nan,
                    "retest_day_med": rt["retest_day"].median() if len(rt) else np.nan})
    # what separates fake from held? volume and close location on break day
    for col in ("vol_ratio", "close_loc", "depth_pct"):
        out[f"{col}_med_fake"] = ev[ev["fake"]][col].median()
        out[f"{col}_med_held"] = ev[~ev["fake"]][col].median()
    return out


def fake_by_filter(ev, side):
    """Fake rate split by volume and close location on the break day."""
    rows = []
    hi_vol = ev["vol_ratio"] >= 1.5
    strong = ev["close_loc"] <= 0.25 if side == "support" else ev["close_loc"] >= 0.75
    deep = ev["depth_pct"] >= 2.0
    for name, m in [("all", ev.index == ev.index), ("volume >= 1.5x 20d avg", hi_vol), ("volume < 1.5x", ~hi_vol),
                    ("close in outer 25% of bar", strong), ("close not in outer 25%", ~strong),
                    ("closed >= 2% through level", deep), ("closed < 2% through", ~deep),
                    ("high vol + outer close", hi_vol & strong)]:
        sub = ev[m]
        rows.append({"side": side, "filter": name, "n": len(sub),
                     "fake_pct": 100 * sub["fake"].mean() if len(sub) else np.nan,
                     "ret7_med": sub["ret7"].median() if len(sub) else np.nan})
    return pd.DataFrame(rows)


# ── 5. 2018 path continuation ────────────────────────────────
def path_2018(btc, eth):
    out = {}
    for coin, df in (("BTC", btc), ("ETH", eth)):
        c = df["close"]
        e18, e26 = pd.Timestamp("2018-11-06"), pd.Timestamp("2026-11-03")
        d17_18, d17_26 = e18 + pd.Timedelta(days=17), e26 + pd.Timedelta(days=17)
        base = c.loc[d17_26]
        r18 = np.log(c.loc[d17_18:d17_18 + pd.Timedelta(days=60)] / c.loc[d17_18])
        # vol scale: today's 60d vol / 2018's 60d vol before day 17
        lr = np.log(c).diff()
        v26 = lr.loc[:d17_26].tail(60).std()
        v18 = lr.loc[:d17_18].tail(60).std()
        k = v26 / v18
        days = (r18.index - d17_18).days
        dates = [d17_26 + pd.Timedelta(days=int(d)) for d in days]
        p = pd.DataFrame({"date": dates, "day": days + 17, "raw": base * np.exp(r18.values),
                          "vol_scaled": base * np.exp(k * r18.values)})
        act = c.loc[d17_26:]
        p["actual"] = p["date"].map(act)
        p["vol_scale"] = k
        out[coin] = p
        # 2018 itself, from election day, for chart
    return out


# ── 6. trade rules on the same events ────────────────────────
COST = 0.10           # % round trip (Hyperliquid taker ~0.045%/side + slippage)


def _run(df, i0, entry, s, stop, target, max_days):
    """s=-1 short, +1 long. Exits: stop (checked first, conservative), target, time."""
    op, hi, lo, cl = (df[c].values for c in ("open", "high", "low", "close"))
    end = min(i0 + max_days, len(cl) - 1)
    for k in range(i0 + 1, end + 1):
        if s < 0:
            if hi[k] >= stop:
                return 100 * s * (max(op[k], stop) / entry - 1) - COST, "stop", k - i0
            if lo[k] <= target:
                return 100 * s * (target / entry - 1) - COST, "target", k - i0
        else:
            if lo[k] <= stop:
                return 100 * s * (min(op[k], stop) / entry - 1) - COST, "stop", k - i0
            if hi[k] >= target:
                return 100 * s * (target / entry - 1) - COST, "target", k - i0
    return 100 * s * (cl[end] / entry - 1) - COST, "time", end - i0


def trade_rules(df, ev_sup, ev_res):
    pos = {d.date().isoformat(): i for i, d in enumerate(df.index)}
    cl, lo, hi = df["close"].values, df["low"].values, df["high"].values
    trades = []

    def add(rule, ev, i0, entry, s, stop, target, days):
        r, how, held = _run(df, i0, entry, s, stop, target, days)
        risk = 100 * abs(stop / entry - 1)
        trades.append({"rule": rule, "date": ev["date"], "level": ev["level"], "entry": entry, "stop": stop,
                       "target": target, "ret_pct": r, "exit": how, "days": held, "risk_pct": risk,
                       "R": r / risk if risk > 0 else np.nan})

    for _, ev in ev_sup.iterrows():
        i, lv = pos[ev["date"]], ev["level"]
        add("A short the first close below support", ev, i, cl[i], -1, lv * 1.02, cl[i] * 0.90, 30)
        if ev["held3"]:
            add("B short after 3 closes below", ev, i + 2, cl[i + 2], -1, lv * 1.02, cl[i + 2] * 0.90, 30)
            seg = np.where(hi[i + 3:i + 31] >= lv * 0.995)[0]
            if len(seg):
                k = i + 3 + seg[0]
                e = lv * 0.995
                add("C short the retest of broken support", ev, k, e, -1, lv * 1.03, e * 0.90, 30)
        if ev["fake"]:
            k = next(j for j in (i + 1, i + 2) if cl[j] > lv)
            add("D buy the fake dump (close back above)", ev, k, cl[k], 1, lo[i:k + 1].min() * 0.99,
                cl[k] * 1.08, 14)
    for _, ev in ev_res.iterrows():
        i, lv = pos[ev["date"]], ev["level"]
        add("E buy the first close above resistance", ev, i, cl[i], 1, lv * 0.98, cl[i] * 1.10, 30)
        if ev["fake"]:
            k = next(j for j in (i + 1, i + 2) if cl[j] < lv)
            add("F short the fake pump (close back below)", ev, k, cl[k], -1, hi[i:k + 1].max() * 1.01,
                cl[k] * 0.92, 14)
    return pd.DataFrame(trades)


def rule_summary(t):
    g = t.groupby("rule")
    out = g.agg(n=("ret_pct", "size"), win_pct=("ret_pct", lambda x: 100 * (x > 0).mean()),
                avg_ret=("ret_pct", "mean"), med_ret=("ret_pct", "median"), avg_R=("R", "mean"),
                avg_risk=("risk_pct", "mean"), avg_days=("days", "mean"),
                stop_pct=("exit", lambda x: 100 * (x == "stop").mean()),
                target_pct=("exit", lambda x: 100 * (x == "target").mean()))
    pf = g["ret_pct"].apply(lambda x: x[x > 0].sum() / -x[x < 0].sum() if (x < 0).any() else np.inf)
    out["profit_factor"] = pf
    return out.reset_index()


# ── main ─────────────────────────────────────────────────────
def main():
    import quantile_ladder as ql
    res = {"as_of_utc": pd.Timestamp.utcnow().strftime("%Y-%m-%d %H:%M")}
    data = {c: load(c) for c in COINS}
    ladder = ql.build({c: 0 for c in COINS})
    ladder.to_csv(os.path.join(OUT, "ladder.csv"), index=False)
    levels_all, odds_all, ev_all, filt_all, trades_all = [], [], [], [], []
    for coin in COINS:
        df = data[coin]
        px = hl_mid(coin)
        bear, ma200, dd = regime(df)
        res[coin] = {"price": px, "last_close": float(df["close"].iloc[-1]),
                     "last_close_date": df.index[-1].date().isoformat(), "ma200": float(ma200.iloc[-1]),
                     "ma50": float(df["close"].rolling(50).mean().iloc[-1]),
                     "ath": float(df["high"].max()), "ath_date": df["high"].idxmax().date().isoformat(),
                     "dd_from_ath": float(df["close"].iloc[-1] / df["high"].max() - 1),
                     "vol_daily_60d": float(np.log(df["close"]).diff().tail(60).std()),
                     "low_2026": float(df.loc["2026-01-01":, "low"].min()),
                     "low_2026_date": df.loc["2026-01-01":, "low"].idxmin().date().isoformat(),
                     "bear_days_in_history": int(bear.sum())}
        lad = ladder[ladder["asset"] == coin]
        lm = level_map(coin, df, px, lad)
        levels_all.append(lm)
        od = touch_odds(df, px, list(lm["mid"].values))
        od["coin"] = coin
        odds_all.append(od)
        evs = {}
        for side in ("support", "resistance"):
            ev = break_events(df, side, bear_only=True)
            ev["coin"], ev["side"] = coin, side
            ev_all.append(ev)
            evs[side] = ev
            res[coin][f"{side}_bear"] = summarize(ev)
            evu = break_events(df, side, bear_only=False)
            res[coin][f"{side}_all"] = summarize(evu)
            f = fake_by_filter(ev, side)
            f["coin"] = coin
            filt_all.append(f)
        tr = trade_rules(df, evs["support"], evs["resistance"])
        tr["coin"] = coin
        trades_all.append(tr)
        print(coin, px, "levels", len(lm))
    tr = pd.concat(trades_all)
    tr.to_csv(os.path.join(OUT, "rule_trades.csv"), index=False)
    rs = pd.concat([rule_summary(tr).assign(coin="BTC+ETH")] +
                   [rule_summary(tr[tr["coin"] == c]).assign(coin=c) for c in COINS])
    rs.to_csv(os.path.join(OUT, "rule_summary.csv"), index=False)
    print(rs.round(2).to_string())
    pd.concat(levels_all).to_csv(os.path.join(OUT, "levels.csv"), index=False)
    pd.concat(odds_all).to_csv(os.path.join(OUT, "touch_odds.csv"), index=False)
    pd.concat(ev_all).to_csv(os.path.join(OUT, "break_events_bear.csv"), index=False)
    pd.concat(filt_all).to_csv(os.path.join(OUT, "fake_filters.csv"), index=False)
    p18 = path_2018(data["BTC"], data["ETH"])
    for c, p in p18.items():
        p.to_csv(os.path.join(OUT, f"path2018_{c}.csv"), index=False)
    # pooled (BTC+ETH) bear summaries
    ev = pd.concat(ev_all)
    for side in ("support", "resistance"):
        res[f"pooled_{side}_bear"] = summarize(ev[ev["side"] == side].reset_index(drop=True))
    json.dump(res, open(os.path.join(OUT, "summary.json"), "w"), indent=1, default=float)
    print(json.dumps(res, indent=1, default=float)[:6000])


if __name__ == "__main__":
    main()
