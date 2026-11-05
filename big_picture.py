"""
Big-picture market bias (2026-11-04) -- read-only, public data, no orders.

The bot's own trend read is per coin and short (swing/day bars). This adds a
market-wide, weeks-to-months label: BULLISH / NEUTRAL / BEARISH.

Score = mean of four standard, untuned trend factors, each in [-1, +1],
computed from data up to the scored day only:
  trend_200d  tanh(ln(BTC / 200d MA) / 0.15)
  ma_cross    +1 if 50d MA > 200d MA else -1
  tsmom_90d   tanh(90d log return / (daily vol * sqrt(90)))   -- vol-scaled momentum
  breadth     2 * (share of the alt basket above its own 50d MA) - 1
              (alt basket from 2018 on; earlier days score on the other three)
Label: score > +0.3 BULLISH, < -0.3 BEARISH, else NEUTRAL. Thresholds and
windows are round textbook values chosen BEFORE the backtest, not fitted.

Context only, NOT in the score (fitted on 3 cycles or already tested ~0):
  drawdown from ATH, days since halving, BTC perp funding (Hyperliquid).

Usage:
  python big_picture.py              current label (also writes big_picture_state.json)
  python big_picture.py --backtest   does the label predict forward 30d/90d returns?
In code:  from big_picture import get_big_picture; get_big_picture()["label"]
"""
import argparse
import json
import os
import time

import numpy as np
import pandas as pd
import requests

SUITE_DIR = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(SUITE_DIR, ".cache")
STATE_PATH = os.path.join(SUITE_DIR, "big_picture_state.json")
STATE_TTL_H = 6
ALTS = ["ETH", "XRP", "BNB", "ADA", "DOGE", "LTC", "TRX", "XLM", "LINK", "ETC",
        "SOL", "AVAX", "DOT", "UNI", "AAVE", "NEAR", "FIL", "ATOM"]
HALVINGS = ["2012-11-28", "2016-07-09", "2020-05-11", "2024-04-20"]
BULL, BEAR = 0.3, -0.3
FACTORS = ["trend_200d", "ma_cross", "tsmom_90d", "breadth"]


# ── data ─────────────────────────────────────────────────────
def _cached(name, fetch, ttl_h=6):
    os.makedirs(CACHE, exist_ok=True)
    path = os.path.join(CACHE, f"bigpic_{name}.parquet")
    if os.path.exists(path) and time.time() - os.path.getmtime(path) < ttl_h * 3600:
        return pd.read_parquet(path)["c"]
    s = fetch()
    if s is not None and len(s):
        s.to_frame("c").to_parquet(path)
    return s


def _btc():
    def fetch():
        rows, t = [], int(pd.Timestamp("2011-09-01").timestamp())
        while True:
            r = requests.get("https://www.bitstamp.net/api/v2/ohlc/btcusd/", timeout=30,
                             params={"step": 86400, "limit": 1000, "start": t})
            r.raise_for_status()
            batch = r.json()["data"]["ohlc"]
            rows += batch
            if len(batch) < 1000:
                break
            t = int(batch[-1]["timestamp"]) + 86400
        s = pd.Series({pd.to_datetime(int(d["timestamp"]), unit="s"): float(d["close"]) for d in rows})
        return s[~s.index.duplicated()].sort_index()
    return _cached("BTC", fetch)


def _binance(coin):
    def fetch():
        rows, t = [], int(pd.Timestamp("2017-07-01").timestamp() * 1000)
        while True:
            batch = None
            for host in ("https://api.binance.com", "https://data-api.binance.vision"):
                try:
                    r = requests.get(f"{host}/api/v3/klines", timeout=30,
                                     params={"symbol": f"{coin}USDT", "interval": "1d", "startTime": t, "limit": 1000})
                    r.raise_for_status()
                    batch = r.json()
                    break
                except requests.RequestException:
                    batch = None
            if not batch:
                break
            rows += batch
            t = batch[-1][0] + 86_400_000
            if len(batch) < 1000:
                break
        if not rows:
            return None
        s = pd.Series({pd.to_datetime(r[0], unit="ms"): float(r[4]) for r in rows})
        return s[~s.index.duplicated()].sort_index()
    return _cached(coin, fetch)


def _clean(s, today):
    """Complete UTC days only (drops today's forming bar)."""
    s = s[(s.index < today) & (s > 0)]
    return s.asfreq("D").ffill()


def _funding_btc():
    try:
        r = requests.post("https://api.hyperliquid.xyz/info", timeout=30,
                          json={"type": "fundingHistory", "coin": "BTC",
                                "startTime": int((time.time() - 30 * 86400) * 1000)})
        r.raise_for_status()
        rates = [float(x["fundingRate"]) for x in r.json()]
        return float(np.mean(rates[-24 * 7:])) * 24 * 365 if rates else None   # 7d mean, annualized
    except (requests.RequestException, ValueError):
        return None


# ── factors ──────────────────────────────────────────────────
def compute_factors(btc, alts):
    """btc: daily close; alts: {coin: daily close}. Returns a DataFrame of factors + score + label per day."""
    lr = np.log(btc).diff()
    ma50, ma200 = btc.rolling(50).mean(), btc.rolling(200).mean()
    f = pd.DataFrame(index=btc.index)
    f["trend_200d"] = np.tanh(np.log(btc / ma200) / 0.15)
    f["ma_cross"] = np.where(ma50 > ma200, 1.0, -1.0)
    f.loc[ma200.isna(), "ma_cross"] = np.nan
    vol = lr.rolling(365, min_periods=90).std()
    f["tsmom_90d"] = np.tanh(np.log(btc / btc.shift(90)) / (vol * np.sqrt(90)))
    above = []
    for s in alts.values():
        s = s.reindex(btc.index)
        a = (s > s.rolling(50).mean()).astype(float)
        a[s.rolling(50).mean().isna() | s.isna()] = np.nan
        above.append(a)
    if above:
        a = pd.concat(above, axis=1)
        share = a.mean(axis=1)
        share[a.notna().sum(axis=1) < 5] = np.nan   # too few listed coins that day
        f["breadth"] = 2 * share - 1
    else:
        f["breadth"] = np.nan
    f["score"] = f[FACTORS].mean(axis=1, skipna=True)
    f.loc[f[["trend_200d", "ma_cross", "tsmom_90d"]].isna().any(axis=1), "score"] = np.nan
    f["label"] = np.select([f["score"] > BULL, f["score"] < BEAR], ["BULLISH", "BEARISH"], "NEUTRAL")
    f.loc[f["score"].isna(), "label"] = None
    return f


def load_all(today=None):
    today = today or pd.Timestamp.utcnow().tz_localize(None).normalize()
    btc = _clean(_btc(), today)
    alts = {}
    for c in ALTS:
        s = _binance(c)
        if s is not None:
            alts[c] = _clean(s, today)
    return btc, alts


# ── live API ─────────────────────────────────────────────────
def get_big_picture(max_age_h=STATE_TTL_H):
    """Cached current state. Never raises: on any failure returns label None so callers
    can treat it as 'no information', never as a direction."""
    try:
        if os.path.exists(STATE_PATH) and time.time() - os.path.getmtime(STATE_PATH) < max_age_h * 3600:
            with open(STATE_PATH) as fh:
                return json.load(fh)
        btc, alts = load_all()
        f = compute_factors(btc, alts)
        row = f.dropna(subset=["score"]).iloc[-1]
        t = row.name
        halv = max(pd.Timestamp(h) for h in HALVINGS if pd.Timestamp(h) <= t)
        state = {
            "as_of": str(t.date()),
            "label": row["label"],
            "score": round(float(row["score"]), 3),
            "factors": {k: (None if pd.isna(row[k]) else round(float(row[k]), 3)) for k in FACTORS},
            "label_days": int((f["label"].iloc[::-1] != row["label"]).values.argmax()) or len(f),
            "context": {
                "btc_close": float(btc[t]),
                "btc_ma200": round(float(btc[:t].iloc[-200:].mean()), 2),
                "drawdown_from_ath": round(float(btc[t] / btc[:t].max() - 1), 3),
                "days_since_halving": int((t - halv).days),
                "btc_funding_7d_annualized": _funding_btc(),
            },
            "written_at": pd.Timestamp.utcnow().isoformat(),
        }
        with open(STATE_PATH, "w") as fh:
            json.dump(state, fh, indent=2)
        return state
    except Exception as e:  # noqa: BLE001 -- advisory input, must never break a caller
        return {"label": None, "error": f"{type(e).__name__}: {e}"}


# ── validation ───────────────────────────────────────────────
def _block_boot_p(x, base_mean, block=30, n=5000, seed=0):
    """Two-sided p: does mean(x) differ from base_mean? Circular block bootstrap of the demeaned series."""
    x = np.asarray(x)
    rng = np.random.default_rng(seed)
    d = x - x.mean() + base_mean
    m, nb = len(d), int(np.ceil(len(d) / block))
    starts = rng.integers(0, m, (n, nb))
    idx = (starts[:, :, None] + np.arange(block)).reshape(n, -1)[:, :m] % m
    boot = d[idx].mean(axis=1)
    obs = abs(x.mean() - base_mean)
    return float((np.abs(boot - base_mean) >= obs).mean())


def backtest():
    from monte_carlo_robustness import multiple_testing_correction
    btc, alts = load_all()
    f = compute_factors(btc, alts)
    lr = np.log(btc).diff()
    alt_idx = pd.concat([np.log(s).diff().rename(c) for c, s in alts.items() if c != "ETH"], axis=1)
    alt_lr = alt_idx[alt_idx.notna().sum(axis=1) >= 5].mean(axis=1).reindex(btc.index)
    f = f.loc["2015-01-01":]
    print(f"label days since 2015: {f['label'].value_counts().to_dict()}")

    rows, pvals, names = [], [], []
    for asset, r in (("BTC", lr), ("ALTS", alt_lr)):
        for h in (30, 90):
            fwd = r[::-1].rolling(h, min_periods=h).sum()[::-1].shift(-1)   # log return t+1..t+h
            d = pd.DataFrame({"label": f["label"], "fwd": fwd}).dropna()
            base = d["fwd"].mean()
            for lab in ("BULLISH", "NEUTRAL", "BEARISH"):
                x = d.loc[d["label"] == lab, "fwd"]
                if len(x) < 60:
                    continue
                p = _block_boot_p(x.values, base, block=h)
                rows.append(dict(asset=asset, horizon=f"{h}d", label=lab, days=len(x),
                                 mean_fwd=np.expm1(x.mean()), all_days=np.expm1(base),
                                 hit_up=(x > 0).mean(), p=p))
                pvals.append(p); names.append(f"{asset}/{h}d/{lab}")
    res = pd.DataFrame(rows)
    adj = multiple_testing_correction(pvals, labels=names)
    res["q_bh"] = res.index.map(dict(zip(adj["label"].map(names.index), adj["q_value"])))
    print("\nForward return by label (simple %, mean of overlapping windows; p = block bootstrap vs all days, BH-adjusted):")
    print(res.round(3).to_string(index=False))

    # Is it useful as a position filter? Daily, label known at t, applied to t+1 return.
    print("\nAs a filter on BTC (long BULLISH, flat otherwise) vs buy & hold, by period:")
    pos = f["label"].map({"BULLISH": 1.0, "NEUTRAL": 0.0, "BEARISH": 0.0}).shift(1)
    out = []
    for name, (a, b) in {"2015-2018": ("2015", "2018"), "2019-2022": ("2019", "2022"),
                         "2023-now": ("2023", None), "all": ("2015", None)}.items():
        r = lr.loc[a:b]
        p = pos.reindex(r.index).fillna(0)
        cost = p.diff().abs().fillna(0) * 0.001        # 10 bp per switch
        strat = r * p - cost
        def stats(x):
            eq = np.exp(x.cumsum())
            return np.expm1(x.sum()), x.mean() / x.std() * np.sqrt(365), (eq / eq.cummax() - 1).min()
        s_ret, s_sh, s_dd = stats(strat)
        b_ret, b_sh, b_dd = stats(r)
        out.append(dict(period=name, filter_ret=s_ret, filter_sharpe=s_sh, filter_maxdd=s_dd,
                        hold_ret=b_ret, hold_sharpe=b_sh, hold_maxdd=b_dd, time_in=p.mean(),
                        switches=int((p.diff().abs() > 0).sum())))
    print(pd.DataFrame(out).round(2).to_string(index=False))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backtest", action="store_true")
    a = ap.parse_args()
    pd.set_option("display.width", 200)
    if a.backtest:
        backtest()
    if os.path.exists(STATE_PATH):
        os.remove(STATE_PATH)   # CLI run always recomputes
    print("\n" + json.dumps(get_big_picture(), indent=2))


if __name__ == "__main__":
    main()
