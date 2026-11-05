"""
Midterm election study (2026-11-03, US midterm day) -- read-only, public data.

Question: how do BTC / ETH / alts behave 1d, 1w, 1m, 3m, 6m, 1y after a US
midterm election, and what do our price models say about the same horizons
from today?

Part 1 -- event study. Midterms with crypto data: 2014-11-04 (BTC only),
  2018-11-06 and 2022-11-08 (BTC, ETH, alt basket of that year's large caps).
  t0 = election-day UTC daily close (~7pm ET, before results). Each return is
  ranked against EVERY start day of the same asset's history (percentile), and
  the cycle context at t0 (drawdown from ATH, days since halving) is printed,
  because every midterm so far has landed 700-930 days after a halving --
  "midterm effect" and "halving-cycle phase" cannot be separated with n=3.

Part 2 -- forward simulation from the last complete daily close.
  Neutral models (no directional view, price-martingale or zero log drift):
    gbm       script 3 gbm_paths, sigma = trailing 2y
    merton    script 3 merton_paths, jump params from script 3 estimate_params,
              diffusion sigma from NON-jump days (script 3 feeds total sigma,
              which double-counts jump variance)
    garch_t   GARCH(1,1) Student-t, zero mean, last 4y, simulated forward
    bootstrap stationary block bootstrap (mean block 20d), full history, demeaned
  Conditional model:
    analog    block bootstrap of the 365 days after each past midterm, each
              event's returns scaled by (vol now / that year's vol) -- keeps the
              post-midterm Sharpe, not its raw size
  Plus "replay": each past midterm's actual vol-scaled path applied to today.

Part 3 -- validation.
  a) leave-one-out at past midterms: models fit only on data before t0 (analog
     uses only EARLIER midterms) -> where the realized price landed (PIT).
  b) rolling monthly origins since 2016 (BTC): coverage of the 50% / 90% bands
     per model and horizon. Overlapping windows: 1y effective n is ~9.

Usage: python midterm_study.py [--no-calib]
"""
import argparse
import importlib
import os
import time

import numpy as np
import pandas as pd
import requests
from arch import arch_model
from scipy.stats import norm

mc = importlib.import_module("3_montecarlo_options_pricing")

SUITE_DIR = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(SUITE_DIR, ".cache")
OUT_EVENTS = os.path.join(SUITE_DIR, "midterm_study_events.csv")
OUT_SIM = os.path.join(SUITE_DIR, "midterm_study_forecast.csv")
OUT_CALIB = os.path.join(SUITE_DIR, "midterm_study_calibration.csv")

MIDTERMS = ["2014-11-04", "2018-11-06", "2022-11-08"]
HALVINGS = ["2012-11-28", "2016-07-09", "2020-05-11", "2024-04-20"]
HORIZONS = {"1d": 1, "1w": 7, "1m": 30, "3m": 91, "6m": 182, "1y": 365}
H_MAX = 365
# Large caps of each year that have Binance USDT history (BCH/BSV/IOTA/SHIB skipped)
ALT_BASKETS = {
    "2018-11-06": ["XRP", "EOS", "XLM", "LTC", "TRX", "ADA", "XMR", "BNB", "NEO", "ETC"],
    "2022-11-08": ["BNB", "XRP", "ADA", "SOL", "DOGE", "MATIC", "DOT", "TRX", "LTC", "AVAX", "LINK"],
}
SIM_ALTS = ["SOL", "XRP", "BNB", "DOGE", "ADA", "LINK", "AVAX", "LTC"]
# the 20 alts with the most rows in live_orders_log*.csv (current + archives, as of 2026-11-03)
PER_COIN_ALTS = ["XLM", "XMR", "JTO", "TRX", "ZEC", "FET", "APT", "kPEPE", "DOGE", "BNB",
                 "HYPE", "JUP", "XPL", "ADA", "UNI", "kBONK", "LDO", "ONDO", "PENDLE", "MORPHO"]
BINANCE_SYM = {"kPEPE": "PEPE", "kBONK": "BONK"}
N_SIMS = 20_000
N_GARCH = 5_000
BLOCK = 20
SEED = 7
rng = np.random.default_rng(SEED)
TODAY = pd.Timestamp.utcnow().tz_localize(None).normalize()


# ── data ─────────────────────────────────────────────────────
def _cached(name, fetch):
    os.makedirs(CACHE, exist_ok=True)
    path = os.path.join(CACHE, f"midterm_{name}_1d.parquet")
    if os.path.exists(path) and time.time() - os.path.getmtime(path) < 6 * 3600:
        return pd.read_parquet(path)["c"]
    s = fetch()
    if s is not None and len(s):
        s.to_frame("c").to_parquet(path)
    return s


def _bitstamp(pair, start="2011-09-01"):
    def fetch():
        rows, t = [], int(pd.Timestamp(start).timestamp())
        while True:
            r = requests.get(f"https://www.bitstamp.net/api/v2/ohlc/{pair}/", timeout=30,
                             params={"step": 86400, "limit": 1000, "start": t})
            r.raise_for_status()
            batch = r.json()["data"]["ohlc"]
            if not batch:
                break
            rows += batch
            if len(batch) < 1000:
                break
            t = int(batch[-1]["timestamp"]) + 86400
        s = pd.Series({pd.to_datetime(int(d["timestamp"]), unit="s"): float(d["close"]) for d in rows})
        return s[~s.index.duplicated()].sort_index()
    return _cached(f"bitstamp_{pair}", fetch)


def _binance(coin, start="2017-07-01"):
    def fetch():
        rows, t = [], int(pd.Timestamp(start).timestamp() * 1000)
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
    return _cached(f"binance_{coin}", fetch)


def load(coin):
    s = _bitstamp("btcusd") if coin == "BTC" else _binance(coin)
    if s is None:
        return None
    s = s[(s.index < TODAY) & (s > 0)]
    return s.asfreq("D").ffill()    # Bitstamp 2011-14 has a few missing days


def alt_index(coins, start=None, end=None):
    """Equal-weight, daily-rebalanced log-return index of whichever coins trade that day."""
    rets = []
    for c in coins:
        s = load(c)
        if s is not None:
            rets.append(np.log(s).diff().rename(c))
    lr = pd.concat(rets, axis=1).loc[start:end]
    lr = lr[lr.notna().sum(axis=1) >= max(3, len(rets) // 2)].mean(axis=1)
    return 100 * np.exp(lr.cumsum())


# ── part 1: event study ──────────────────────────────────────
def fwd_ret(s, t0, h):
    t1 = t0 + pd.Timedelta(days=h)
    if t0 not in s.index or t1 not in s.index:
        return np.nan
    return s[t1] / s[t0] - 1


def pct_rank(s, h, r):
    """Share of ALL start days whose h-day return was below r."""
    if np.isnan(r):
        return np.nan
    all_r = (s.shift(-h) / s - 1).dropna()
    return float((all_r < r).mean())


def event_study():
    btc, eth = load("BTC"), load("ETH")
    rows = []
    for d in MIDTERMS:
        t0 = pd.Timestamp(d)
        halv = max(pd.Timestamp(h) for h in HALVINGS if pd.Timestamp(h) <= t0)
        ctx = dict(midterm=d, btc_px=btc[t0], btc_dd_from_ath=btc[t0] / btc[:t0].max() - 1,
                   days_since_halving=(t0 - halv).days, btc_ret_prev_1y=btc[t0] / btc[t0 - pd.Timedelta(days=365)] - 1)
        for name, series in (("BTC", btc), ("ETH", eth)):
            if series is None or t0 not in series.index:
                continue
            for hk, h in HORIZONS.items():
                r = fwd_ret(series, t0, h)
                rows.append(dict(ctx, asset=name, horizon=hk, ret=r, pct_vs_all_days=pct_rank(series, h, r)))
        if d in ALT_BASKETS:
            for hk, h in HORIZONS.items():
                rs = [fwd_ret(load(c), t0, h) for c in ALT_BASKETS[d] if load(c) is not None]
                rs = [x for x in rs if not np.isnan(x)]
                rows.append(dict(ctx, asset=f"ALTS(n={len(rs)})", horizon=hk, ret=np.mean(rs),
                                 alt_median=np.median(rs), alt_best=max(rs), alt_worst=min(rs),
                                 pct_vs_all_days=np.nan))
    ev = pd.DataFrame(rows)
    ev.to_csv(OUT_EVENTS, index=False)

    print("\n=== PART 1: post-midterm returns (t0 = election-day UTC close) ===")
    ctx = ev.drop_duplicates("midterm")[["midterm", "btc_px", "btc_dd_from_ath", "days_since_halving", "btc_ret_prev_1y"]]
    t_now = btc.index[-1]
    halv = pd.Timestamp(HALVINGS[-1])
    now = dict(midterm=f"NOW {t_now.date()}", btc_px=btc.iloc[-1], btc_dd_from_ath=btc.iloc[-1] / btc.max() - 1,
               days_since_halving=(t_now - halv).days, btc_ret_prev_1y=btc.iloc[-1] / btc[t_now - pd.Timedelta(days=365)] - 1)
    print(pd.concat([ctx, pd.DataFrame([now])]).to_string(index=False, float_format=lambda x: f"{x:,.2f}"))
    piv = ev.pivot_table(index=["asset", "midterm"], columns="horizon", values="ret")[list(HORIZONS)]
    print("\nReturn after midterm:")
    print((piv * 100).round(1).to_string())
    pr = ev.dropna(subset=["pct_vs_all_days"]).pivot_table(index=["asset", "midterm"], columns="horizon",
                                                           values="pct_vs_all_days")[list(HORIZONS)]
    print("\nPercentile of that return vs ALL start days in the asset's history (50 = ordinary):")
    print((pr * 100).round(0).to_string())
    return ev


# ── part 2: models ───────────────────────────────────────────
def stationary_bootstrap(src, n, h, block=BLOCK):
    """Politis-Romano: continue the block with prob 1-1/block, else jump to a random start."""
    m = len(src)
    idx = rng.integers(0, m, n)
    out = np.empty((h, n))
    for t in range(h):
        out[t] = src[idx]
        jump = rng.random(n) < 1 / block
        idx = np.where(jump, rng.integers(0, m, n), (idx + 1) % m)
    return out


def simulate(lr, S0, analog_src=None, n=N_SIMS, n_garch=N_GARCH):
    """lr: daily log returns up to t0. Returns {model: (n, len(HORIZONS)) terminal prices}."""
    hs = np.array(list(HORIZONS.values()))
    out = {}
    tail2y = lr.iloc[-730:]
    df = pd.DataFrame({"log_return": tail2y, "close": np.nan})
    df.loc[df.index[-1], "close"] = S0
    p = mc.estimate_params(df)
    out["gbm"] = mc.gbm_paths(S0, 0.0, p["sigma"], H_MAX / 365, H_MAX, n)[hs].T

    daily = tail2y.std()
    sig_diff = float(tail2y[tail2y.abs() <= 3 * daily].std() * np.sqrt(365))
    out["merton"] = mc.merton_paths(S0, 0.0, sig_diff, H_MAX / 365, p["lam"], p["mu_j"], p["sig_j"], H_MAX, n)[hs].T

    am = arch_model(lr.iloc[-1460:] * 100, mean="Zero", vol="GARCH", p=1, q=1, dist="t")
    res = am.fit(disp="off")
    sims = res.forecast(horizon=H_MAX, method="simulation", simulations=n_garch, reindex=False).simulations.values[-1]
    out["garch_t"] = S0 * np.exp(np.cumsum(sims / 100, axis=1)[:, hs - 1])

    src = (lr - lr.mean()).dropna().values
    out["bootstrap"] = S0 * np.exp(np.cumsum(stationary_bootstrap(src, n, H_MAX), axis=0)[hs - 1].T)

    if analog_src is not None and len(analog_src):
        out["analog"] = S0 * np.exp(np.cumsum(stationary_bootstrap(analog_src, n, H_MAX), axis=0)[hs - 1].T)
    out["_garch_persist"] = res.params["alpha[1]"] + res.params["beta[1]"]
    return out


def analog_returns(series, t0_list, vol_now):
    """Post-midterm 365d log returns, each event scaled to today's vol."""
    chunks, replays = [], {}
    for d in t0_list:
        t0 = pd.Timestamp(d)
        seg = np.log(series).diff().loc[t0 + pd.Timedelta(days=1): t0 + pd.Timedelta(days=H_MAX)].dropna()
        if len(seg) < H_MAX - 5:
            continue
        seg = seg * (vol_now / seg.std())
        chunks.append(seg.values)
        replays[d] = np.cumsum(seg.values)
    return (np.concatenate(chunks) if chunks else None), replays


def series_for(asset):
    if asset == "ALTS":
        return alt_index(SIM_ALTS)
    return load(asset)


def analog_series(asset, d):
    return alt_index(ALT_BASKETS[d]) if asset == "ALTS" else load(asset)


def analog_for(asset, t0_list, vol_now):
    if asset != "ALTS":
        return analog_returns(load(asset), t0_list, vol_now)
    chunks, replays = [], {}
    for d in t0_list:
        if d not in ALT_BASKETS:
            continue
        c, r = analog_returns(alt_index(ALT_BASKETS[d]), [d], vol_now)
        if c is not None:
            chunks.append(c)
            replays.update(r)
    return (np.concatenate(chunks) if chunks else None), replays


def summarize(sims, S0):
    rows = []
    for model, arr in sims.items():
        if model.startswith("_"):
            continue
        for j, hk in enumerate(HORIZONS):
            x = arr[:, j]
            q = np.percentile(x, [5, 25, 50, 75, 95])
            rows.append(dict(model=model, horizon=hk, p5=q[0], p25=q[1], p50=q[2], p75=q[3], p95=q[4],
                             p_up=float((x > S0).mean()), p_down20=float((x < 0.8 * S0).mean()),
                             p_up20=float((x > 1.2 * S0).mean())))
    neutral = [m for m in ("gbm", "merton", "garch_t", "bootstrap") if m in sims]
    for j, hk in enumerate(HORIZONS):
        # equal-weight mixture: same number of draws from each neutral model
        k = min(len(sims[m]) for m in neutral)
        x = np.concatenate([sims[m][:k, j] for m in neutral])
        q = np.percentile(x, [5, 25, 50, 75, 95])
        rows.append(dict(model="NEUTRAL_BLEND", horizon=hk, p5=q[0], p25=q[1], p50=q[2], p75=q[3], p95=q[4],
                         p_up=float((x > S0).mean()), p_down20=float((x < 0.8 * S0).mean()),
                         p_up20=float((x > 1.2 * S0).mean())))
    return pd.DataFrame(rows)


def forecast_now():
    print("\n=== PART 2: forward simulation from last complete daily close ===")
    all_rows = []
    for asset in ("BTC", "ETH", "ALTS"):
        s = series_for(asset)
        lr = np.log(s).diff().dropna()
        S0 = float(s.iloc[-1])
        vol_now = lr.iloc[-365:].std()
        src, replays = analog_for(asset, MIDTERMS, vol_now)
        sims = simulate(lr, S0, src)
        tab = summarize(sims, S0)
        tab.insert(0, "asset", asset)
        tab["S0"] = S0
        tab["asof"] = s.index[-1].date()
        all_rows.append(tab)
        unit = "index=100" if asset == "ALTS" else "USD"
        print(f"\n--- {asset}  S0={S0:,.2f} ({unit}) as of {s.index[-1].date()}  "
              f"ann.vol(1y)={vol_now * np.sqrt(365):.0%}  GARCH a+b={sims['_garch_persist']:.3f}  "
              f"analog events={list(replays)}")
        show = tab[tab.model.isin(["NEUTRAL_BLEND", "analog", "garch_t", "merton"])].copy()
        for c in ("p5", "p25", "p50", "p75", "p95"):
            show[c] = (show[c] / S0 - 1) * 100
        show = show.set_index(["horizon", "model"]).loc[list(HORIZONS)]
        print("  % change from S0 (percentiles) and probabilities:")
        print(show[["p5", "p25", "p50", "p75", "p95", "p_up", "p_down20", "p_up20"]]
              .round(2).to_string())
        print("  replay (each past midterm's vol-scaled path applied to today), % change:")
        hs = list(HORIZONS.values())
        for d, cum in replays.items():
            print(f"    {d}: " + "  ".join(f"{hk} {np.expm1(cum[h - 1]) * 100:+.1f}" for hk, h in zip(HORIZONS, hs)))
    out = pd.concat(all_rows)
    out.to_csv(OUT_SIM, index=False)
    return out


# ── part 3: validation ───────────────────────────────────────
def loo_midterms():
    """Fit on data strictly before each past midterm, analog = earlier midterms only."""
    print("\n=== PART 3a: out-of-sample at past midterms (PIT: 0.50 = realized hit the median, "
          "<0.05/>0.95 = outside the 90% band) ===")
    rows = []
    for asset in ("BTC", "ETH", "ALTS"):
        for i, d in enumerate(MIDTERMS):
            t0 = pd.Timestamp(d)
            full = analog_series(asset, d) if asset == "ALTS" and d in ALT_BASKETS else (
                None if asset == "ALTS" else load(asset))
            if full is None or t0 not in full.index or full[:t0].size < 900:
                continue
            hist = full[:t0]
            lr = np.log(hist).diff().dropna()
            S0 = float(hist.iloc[-1])
            src, _ = analog_for(asset, MIDTERMS[:i], lr.iloc[-365:].std())
            sims = simulate(lr, S0, src, n=5000, n_garch=2000)
            for model, arr in sims.items():
                if model.startswith("_"):
                    continue
                for j, (hk, h) in enumerate(HORIZONS.items()):
                    t1 = t0 + pd.Timedelta(days=h)
                    if t1 in full.index:
                        rows.append(dict(asset=asset, midterm=d, model=model, horizon=hk,
                                         realized=full[t1] / S0 - 1, pit=float((arr[:, j] < full[t1]).mean())))
    loo = pd.DataFrame(rows)
    print(loo.pivot_table(index=["asset", "midterm", "model"], columns="horizon", values="pit")[list(HORIZONS)]
          .round(2).to_string())
    return loo


def rolling_calibration(asset="BTC", start="2016-01-01", step_days=30):
    print(f"\n=== PART 3b: rolling-origin calibration, {asset}, every {step_days}d since {start} ===")
    s = load(asset)
    lr_all = np.log(s).diff().dropna()
    hs = {k: v for k, v in HORIZONS.items() if k in ("1w", "1m", "3m", "1y")}
    origins = pd.date_range(start, s.index[-1] - pd.Timedelta(days=7), freq=f"{step_days}D")
    rows = []
    for t0 in origins:
        lr = lr_all[:t0]
        S0 = float(s[t0])
        sims = simulate(lr, S0, None, n=3000, n_garch=1000)
        for model, arr in sims.items():
            if model.startswith("_"):
                continue
            for j, (hk, h) in enumerate(HORIZONS.items()):
                if hk not in hs:
                    continue
                t1 = t0 + pd.Timedelta(days=h)
                if t1 in s.index:
                    rows.append(dict(model=model, horizon=hk, t0=t0, pit=float((arr[:, j] < s[t1]).mean())))
    cal = pd.DataFrame(rows)
    cal.to_csv(OUT_CALIB, index=False)
    g = cal.groupby(["horizon", "model"])["pit"]
    summ = pd.DataFrame({
        "n_origins": g.size(),
        "in_90band": g.apply(lambda x: ((x > 0.05) & (x < 0.95)).mean()),
        "in_50band": g.apply(lambda x: ((x > 0.25) & (x < 0.75)).mean()),
        "mean_pit": g.mean(),   # >0.5 = realized ran above the forecast median (missed drift)
    }).loc[list(hs)]
    print("targets: in_90band 0.90, in_50band 0.50, mean_pit 0.50")
    print(summ.round(2).to_string())
    return cal


def _hyperliquid(coin):
    """Hyperliquid perp daily closes (the venue the bot trades; kPEPE/kBONK in its own units)."""
    def fetch():
        r = requests.post("https://api.hyperliquid.xyz/info", timeout=30,
                          json={"type": "candleSnapshot", "req": {"coin": coin, "interval": "1d",
                                                                  "startTime": 1_600_000_000_000,
                                                                  "endTime": int(time.time() * 1000)}})
        r.raise_for_status()
        rows = r.json()
        if not rows:
            return None
        s = pd.Series({pd.to_datetime(x["t"], unit="ms"): float(x["c"]) for x in rows})
        return s[~s.index.duplicated()].sort_index()
    try:
        s = _cached(f"hl_{coin}", fetch)
    except requests.RequestException:
        return None
    if s is None:
        return None
    s = s[(s.index < TODAY) & (s > 0)]
    return s.asfreq("D").ffill()


def load_coin(c):
    """Binance for long history (event/analog windows), Hyperliquid for anything Binance
    lacks or stopped quoting (e.g. XMR delisted 2024). Returns (event_series, log_returns, S0)."""
    b = load(BINANCE_SYM.get(c, c))
    hl = _hyperliquid(c)
    if b is not None and len(b) and b.index[-1] < TODAY - pd.Timedelta(days=3):
        stale_b = b
    else:
        stale_b = None
    if b is None and hl is None:
        return None, None, None
    lr_b = np.log(b).diff().dropna() if b is not None else pd.Series(dtype=float)
    if b is not None and hl is not None and len(hl) > len(b):
        b = None     # late Binance listing (e.g. HYPE): Hyperliquid has the longer history
        lr = np.log(hl).diff().dropna()
    elif stale_b is None and b is not None:
        lr = lr_b
    else:
        lr_h = np.log(hl).diff().dropna() if hl is not None else pd.Series(dtype=float)
        # join without the return across the delisting gap
        lr = pd.concat([lr_b, lr_h[lr_h.index > (lr_b.index[-1] if len(lr_b) else pd.Timestamp(0))]])
    S0 = float(hl.iloc[-1]) if hl is not None else float(b.iloc[-1])
    return (b if b is not None else hl), lr, S0


def per_coin(coins):
    """Event returns + bootstrap/analog forecast for each coin on its own."""
    print(f"\n=== PER-COIN: {len(coins)} alts ===")
    ev_rows, fc_rows = [], []
    for c in coins:
        s, lr, S0 = load_coin(c)
        if s is None or len(lr) < 200:
            print(f"  {c}: not enough history, skipped")
            continue
        for d in MIDTERMS:
            t0 = pd.Timestamp(d)
            if t0 in s.index:
                ev_rows.append(dict(coin=c, midterm=d, **{hk: fwd_ret(s, t0, h) for hk, h in HORIZONS.items()}))
        src, replays = analog_returns(s, MIDTERMS, lr.iloc[-365:].std())
        tab = summarize(simulate(lr, S0, src, n=10_000, n_garch=2000), S0)
        tab.insert(0, "coin", c)
        tab["S0"] = S0
        tab["history_days"] = len(lr)
        tab["analog_events"] = "+".join(d[:4] for d in replays)
        fc_rows.append(tab)
    ev = pd.DataFrame(ev_rows)
    fc = pd.concat(fc_rows)
    ev.to_csv(os.path.join(SUITE_DIR, "midterm_study_alts_events.csv"), index=False)
    fc.to_csv(os.path.join(SUITE_DIR, "midterm_study_alts_forecast.csv"), index=False)
    return ev, fc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-calib", action="store_true")
    ap.add_argument("--alts", nargs="*", help="per-coin run only, e.g. --alts SOL XRP")
    a = ap.parse_args()
    pd.set_option("display.width", 200)
    if a.alts is not None:
        per_coin(a.alts or PER_COIN_ALTS)
        return
    event_study()
    forecast_now()
    loo_midterms()
    if not a.no_calib:
        rolling_calibration()
    print(f"\nwrote {OUT_EVENTS}, {OUT_SIM}" + ("" if a.no_calib else f", {OUT_CALIB}"))


if __name__ == "__main__":
    main()
