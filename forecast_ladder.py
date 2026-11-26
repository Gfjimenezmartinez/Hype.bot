"""
Price forecast ranges for every traded asset, 15m -> 1 month (2026-11-14,
user request: "make a separate sheet for forecast for these same assets,
lower time frame to higher: 15m, 1h, 1d, 1wk, 1mth").
Read-only, public data. Nothing here places or changes orders.

These are RANGE forecasts -- where price will probably be at the end of each
horizon, with probabilities -- not directional calls. Every directional model
this repo has scored (bayes_fc_eval*.csv: BayesLinReg, Gaussian process,
EWMA at 15m / 1h / 1d; traded_assets_forecast's Kalman+MRAC 5d) hits the
sign about 50% of the time, i.e. no edge. The direction read is shown with
that score next to it, never as the forecast.

  15m, 1h        empirical next-bar returns of the last INTRADAY_WINDOW_DAYS (15m: 7d, 1h: 50d) on
                 Hyperliquid 15m / 1h bars. Window chosen by the walk-forward
                 coverage check this script prints (calibration()).
  1d, 1w, 1m     traded_assets_forecast.py's NEUTRAL_BLEND (GBM + Merton jump +
                 GARCH-t + block bootstrap, zero drift; midterm_study validated
                 its coverage on BTC since 2016). Run that script first --
                 this one reads traded_assets_forecast.csv.

Usage:  python traded_assets_forecast.py   (1d / 1w / 1m, ~minutes)
        python forecast_ladder.py          (adds 15m / 1h, writes forecast_ladder.csv)
"""
import contextlib
import io
import os
import time

import numpy as np
import pandas as pd

SUITE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(SUITE_DIR, "forecast_ladder.csv")
DAILY_FC = os.path.join(SUITE_DIR, "traded_assets_forecast.csv")
# Walk-forward check 2026-11-14 (19 coins), next-bar outside p5 / p95 / inside the 50% box,
# targets 5 / 5 / 50: 15m 7d 5.5/4.5/50.8 vs 30d 5.8/5.8/48.0; 1h 50d 5.0/5.0/50.3 vs 7d 5.9/6.1/48.8.
INTRADAY_WINDOW_DAYS = {"15m": 7, "1h": 50}
BARS_PER_DAY = {"15m": 96, "1h": 24}
PCTS = (5, 25, 50, 75, 95)
HORIZON_ORDER = ["15m", "1h", "1d", "1w", "1m"]


def _bars(coin, interval):
    import data_loader as dl
    sym = dl.SYMBOLS.get(coin) or dl.COMMON_SYMBOLS.get(coin) or f"{coin}/USDC:USDC"
    df = None
    for sy in dict.fromkeys([sym, f"{coin.upper()}/USDC:USDC"]):     # kPEPE trades as KPEPE on ccxt
        with contextlib.redirect_stdout(io.StringIO()):
            df = dl.fetch_intraday(sy, interval=interval, limit=5000)
        if df is not None and len(df) >= 200:
            break
    if df is None or len(df) < 200:
        return None
    return df.iloc[:-1]            # drop the forming bar


def band(r, window_bars):
    x = r[-window_bars:]
    return np.percentile(x, PCTS), float((x > 0).mean())


def calibration(series_by_coin, interval, windows_days=(7, 30, 50)):
    """Walk-forward: band from the last N days before each test bar, did the next
    bar land outside p5 / p95 / the 50% box? Targets 5 / 5 / 50."""
    out = []
    for days in windows_days:
        w = days * BARS_PER_DAY[interval]
        lo = hi = box = n = 0
        for r in series_by_coin.values():
            if len(r) < w + 200:
                continue
            for t in range(w, len(r) - 1, 7):           # every 7th bar keeps it quick
                p5, p25, _, p75, p95 = np.percentile(r[t - w:t], PCTS)
                y = r[t]
                lo += y < p5
                hi += y > p95
                box += p25 <= y <= p75
                n += 1
        if n:
            out.append({"interval": interval, "window_days": days, "tests": n, "% below p5": round(100 * lo / n, 1),
                        "% above p95": round(100 * hi / n, 1), "% inside 50% box": round(100 * box / n, 1)})
    return pd.DataFrame(out)


def main():
    import quantile_ladder
    coins = quantile_ladder.traded_coins()
    rows, series = [], {"15m": {}, "1h": {}}
    for coin in coins:
        for iv in ("15m", "1h"):
            df = _bars(coin, iv)
            time.sleep(1)
            if df is None:
                print(f"  {coin} {iv}: no data")
                continue
            close = df["close"].astype(float)
            r = np.diff(np.log(close.values))
            series[iv][coin] = r
            px = float(close.iloc[-1])
            (p5, p25, p50, p75, p95), p_up = band(r, INTRADAY_WINDOW_DAYS[iv] * BARS_PER_DAY[iv])
            rows.append({"asset": coin, "horizon": iv, "price": px, "as_of_utc": str(close.index[-1]),
                         **{f"p{p}": px * np.exp(v) for p, v in zip(PCTS, (p5, p25, p50, p75, p95))},
                         "p_up": p_up, "method": f"empirical, last {INTRADAY_WINDOW_DAYS[iv]}d of {iv} bars (walk-forward checked)",
                         "history": f"{min(len(r), INTRADAY_WINDOW_DAYS[iv] * BARS_PER_DAY[iv])} bars"})
        print(f"  {coin} done", flush=True)

    if os.path.exists(DAILY_FC):
        d = pd.read_csv(DAILY_FC)
        d = d[d["horizon"].isin(["1d", "1w", "1m"])]
        mtime = pd.Timestamp(os.path.getmtime(DAILY_FC), unit="s").strftime("%Y-%m-%d %H:%M")
        live = {str(r["asset"]).upper(): (r["price"], r["as_of_utc"]) for r in rows if r["horizon"] == "15m"}
        for _, r in d.iterrows():
            # The blend is zero-drift and multiplicative, so its range scales with the start price:
            # re-anchor it from the model's last daily close to the live 15m price.
            px, ts = live.get(str(r["asset"]).upper(), (r["price"], mtime))
            k = px / r["price"]
            rows.append({"asset": r["asset"], "horizon": r["horizon"], "price": px, "as_of_utc": ts,
                         **{f"p{p}": r[f"p{p}"] * k for p in PCTS}, "p_up": r["p_up"],
                         "method": "neutral model blend (GBM+jump+GARCH-t+bootstrap, zero drift), "
                                   "anchored to the live price",
                         "history": f"{int(r['history_days'])} days"})
    else:
        print(f"  {DAILY_FC} missing -- run traded_assets_forecast.py for 1d / 1w / 1m")

    fc = pd.DataFrame(rows)
    fc["asset"] = fc["asset"].map(lambda a: "kPEPE" if str(a).upper() == "KPEPE" else a)
    for p in PCTS:
        fc[f"p{p}_pct"] = 100 * (fc[f"p{p}"] / fc["price"] - 1)
    fc["horizon"] = pd.Categorical(fc["horizon"], HORIZON_ORDER, ordered=True)
    order = {c: i for i, c in enumerate(coins)}
    fc["_o"] = fc["asset"].map(lambda a: order.get(a, order.get(str(a).upper(), 99)))
    fc = fc.sort_values(["_o", "horizon"]).drop(columns="_o")
    fc.to_csv(OUT, index=False)
    print(f"\n{len(fc)} rows -> {OUT}")

    cal = pd.concat([calibration(series["15m"], "15m"), calibration(series["1h"], "1h")], ignore_index=True)
    cal.to_csv(os.path.join(SUITE_DIR, "forecast_ladder_calibration.csv"), index=False)
    print("\nIntraday band calibration (targets 5 / 5 / 50):")
    print(cal.to_string(index=False))
    return fc, cal


if __name__ == "__main__":
    main()
