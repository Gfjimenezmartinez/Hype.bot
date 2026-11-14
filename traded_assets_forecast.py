"""
Forward statistical outlook for every asset the bot has traded (2026-11-13,
user request: "for all the assets we have traded use our quant research to see
future statistical behavior and forecast price for 1d, 1wk, 1mnth, etc").
Read-only, public data. Nothing here places or changes orders.

1) Price distribution per horizon (1d, 1w, 1m, 3m, 6m, 1y): midterm_study's
   neutral models -- GBM, Merton jump-diffusion, GARCH(1,1)-t, stationary
   block bootstrap -- each with ZERO drift, mixed equal-weight (NEUTRAL_BLEND).
   These are ranges, not directional calls: the median sits ~at today's price
   by construction. midterm_study validated the band coverage on BTC since 2016.

2) Directional read from the live planner's own tools on the trailing 365
   daily bars: HMM regime, GARCH daily vol, Kalman+MRAC 5-day forecast,
   Butterworth trend, quantile-extreme flag, 4h EMA50 side, plus realized
   1w/1m momentum.

3) Is the directional read worth anything? The 5-day Kalman+MRAC forecast is
   scored against what actually happened 5 days later, on every coin-day the
   meanrevert study (cache/mr_study) has replayed: hit rate of its sign and
   rank correlation with the realized return.

Usage: python traded_assets_forecast.py
Writes traded_assets_forecast.csv (one row per asset x horizon) and
traded_assets_signals.csv (one row per asset).
"""
import glob
import importlib
import io
import contextlib
import os
import warnings

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

warnings.filterwarnings("ignore")
SUITE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_FC = os.path.join(SUITE_DIR, "traded_assets_forecast.csv")
OUT_SIG = os.path.join(SUITE_DIR, "traded_assets_signals.csv")
MR_DIR = os.path.join(SUITE_DIR, "cache", "mr_study")
HL_NAME = {"KPEPE": "kPEPE", "KSHIB": "kSHIB", "KBONK": "kBONK"}


def traded_assets():
    keys = set()
    for p in ["main_trades_log.csv"]:
        d = pd.read_csv(os.path.join(SUITE_DIR, p))
        for k in d["key"].dropna():
            keys.update(k.split("/"))
    return sorted(keys)


def directional(coin):
    import data_loader as dl
    tp = importlib.import_module("17_trade_planner")
    rd = importlib.import_module("15_regime_detection")
    sym = dl.SYMBOLS.get(coin.upper()) or f"{HL_NAME.get(coin, coin)}/USDC:USDC"
    with contextlib.redirect_stdout(io.StringIO()):
        df = dl.fetch_ohlcv(sym)
        if df is None or len(df) < 60:
            return {}
        r = df["log_return"].dropna()
        reg_id, reg_name, _ = rd.detect_regime(df)
        vol = tp.estimate_volatility(r)
        fc, _, src = tp.forecast_return(r, horizon=5, df=df, ticker=None)
        trend, strength = tp.detect_trend(df["close"].iloc[:-1])
        q = tp.quantile_extreme_signal(r, lookback=60)
        side4h = None
        try:
            h1 = dl.fetch_intraday(sym, interval="1h", limit=1000)
            c4 = h1["close"].resample("4h").last().dropna()
            side4h = "above" if c4.iloc[-1] > c4.ewm(span=50, adjust=False).mean().iloc[-1] else "below"
        except Exception:
            pass
    c = df["close"]
    return dict(regime=reg_name, garch_daily_vol_pct=round(vol["current_vol"] * 100, 2),
                kalman_mrac_5d_pct=round(fc * 100, 2), trend=trend, trend_strength=round(strength, 3),
                quantile_extreme=q["direction"] or "-", price_vs_4h_ema50=side4h or "?",
                ret_1w_pct=round((c.iloc[-1] / c.iloc[-8] - 1) * 100, 1) if len(c) > 8 else np.nan,
                ret_1m_pct=round((c.iloc[-1] / c.iloc[-31] - 1) * 100, 1) if len(c) > 31 else np.nan)


def forecast_skill():
    """Score the 5d Kalman+MRAC forecast on every replayed coin-day."""
    rows = []
    for p in glob.glob(os.path.join(MR_DIR, "*.pkl")):
        if p.endswith("_4h.pkl"):
            continue
        f = pd.read_pickle(p).sort_values("date").reset_index(drop=True)
        if len(f) < 30:
            continue
        f["fwd5"] = np.log(f["close"].shift(-5) / f["close"])
        f["coin"] = os.path.basename(p)[:-4]
        rows.append(f.dropna(subset=["fwd5"]))
    if not rows:
        return None, None
    a = pd.concat(rows)
    a = a[a.fc_total != 0]

    def score(g):
        return pd.Series(dict(n=len(g), hit_pct=round((np.sign(g.fc_total) == np.sign(g.fwd5)).mean() * 100, 1),
                              rank_corr=round(spearmanr(g.fc_total, g.fwd5)[0], 3),
                              up_base_rate_pct=round((g.fwd5 > 0).mean() * 100, 1)))
    by_coin = a.groupby("coin").apply(score)
    pooled = score(a)
    big = a[a.fc_total.abs() > a.fc_total.abs().quantile(0.8)]
    pooled_big = score(big) if len(big) > 30 else None
    by_regime = a.groupby("regime").apply(score)
    return dict(pooled=pooled, pooled_top20pct=pooled_big, by_regime=by_regime,
                coins=a.coin.nunique(), since=a.date.min()), by_coin


def main():
    ms = importlib.import_module("midterm_study")
    assets = traded_assets()
    print(f"Traded assets ({len(assets)}): {', '.join(assets)}\n")
    fc_rows, sig_rows = [], []
    for coin in assets:
        hl = HL_NAME.get(coin, coin)
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                b, h = ms.load(ms.BINANCE_SYM.get(hl, hl)), ms._hyperliquid(hl)
                if h is not None and (b is None or b.index[-1] < h.index[0]):
                    # Binance ticker ended before the Hyperliquid listing began: a
                    # different token reusing the name (LIT = Litentry on Binance)
                    lr, S0 = np.log(h).diff().dropna(), float(h.iloc[-1])
                else:
                    _, lr, S0 = ms.load_coin(hl)
        except Exception as e:
            print(f"{coin}: no data ({e})")
            continue
        if lr is None or len(lr) < 120:
            print(f"{coin}: too little history")
            continue
        sims = ms.simulate(lr, S0)
        s = ms.summarize(sims, S0)
        s = s[s.model == "NEUTRAL_BLEND"].drop(columns="model")
        for _, r in s.iterrows():
            fc_rows.append(dict(asset=coin, price=S0, horizon=r.horizon,
                                p5=r.p5, p25=r.p25, p50=r.p50, p75=r.p75, p95=r.p95,
                                p5_pct=(r.p5 / S0 - 1) * 100, p25_pct=(r.p25 / S0 - 1) * 100,
                                p75_pct=(r.p75 / S0 - 1) * 100, p95_pct=(r.p95 / S0 - 1) * 100,
                                p_up=r.p_up, p_down20=r.p_down20, p_up20=r.p_up20,
                                history_days=len(lr)))
        try:
            d = directional(coin)
        except Exception as e:
            d = {"error": str(e)[:80]}
        sig_rows.append(dict(asset=coin, price=S0, history_days=len(lr), **d))
        print(f"{coin:6s} done ({len(lr)} days)", flush=True)

    fc = pd.DataFrame(fc_rows)
    sig = pd.DataFrame(sig_rows)
    fc.to_csv(OUT_FC, index=False)
    sig.to_csv(OUT_SIG, index=False)

    pd.set_option("display.width", 220)
    print("\n=== 90% / 50% price ranges (neutral model blend) ===")
    for h in ("1d", "1w", "1m", "3m"):
        t = fc[fc.horizon == h][["asset", "price", "p5_pct", "p25_pct", "p75_pct", "p95_pct", "p_down20", "p_up20"]]
        print(f"\n-- {h} --")
        print(t.round(2).to_string(index=False))
    print("\n=== Directional read (live planner tools) ===")
    print(sig.to_string(index=False))

    skill, by_coin = forecast_skill()
    if skill:
        print(f"\n=== Kalman+MRAC 5d forecast skill: {skill['coins']} coins since {skill['since'].date()} ===")
        print("pooled:", skill["pooled"].to_dict())
        if skill["pooled_top20pct"] is not None:
            print("strongest 20% of forecasts:", skill["pooled_top20pct"].to_dict())
        print(skill["by_regime"].to_string())
    return fc, sig, skill, by_coin


if __name__ == "__main__":
    main()
