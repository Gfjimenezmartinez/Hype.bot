"""How long should b8 hold? Per-coin Ornstein-Uhlenbeck half-life vs the fixed 3 days
(stochastic processes / Rsafd, 2026-11-29). Read-only.

b8 fades an extreme daily move and gives up after 72h. If a coin's price reverts toward its
recent mean like an OU process, dX = -kappa X dt + sigma dW, the natural hold is set by its
half-life ln2 / kappa: slow reverters need longer, fast ones less.

  X_t       = ln close_t - EMA20(ln close)_t                     (daily, per coin)
  fit       X_t = a + phi X_{t-1} + e  by OLS on the 365 days BEFORE the entry
  half-life = -ln 2 / ln phi  (phi in (0, 1); otherwise no reversion -> b8's 72h)

b8's replayed SHADOW trades (same entries, stops, targets, ratchet) are re-walked on 1h bars
with hold-time rules fixed before any result:
  H72      b8 (validates the re-walk)
  H48 / H120 / H168   fixed alternatives, to see whether the hold matters at all
  OU1      hold = half-life,     clipped to 1-10 days
  OU2      hold = 2 x half-life, clipped to 1-10 days
An OU rule earns a bot only if it beats b8 AND the best fixed hold on Binance 2022+ and,
out of venue, on Hyperliquid.

    python research/ou/ou_hold.py
"""
import os
import sys

import numpy as np
import pandas as pd
import statsmodels.api as sm

HERE = os.path.dirname(os.path.abspath(__file__))
LAB = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(LAB, "research", "evt"))
import evt_stops as E  # noqa: E402

OUT = os.path.join(HERE, "out")
BOT = "b8_meanrevert"
FIT_D, EMA_D, CLIP_D = 365, 20, (1, 10)
RATCHET = (0.025, 0.80)
VARIANTS = ["H72", "H48", "H120", "H168", "OU1", "OU2"]


def deviation(daily):
    lc = np.log(daily["c"])
    return lc - lc.ewm(span=EMA_D, adjust=False).mean()


def half_life_days(x):
    """OU half-life (days) from AR(1) on the deviation series; nan if no reversion."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) < 120:
        return np.nan
    m = sm.OLS(x[1:], sm.add_constant(x[:-1])).fit()
    phi = float(m.params[1])
    return float(-np.log(2) / np.log(phi)) if 0 < phi < 1 else np.nan


def run(venue):
    run_dir, hist = E.SOURCES[venue]
    tr = pd.read_csv(os.path.join(run_dir, BOT, "shadow", "trades.csv"), parse_dates=["entry_time", "exit_time"])
    tr = tr[tr.exit_reason != "replay end"]
    B, devs, rows = E.Bars(hist), {}, []
    for t in tr.itertuples():
        d, h1 = B.daily(t.coin), B.hourly(t.coin)
        if d is None or h1 is None:
            continue
        if t.coin not in devs:
            devs[t.coin] = deviation(d)
        x = devs[t.coin]
        x = x[(x.index < t.entry_time.floor("D")) & (x.index >= t.entry_time - pd.Timedelta(days=FIT_D))]
        hl = half_life_days(x.values)
        side = 1 if t.direction == "LONG" else -1
        px, stop = float(t.entry_px), float(t.init_stop)
        tg = pd.to_numeric(t.target, errors="coerce")
        target = tg if tg == tg else None
        holds = {"H72": 72, "H48": 48, "H120": 120, "H168": 168,
                 "OU1": 24 * float(np.clip(hl, *CLIP_D)) if hl == hl else 72,
                 "OU2": 24 * float(np.clip(2 * hl, *CLIP_D)) if hl == hl else 72}
        row = {"venue": venue, "coin": t.coin, "side": side, "entry_time": t.entry_time, "half_life_d": hl,
               "replay_R": pd.to_numeric(t.r_multiple, errors="coerce")}
        for v, h in holds.items():
            row[v] = E.walk(h1, side, t.entry_time, px, stop, target, h, RATCHET)
            row[v + "_h"] = h
        rows.append(row)
    return pd.DataFrame(rows)


def summarise(df):
    out = []
    for venue, x in df.groupby("venue"):
        x = x.dropna(subset=VARIANTS)
        day = x.entry_time.dt.floor("D").factorize()[0]
        half = x.entry_time < x.entry_time.quantile(0.5)
        for v in VARIANTS:
            m = sm.OLS(x[v], np.ones(len(x))).fit(cov_type="cluster", cov_kwds={"groups": day})
            dif = x[v] - x["H72"]
            md = sm.OLS(dif, np.ones(len(x))).fit(cov_type="cluster", cov_kwds={"groups": day})
            dp = (0.01 * x[v]).groupby(x.entry_time.dt.floor("D")).sum()
            dp = dp.reindex(pd.date_range(dp.index.min(), dp.index.max(), freq="D"), fill_value=0.0)
            out.append({"venue": venue, "variant": v, "trades": len(x),
                        "med_hold_h": float(x[v + "_h"].median()), "mean_R": round(float(x[v].mean()), 3),
                        "t": round(float(m.tvalues.iloc[0]), 2),
                        "vs_H72_R": round(float(dif.mean()), 3),
                        "vs_H72_t": round(float(md.tvalues.iloc[0]), 2) if v != "H72" else np.nan,
                        "R_1st_half": round(float(x[v][half].mean()), 3), "R_2nd_half": round(float(x[v][~half].mean()), 3),
                        "daily_sharpe": round(float(dp.mean() / dp.std() * np.sqrt(365)), 2)})
    return pd.DataFrame(out)


def main():
    os.makedirs(OUT, exist_ok=True)
    df = pd.concat([run(v) for v in E.SOURCES], ignore_index=True)
    df.to_csv(os.path.join(OUT, "ou_hold_trades.csv"), index=False)
    for v, x in df.dropna(subset=["H72", "replay_R"]).groupby("venue"):
        print(f"re-walk check {v}: n={len(x)} corr(H72, replay R)={x.H72.corr(x.replay_R):.3f}; "
              f"half-life median {x.half_life_d.median():.1f}d, no reversion in {x.half_life_d.isna().mean():.0%}")
    S = summarise(df)
    S.to_csv(os.path.join(OUT, "ou_hold_summary.csv"), index=False)
    pd.set_option("display.width", 250)
    print(S.to_string(index=False))


if __name__ == "__main__":
    main()
