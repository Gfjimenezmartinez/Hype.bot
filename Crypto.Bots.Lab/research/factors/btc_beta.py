"""Is each bot's P&L edge (alpha), or just exposure to BTC and the alt market (beta)? (2026-11-28)

Read-only research, ESE 4261 style: a two-factor time-series regression with
Newey-West (HAC) standard errors, which allow for autocorrelated, heteroskedastic residuals.

    r_bot,t = alpha + b_btc * r_BTC,t + b_alt * (r_ALT,t - r_BTC,t) + e_t

  r_bot   the book's daily return, from its own equity.csv (main and shadow)
  r_BTC   BTC daily return
  r_ALT   equal-weighted daily return of the replay universe (Binance top perps) --
          "alts beyond BTC" is the second factor, so b_alt measures alt-specific tilt

Sources
  A  Binance multi-year replay  ~/.cryptobotslab/replay_bn/runs/<latest>   (2022 -> now)
  B  Hyperliquid replay         ~/.cryptobotslab/replay/runs/2026-11-27_2012 (~163 days)
  C  b7 / b33 per trade (15m replay, research/distribution): trade R regressed on BTC's
     move over the same holding window, in units of the trade's stop -- the intercept is
     the R a trade earns when BTC goes nowhere.

Output: research/factors/out/btc_beta.csv and .md
    python research/factors/btc_beta.py
"""
import glob
import json
import os

import numpy as np
import pandas as pd
import statsmodels.api as sm

HERE = os.path.dirname(os.path.abspath(__file__))
LAB = os.path.dirname(os.path.dirname(HERE))
HOME = os.path.expanduser("~")
BN_HIST = os.path.join(HOME, ".cryptobotslab", "replay_bn", "hist")
RUNS = [("A_binance_2022+", r) for r in sorted(glob.glob(os.path.join(HOME, ".cryptobotslab", "replay_bn", "runs", "2026-*")))]     + [("B_hyperliquid_163d", os.path.join(HOME, ".cryptobotslab", "replay", "runs", "2026-11-27_2012"))]
DIST = os.path.join(LAB, "research", "distribution", "out")
OUT = os.path.join(HERE, "out")
MIN_DAYS = 60
HAC_LAGS = 5


def factors():
    """Daily BTC return and EW alt-universe return, indexed by UTC day (close-to-close)."""
    coins = json.load(open(os.path.join(BN_HIST, "universe.json")))["coins"][:60]
    px = {}
    for c in coins:
        p = os.path.join(BN_HIST, f"{c}_1d.pkl")
        if os.path.exists(p):
            d = pd.read_pickle(p)
            px[c] = d["c"]
    P = pd.DataFrame(px).sort_index()
    P.index = P.index + pd.Timedelta("1D")             # bar open -> close time (= next day 00:00)
    R = P.pct_change(fill_method=None).clip(-0.9, 3.0)
    f = pd.DataFrame({"btc": R["BTC"], "alt": R.mean(axis=1, skipna=True)})
    f["alt_x"] = f["alt"] - f["btc"]
    return f.dropna()


def daily_returns(eq_path):
    e = pd.read_csv(eq_path, parse_dates=["time"]).set_index("time")["equity"].astype(float)
    d = e.resample("1D").last().dropna()
    d.index = d.index + pd.Timedelta("1D")              # last equity of day D ~ close of day D
    return d.pct_change().dropna()


def regress(y, X, lags=HAC_LAGS):
    X = sm.add_constant(X)
    m = sm.OLS(y, X, missing="drop").fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    return m


def book_rows(f):
    rows = []
    for src, root in RUNS:
        if not os.path.isdir(root):
            continue
        for bot_dir in sorted(glob.glob(os.path.join(root, "b*"))):
            for sub in ("", "shadow"):
                p = os.path.join(bot_dir, sub, "equity.csv")
                if not os.path.exists(p):
                    continue
                r = daily_returns(p)
                df = pd.concat([r.rename("y"), f], axis=1, join="inner").dropna()
                if len(df) < MIN_DAYS or df["y"].std() == 0:
                    continue
                m = regress(df["y"], df[["btc", "alt_x"]])
                a, ta = m.params["const"], m.tvalues["const"]
                resid_sd = np.sqrt(m.mse_resid)
                rows.append({"source": src, "bot": os.path.basename(bot_dir), "book": sub or "main", "days": len(df),
                             "ret_ann%": round(100 * 365 * df["y"].mean(), 1),
                             "alpha_ann%": round(100 * 365 * a, 1), "alpha_t": round(ta, 2),
                             "beta_btc": round(m.params["btc"], 3), "t_btc": round(m.tvalues["btc"], 1),
                             "beta_altx": round(m.params["alt_x"], 3), "t_altx": round(m.tvalues["alt_x"], 1),
                             "R2": round(m.rsquared, 3),
                             "beta_share%": round(100 * (1 - 365 * a / (365 * df["y"].mean())), 0) if df["y"].mean() > 0 else np.nan,
                             "alpha_sharpe": round(a / resid_sd * np.sqrt(365), 2) if resid_sd > 0 else np.nan})
    df = pd.DataFrame(rows)
    # the same bot replayed in several runs of one source: keep the latest run (runs are sorted)
    return df.drop_duplicates(["source", "bot", "book"], keep="last").to_dict("records")


def btc_path():
    """BTC 15m closes (Hyperliquid replay history) for per-trade co-moves."""
    d = pd.read_pickle(os.path.join(HOME, ".cryptobotslab", "replay", "hist", "BTC_15m.pkl"))["c"]
    d = d.sort_index()
    d.index = d.index + pd.Timedelta("15min")            # bar open -> close time
    return d


def trade_rows():
    rows = []
    btc = btc_path()
    for tag, name in (("f15", "b7_momentum (15m replay)"), ("b33_15m", "b33_momentum_short_v2 (15m replay)")):
        p = os.path.join(DIST, f"b7_timeframes_trades_{tag}.csv")
        if not os.path.exists(p):
            continue
        t = pd.read_csv(p, parse_dates=["time", "exit_time"], low_memory=False)
        t = t[t.tf == "15m"]
        q = pd.Timedelta("15min")                        # trades enter at the signal bar's close and
        b0 = btc.reindex((t["time"] + q).values, method="ffill").values       # exit by the exit bar's close
        b1 = btc.reindex((t["exit_time"] + q).values, method="ffill").values
        t = t.assign(btc_move=(b1 / b0 - 1))
        # BTC's move over the trade in the trade's own R units and direction: +1 = BTC moved one stop
        # distance in the trade's favour
        t["btc_r"] = t["side"] * t["btc_move"] / t["stop_pct"]
        for book in ("shadow", "main"):
            for side_name, sel in (("all", t.side != 0), ("shorts", t.side < 0), ("longs", t.side > 0)):
                x = t[(t.book == book) & sel & np.isfinite(t.btc_r) & np.isfinite(t.r)]
                if len(x) < 30:
                    continue
                # cluster by day: trades on the same day share the market
                X = sm.add_constant(x[["btc_r"]])
                m = sm.OLS(x["r"], X).fit(cov_type="cluster", cov_kwds={"groups": x["time"].dt.floor("D").factorize()[0]})
                no_btc = x[x.btc_r.abs() < 0.25]["r"]
                rows.append({"source": "C_per_trade_15m", "bot": name, "book": book, "sides": side_name, "trades": len(x),
                             "mean_R": round(x.r.mean(), 3), "alpha_R": round(m.params["const"], 3),
                             "alpha_t": round(m.tvalues["const"], 2), "beta_btc_r": round(m.params["btc_r"], 3),
                             "t_btc": round(m.tvalues["btc_r"], 1), "R2": round(m.rsquared, 3),
                             "btc_r_mean": round(x.btc_r.mean(), 3),
                             "mean_R_when_btc_flat": round(no_btc.mean(), 3) if len(no_btc) >= 30 else np.nan,
                             "n_btc_flat": len(no_btc)})
    return rows


def main():
    os.makedirs(OUT, exist_ok=True)
    f = factors()
    A = pd.DataFrame(book_rows(f))
    C = pd.DataFrame(trade_rows())
    A.to_csv(os.path.join(OUT, "btc_beta_books.csv"), index=False)
    C.to_csv(os.path.join(OUT, "btc_beta_trades.csv"), index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 200)
    print(A.sort_values(["source", "alpha_t"], ascending=[True, False]).to_string(index=False))
    print(C.to_string(index=False))
    with open(os.path.join(OUT, "btc_beta.md"), "w", encoding="utf-8") as fh:
        fh.write("# BTC / alt factor regressions (2026-11-28)\n\nDaily book returns on BTC and EW-alts-minus-BTC, "
                 f"Newey-West SE ({HAC_LAGS} lags). alpha_ann% = intercept x 365.\n\n")
        fh.write(A.sort_values(["source", "alpha_t"], ascending=[True, False]).to_markdown(index=False))
        fh.write("\n\n## Per trade (15m replay): trade R on BTC's move over the trade, in R units\n\n")
        fh.write(C.to_markdown(index=False) + "\n")


if __name__ == "__main__":
    main()
