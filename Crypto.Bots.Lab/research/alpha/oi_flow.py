"""New alpha source test: does open-interest flow predict BTC-hedged returns? (2026-11-28)

Read-only. Data: the parent bot's oi_snapshot_log.csv (every Hyperliquid perp's open interest,
funding, mark and day volume, ~every 17 min since 2026-10-28; gaps where the bot was off).

Who loses to us, if it works: leveraged traders who pile into a move (OI up WITH price) or
against it (OI up AGAINST price), and get squeezed or stopped as positions unwind.

Per coin and hour (coins with >= $2M day volume, hours with >= 15 of them):
  features   dOI_4h, dOI_24h       log change in open interest
             dP_4h, dP_24h         log change in mark
             crowd_24h = dOI_24h x sign(dP_24h)   OI built WITH the move (+) or against it (-)
             funding               current hourly funding
             oi_turn = OI x mark / day volume     how much position per unit of trading
  target     forward 4h / 24h return of the coin MINUS beta x BTC's (beta: 168h rolling, known
             at t) -- what a BTC-hedged position earns
  test       cross-sectional Spearman IC every hour; the IC series sampled every h hours (no
             overlap) -> mean, t (Newey-West, 3 lags), same sign in both halves of the sample;
             Benjamini-Hochberg at q = 0.10 over every feature x horizon; and the top-minus-
             bottom quintile hedged return net of costs (taker + slippage, both legs, in and out).

    python research/alpha/oi_flow.py
"""
import os

import numpy as np
import pandas as pd
import statsmodels.api as sm

HERE = os.path.dirname(os.path.abspath(__file__))
OI = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(HERE))), "Crypto.Quant.AI.Bot.Auto",
                  "oi_snapshot_log.csv")
OUT = os.path.join(HERE, "out")
MIN_VLM, BETA_H = 2e6, 168
COST = 2 * 2 * (0.00045 + 0.0002)          # coin + hedge leg, in and out


def panels():
    d = pd.read_csv(OI, parse_dates=["timestamp"])
    d["h"] = d.timestamp.dt.floor("h")
    last = d.sort_values("timestamp").groupby(["h", "coin"]).last()
    P = {k: last[k].unstack() for k in ("open_interest", "funding", "mark_px", "day_ntl_vlm")}
    idx = pd.date_range(P["mark_px"].index.min(), P["mark_px"].index.max(), freq="h")
    P = {k: v.reindex(idx) for k, v in P.items()}
    return P


def bh(p, q=0.10):
    p = np.asarray(p, float)
    order = np.argsort(p)
    ok = p[order] <= q * np.arange(1, len(p) + 1) / len(p)
    k = np.max(np.nonzero(ok)[0]) + 1 if ok.any() else 0
    out = np.zeros(len(p), bool)
    out[order[:k]] = True
    return out


def main():
    os.makedirs(OUT, exist_ok=True)
    P = panels()
    px, oi, fund, vlm = P["mark_px"], P["open_interest"], P["funding"], P["day_ntl_vlm"]
    lp, loi = np.log(px), np.log(oi.where(oi > 0))
    r1 = lp.diff()                                                  # hourly log returns (NaN across gaps)
    b = r1["BTC"]
    beta = (r1.rolling(BETA_H, min_periods=48).cov(b) .div(b.rolling(BETA_H, min_periods=48).var(), axis=0)).clip(-1, 4)
    feats = {"dOI_4h": loi.diff(4), "dOI_24h": loi.diff(24), "dP_4h": lp.diff(4), "dP_24h": lp.diff(24),
             "funding": fund, "oi_turn": np.log(oi * px / vlm.where(vlm > 0))}
    feats["crowd_24h"] = feats["dOI_24h"] * np.sign(feats["dP_24h"])
    uni = (vlm >= MIN_VLM) & px.notna()
    rows, ls_rows = [], []
    for h in (4, 24):
        fwd = lp.shift(-h) - lp                                     # NaN if the window crosses a gap
        target = fwd.sub(beta.mul(fwd["BTC"], axis=0), fill_value=np.nan).drop(columns="BTC")
        for name, F in feats.items():
            F = F.drop(columns="BTC").where(uni.drop(columns="BTC"))
            ic = F.rank(axis=1).corrwith(target.where(F.notna()).rank(axis=1), axis=1, method="pearson")
            n_coins = F.notna().sum(axis=1)
            ic = ic[(n_coins >= 15) & ic.notna()]
            if len(ic) < 20:
                continue
            ic_s = ic.iloc[::h]                                     # non-overlapping samples
            m = sm.OLS(ic_s.values, np.ones(len(ic_s))).fit(cov_type="HAC", cov_kwds={"maxlags": 3})
            half = len(ic_s) // 2
            # top-minus-bottom quintile, hedged, net of costs, per non-overlapping period
            q_hi = F.rank(axis=1, pct=True) >= 0.8
            q_lo = F.rank(axis=1, pct=True) <= 0.2
            spread = (target.where(q_hi).mean(axis=1) - target.where(q_lo).mean(axis=1)).reindex(ic_s.index) - COST
            rows.append({"feature": name, "h": h, "periods": len(ic_s), "mean_IC": round(ic_s.mean(), 4),
                         "t": round(float(m.tvalues[0]), 2), "p": float(m.pvalues[0]),
                         "IC_1st_half": round(ic_s.iloc[:half].mean(), 4), "IC_2nd_half": round(ic_s.iloc[half:].mean(), 4),
                         "q5_minus_q1_net_bp": round(1e4 * spread.mean(), 1),
                         "q5_minus_q1_t": round(spread.mean() / spread.std() * np.sqrt(spread.notna().sum()), 2)})
    R = pd.DataFrame(rows)
    R["BH_10%"] = bh(R["p"].values)
    R["both_halves"] = np.sign(R.IC_1st_half) == np.sign(R.IC_2nd_half)
    R["p"] = R["p"].round(4)
    R.to_csv(os.path.join(OUT, "oi_flow.csv"), index=False)
    pd.set_option("display.width", 250)
    print(f"hours {len(px)}, coins {px.shape[1]}, median coins in universe {int(uni.sum(axis=1).median())}")
    print(R.sort_values("p").to_string(index=False))


if __name__ == "__main__":
    main()
