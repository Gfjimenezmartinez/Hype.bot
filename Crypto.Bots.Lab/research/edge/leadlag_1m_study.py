"""Study #4a (docs/EDGE_RESEARCH_PLAN.md): does Hyperliquid follow Binance futures at a 1-minute horizon?

Historical, from 1m klines (HL keeps ~3.5 days of 1m bars; Binance USD-M klines are public).
Binance is a DATA source only. Per coin, on aligned minute closes:
  corr_lagk   corr(HL return in minute t, Binance return in minute t-k): k=0 is co-movement,
              k=1 is the lead a laptop could trade
  gap         log(BN close / HL close) minus its 60-min rolling mean (the venue basis moves
              slowly; only the deviation is a lag signal)
  beta_gap    regression of HL's NEXT-minute return on gap (positive = HL closes the gap)
  event       |gap z| in the top 2%: mean HL next-1m and next-5m move in the gap's direction,
              in bp, against the cost of a taker round trip (2*(4.5 + 2) = 13 bp)
Significance by hour clusters; BH across coins.
"""
import os
import sys

import numpy as np
import pandas as pd
import requests

HERE = os.path.dirname(os.path.abspath(__file__))
LAB = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, LAB)
from core import hl                                            # noqa: E402
from core.validation import cluster_t, benjamini_hochberg, two_sided_p   # noqa: E402

COST_RT_BP = 2 * (4.5 + 2.0)
OUT = os.path.join(HERE, "out")
BN = "https://fapi.binance.com/fapi/v1/klines"


def bn_klines(symbol, start_ms, end_ms):
    out, t = [], start_ms
    while t < end_ms:
        r = requests.get(BN, params={"symbol": symbol, "interval": "1m", "startTime": t, "limit": 1500}, timeout=20)
        r.raise_for_status()
        k = r.json()
        if not k:
            break
        out.extend(k)
        t = k[-1][0] + 60_000
    df = pd.DataFrame(out, columns=list(range(12)))
    df.index = pd.to_datetime(df[0], unit="ms")
    return df[4].astype(float).rename("bn")


def coins_to_test(n=30):
    names = hl.liquid_perps(min_day_vlm=5_000_000, top=n)
    return [c for c in names if not c.startswith("k")]           # kPEPE etc. are 1000x units on HL


def study_coin(coin):
    end = hl.now_ms()
    start = end - 4990 * 60_000
    h = hl._fetch_candles(coin, "1m", start, end)["c"].rename("hl")
    b = bn_klines(f"{coin}USDT", start, end)
    df = pd.concat([h, b], axis=1, join="inner").dropna()
    df = df[~df.index.duplicated()]
    if len(df) < 1000:
        return None
    rh, rb = np.log(df["hl"]).diff(), np.log(df["bn"]).diff()
    gap = np.log(df["bn"] / df["hl"])
    gap = gap - gap.rolling(60).mean()
    nxt1 = rh.shift(-1)
    nxt5 = np.log(df["hl"]).shift(-5) - np.log(df["hl"])
    d = pd.DataFrame({"rh": rh, "rb": rb, "gap": gap, "n1": nxt1, "n5": nxt5}).dropna()
    hour = d.index.floor("h")
    x = d["gap"] - d["gap"].mean()
    # OLS slope = mean of x*y/mean(x^2); hour-clustering those terms gives a robust t
    contrib = x * d["n1"] / (x ** 2).mean()
    beta, tb, nh = cluster_t(contrib, hour)
    zs = d["gap"] / d["gap"].rolling(1440, min_periods=240).std()
    ev = d[zs.abs() >= zs.abs().quantile(0.98)]
    s = np.sign(ev["gap"])
    m1, t1, ne = cluster_t(s * ev["n1"] * 1e4, ev.index.floor("h"))
    m5, t5, _ = cluster_t(s * ev["n5"] * 1e4, ev.index.floor("h"))
    return {"coin": coin, "minutes": len(d), "corr_lag0": round(d["rh"].corr(d["rb"]), 3),
            "corr_lag1": round(d["rh"].corr(d["rb"].shift(1)), 3),
            "corr_hl_leads": round(d["rb"].corr(d["rh"].shift(1)), 3),
            "beta_gap": round(beta, 3), "beta_t": round(tb, 2), "p_beta": two_sided_p(tb, nh - 1),
            "event_n": len(ev), "event_next1m_bp": round(m1, 2), "event_t1": round(t1, 2),
            "event_next5m_bp": round(m5, 2), "event_t5": round(t5, 2),
            "beats_cost_5m": bool(m5 > COST_RT_BP and t5 > 2)}


def main():
    os.makedirs(OUT, exist_ok=True)
    hl.WEIGHT_BUDGET_PER_MIN = 120          # shares the IP with the lab (350), collectors (250), parent bot
    rows = []
    for c in coins_to_test():
        try:
            r = study_coin(c)
        except Exception as e:
            print("skip", c, type(e).__name__, e, flush=True)
            continue
        if r:
            rows.append(r)
            print(c, "done", flush=True)
    res = pd.DataFrame(rows)
    res["bh_beta"] = benjamini_hochberg(res["p_beta"].fillna(1).values, q=0.10)
    res.drop(columns=["p_beta"]).to_csv(os.path.join(OUT, "leadlag_1m.csv"), index=False)
    pd.set_option("display.width", 250)
    print(f"\ncost of a taker round trip: {COST_RT_BP:.0f} bp\n")
    print(res.drop(columns=["p_beta"]).to_string(index=False))
    print(f"\ncoins where HL significantly closes the gap (BH 10%): {int(res.bh_beta.sum())} of {len(res)}; "
          f"where the 5m catch-up after extreme gaps beats the round-trip cost: {int(res.beats_cost_5m.sum())}")


if __name__ == "__main__":
    main()
