"""Study #3a (docs/EDGE_RESEARCH_PLAN.md): does HL-vs-Binance funding predict HL returns?

Not b18 (funding vs a coin's own history) and not b12 (HL funding level cross-section):
here the signal is HL's funding RELATIVE TO THE REST OF THE MARKET. If HL longs pay far
more than Binance longs on the same coin, HL is locally crowded long; the thesis is that
HL then underperforms (and shorts are also paid the richer carry).

  Windows   every 8h (00/08/16 UTC). spread = mean HL hourly funding over the prior 8h
            minus Binance's funding per hour over the same 8h (both from history).
  Forward   HL log return over the next 8h and 24h (1h candles), and the HL funding a
            short would have received over the next 24h.
  Tests     (a) cross-section: each window, short the top-quintile spread coins, long the
                bottom quintile, equal weight -> mean return, window-clustered t, both halves
            (b) per coin: correlation of spread with forward 24h return
Binance is a DATA source only. ~120 days (HL 1h history and request budget).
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
from core.validation import cluster_t, two_sided_p             # noqa: E402

DAYS = 120
OUT = os.path.join(HERE, "out")
BN_FR = "https://fapi.binance.com/fapi/v1/fundingRate"
BN_INFO = "https://fapi.binance.com/fapi/v1/fundingInfo"


def hl_funding(coin, start_ms):
    rows, t = [], start_ms
    while True:
        raw = hl.info({"type": "fundingHistory", "coin": coin, "startTime": int(t)}, weight=20)
        if not raw:
            break
        rows.extend(raw)
        last = int(raw[-1]["time"])
        if last <= t or len(raw) < 400:
            break
        t = last + 1
    s = pd.Series({pd.Timestamp(int(r["time"]), unit="ms"): float(r["fundingRate"]) for r in rows})
    return s.sort_index()


def bn_funding(symbol, start_ms, interval_h):
    rows, t = [], start_ms
    while True:
        r = requests.get(BN_FR, params={"symbol": symbol, "startTime": int(t), "limit": 1000}, timeout=20)
        if r.status_code == 400:
            return pd.Series(dtype=float)
        r.raise_for_status()
        k = r.json()
        if not k:
            break
        rows.extend(k)
        if len(k) < 1000:
            break
        t = k[-1]["fundingTime"] + 1
    # a Binance print at time T pays for the interval ending at T; convert to per hour
    s = pd.Series({pd.Timestamp(int(r["fundingTime"]), unit="ms").floor("min"): float(r["fundingRate"]) for r in rows})
    return (s / interval_h).sort_index()


def main():
    os.makedirs(OUT, exist_ok=True)
    hl.WEIGHT_BUDGET_PER_MIN = 120          # shares the IP with the lab (350), collectors (250), parent bot
    start = hl.now_ms() - DAYS * 86_400_000
    intervals = {}
    try:
        intervals = {d["symbol"]: int(d["fundingIntervalHours"]) for d in requests.get(BN_INFO, timeout=20).json()}
    except Exception:
        pass
    coins = [c for c in hl.liquid_perps(min_day_vlm=5_000_000, top=45) if not c.startswith("k")]
    panel = []
    for coin in coins:
        try:
            sym = f"{coin}USDT"
            bn = bn_funding(sym, start, intervals.get(sym, 8))
            if len(bn) < 50:
                print("no Binance perp", coin, flush=True)
                continue
            hf = hl_funding(coin, start)
            px = hl.candles(coin, "1h", DAYS * 24 + 48)["c"]
        except Exception as e:
            print("skip", coin, e, flush=True)
            continue
        # Binance per-hour rate in force at each hour = the next print's rate (it accrues until then)
        bn_hourly = bn.reindex(bn.index.union(hf.index)).bfill().reindex(hf.index)
        df = pd.DataFrame({"hl": hf, "bn": bn_hourly}).dropna()
        df.index = df.index.floor("h")
        df = df[~df.index.duplicated()]
        w = df.resample("8h", label="right", closed="right").mean().dropna()
        lp = np.log(px)
        lp.index = lp.index + pd.Timedelta(hours=1)            # 1h bar open -> its close time
        for t, r in w.iterrows():
            if t not in lp.index:
                continue
            i = lp.index.get_loc(t)
            if i + 24 >= len(lp):
                continue
            fwd_fund = hf[(hf.index > t) & (hf.index <= t + pd.Timedelta(hours=24))].sum()
            panel.append({"coin": coin, "t": t, "hl": r["hl"], "bn": r["bn"], "spread": r["hl"] - r["bn"],
                          "fwd8": lp.iloc[i + 8] - lp.iloc[i], "fwd24": lp.iloc[i + 24] - lp.iloc[i],
                          "fwd_fund24": fwd_fund})
        print(coin, "done", flush=True)
    p = pd.DataFrame(panel)
    p.to_csv(os.path.join(OUT, "funding_spread_panel.csv"), index=False)
    print(f"\npanel: {len(p)} coin-windows, {p.coin.nunique()} coins, {p.t.min()} -> {p.t.max()}")
    print("spread (HL - Binance), bp per hour: median", round(p.spread.median() * 1e4, 3),
          "| 5%/95%:", np.round(p.spread.quantile([0.05, 0.95]).values * 1e4, 3))

    ls = []
    for t, g in p.groupby("t"):
        if len(g) < 10:
            continue
        q = g["spread"].rank(pct=True)
        hi, lo = g[q > 0.8], g[q <= 0.2]
        # short the rich (hi), long the cheap (lo); price return + funding received (shorts receive +funding)
        price = lo["fwd24"].mean() - hi["fwd24"].mean()
        carry = hi["fwd_fund24"].mean() - lo["fwd_fund24"].mean()
        ls.append({"t": t, "price24": price, "carry24": carry, "price8": lo["fwd8"].mean() - hi["fwd8"].mean()})
    ls = pd.DataFrame(ls)
    # 24h-forward windows overlap 3 deep: cluster by day so overlaps count once
    day = ls["t"].dt.floor("D")
    half = ls["t"] < ls["t"].quantile(0.5)
    print("\n== (a) cross-section: short top-quintile spread, long bottom quintile (bp per 24h) ==")
    for name, col in (("price only", ls["price24"]), ("price + funding", ls["price24"] + ls["carry24"]),
                      ("next 8h price", ls["price8"])):
        m, t, n = cluster_t(col * 1e4, day)
        m1, t1, _ = cluster_t(col[half] * 1e4, day[half])
        m2, t2, _ = cluster_t(col[~half] * 1e4, day[~half])
        print(f"  {name:16s} mean {m:+7.2f} bp  t={t:5.2f} (p={two_sided_p(t, n - 1):.3f}, {n} days)   "
              f"1st half {m1:+.2f} (t={t1:.2f})  2nd half {m2:+.2f} (t={t2:.2f})")
    print("  cost to rebalance a 24h hold (taker round trip on both legs): ~13 bp")

    print("\n== (b) per coin: corr(spread, next-24h return) ==")
    pc = p.groupby("coin").apply(lambda g: pd.Series({"n": len(g), "corr": g["spread"].corr(g["fwd24"])}))
    print(f"  negative (thesis direction) on {int((pc['corr'] < 0).sum())} of {len(pc)} coins; "
          f"median corr {pc['corr'].median():+.3f}")
    ls.to_csv(os.path.join(OUT, "funding_spread_ls.csv"), index=False)


if __name__ == "__main__":
    main()
