"""Study #4b (docs/EDGE_RESEARCH_PLAN.md): the TRADABLE lead-lag test, on quotes not trades.

Why it exists: the 1m study (leadlag_1m_study.py) found HL "closing the Binance gap" on
22/22 coins -- but a 1m candle close is the LAST TRADE. On thin coins HL's last trade is
stale while its quote has already moved, so part of that "catch-up" was never tradable.
Here everything uses HL's best bid/offer mid from the collectors (leadlag_1s, 12 coins).

  gap      log(Binance mid / HL mid) minus its trailing 10-min mean (venue basis is slow)
  event    |gap| in the coin's top 1% of the trailing 6h, and HL hasn't moved >= half
           the gap in the last 5s (still lagging)
  entry    HL mid ONE SECOND after the event (latency), paying half the spread + taker fee
  exit     after H seconds (5 / 15 / 30 / 60 / 300), paying half the spread + taker fee again
  net      side * (exit mid - entry mid) / entry mid - (2*taker + spread_entry/2 + spread_exit/2)
Cluster: minute of the event (one value per minute per coin). Reported vs coin-matched random
seconds as the null. Needs >= MIN_HOURS of recorder data.
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
LAB = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, LAB)
from collectors.store import read_stream                       # noqa: E402
from core.validation import cluster_t, two_sided_p             # noqa: E402

TAKER = 0.00045
HORIZONS = [5, 15, 30, 60, 300]
MIN_HOURS = 6
OUT = os.path.join(HERE, "out")


def coin_events(df, coin, leader="bn"):
    hl, ld, spr = f"{coin}_hl", f"{coin}_{leader}", f"{coin}_hl_spr"
    if hl not in df or ld not in df:
        return None
    d = df[["ts", hl, ld, spr]].dropna()
    if len(d) < 3600:
        return None
    d = d.set_index(pd.to_datetime(d["ts"], unit="s")).drop(columns="ts")
    d = d[~d.index.duplicated()].asfreq("1s").ffill(limit=5).dropna()
    m, b, s = d[hl].astype(float), d[ld].astype(float), d[spr].astype(float) / 1e4
    gap = np.log(b / m)
    gap = gap - gap.rolling(600, min_periods=300).mean()
    thr = gap.abs().rolling(6 * 3600, min_periods=1800).quantile(0.99)
    moved = np.log(m / m.shift(5))
    lagging = (np.sign(moved) != np.sign(gap)) | (moved.abs() < gap.abs() / 2)
    ev = (gap.abs() >= thr) & lagging
    ev = ev & ~ev.shift(1, fill_value=False)                      # first second of each episode
    idx = np.where(ev.values)[0]
    rows = []
    for i in idx:
        if i + 1 + max(HORIZONS) >= len(m):
            break
        side = float(np.sign(gap.iloc[i]))
        e_px, e_spr = m.iloc[i + 1], s.iloc[i + 1]
        r = {"coin": coin, "t": m.index[i], "gap_bp": gap.iloc[i] * 1e4, "spread_bp": e_spr * 1e4}
        for h in HORIZONS:
            x_px, x_spr = m.iloc[i + 1 + h], s.iloc[i + 1 + h]
            gross = side * (x_px / e_px - 1)
            r[f"gross_{h}"] = gross * 1e4
            r[f"net_{h}"] = (gross - 2 * TAKER - e_spr / 2 - x_spr / 2) * 1e4
        rows.append(r)
    # null: same count of random seconds, random side
    rng = np.random.default_rng(0)
    null = []
    for i in rng.choice(np.arange(1, len(m) - max(HORIZONS) - 2), size=min(len(rows) * 5, 5000), replace=False):
        side = rng.choice([-1.0, 1.0])
        null.append({f"gross_{h}": side * (m.iloc[i + 1 + h] / m.iloc[i + 1] - 1) * 1e4 for h in HORIZONS})
    return pd.DataFrame(rows), pd.DataFrame(null)


def main():
    os.makedirs(OUT, exist_ok=True)
    df = pd.concat([read_stream("leadlag_1s"), read_stream("leadlag2_1s")], ignore_index=True)
    if df.empty:
        print("VERDICT: INSUFFICIENT -- no leadlag_1s data yet")
        return
    hours = (df["ts"].max() - df["ts"].min()) / 3600
    print(f"leadlag_1s: {len(df)} seconds ({hours:.1f}h span)")
    if hours < MIN_HOURS:
        print(f"VERDICT: INSUFFICIENT -- {hours:.1f} of {MIN_HOURS} hours recorded")
        return
    coins = sorted({c.split("_")[0] for c in df.columns if c.endswith("_hl")})
    out, rows = [], []
    for c in coins:
        r = coin_events(df, c)
        if r is None or r[0].empty:
            continue
        ev, null = r
        out.append(ev)
        row = {"coin": c, "events": len(ev), "median_spread_bp": round(ev["spread_bp"].median(), 2)}
        for h in HORIZONS:
            mg, tg, n = cluster_t(ev[f"gross_{h}"], ev["t"].dt.floor("min"))
            mn, tn, _ = cluster_t(ev[f"net_{h}"], ev["t"].dt.floor("min"))
            row[f"gross_{h}s"] = round(mg, 2)
            row[f"net_{h}s"] = round(mn, 2)
            row[f"t_net_{h}s"] = round(tn, 2)
            row[f"null_{h}s"] = round(null[f"gross_{h}"].mean(), 2) if len(null) else None
        rows.append(row)
    res = pd.DataFrame(rows)
    pd.set_option("display.width", 300)
    print(res.to_string(index=False))
    if out:
        allev = pd.concat(out)
        allev.to_csv(os.path.join(OUT, "leadlag_1s_events.csv"), index=False)
        print("\npooled (all coins), bp per trade:")
        for h in HORIZONS:
            mg, tg, n = cluster_t(allev[f"gross_{h}"], allev["t"].dt.floor("min"))
            mn, tn, _ = cluster_t(allev[f"net_{h}"], allev["t"].dt.floor("min"))
            print(f"  {h:>4}s  gross {mg:+6.2f} (t={tg:5.2f})   net of fees+spread {mn:+6.2f} (t={tn:5.2f}, "
                  f"p={two_sided_p(tn, n - 1):.3f}, {n} event-minutes)")
        best = max(HORIZONS, key=lambda h: cluster_t(allev[f"net_{h}"], allev["t"].dt.floor("min"))[0])
        mn, tn, n = cluster_t(allev[f"net_{best}"], allev["t"].dt.floor("min"))
        print("VERDICT:", f"PASS at {best}s ({mn:+.2f}bp net, t={tn:.2f})" if mn > 0 and tn > 2.5 else
              f"FAIL -- the catch-up does not survive quotes + 1s latency + fees (best {best}s: {mn:+.2f}bp, t={tn:.2f})")


if __name__ == "__main__":
    main()
