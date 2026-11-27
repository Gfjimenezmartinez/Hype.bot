"""Grade out/calls.csv: is the main bot better with its ML conviction layer ON, OFF, or ON only sometimes?

How the live bot uses ML (17_trade_planner.py ~L1250): if the ML call agrees with the trade direction,
conviction *= (1 + w*conf); if it disagrees, conviction *= (1 - w*conf); FLAT -> unchanged. w = 0.3 (the
fixed weight; the adaptive weight only differs after 30 graded calls). Conviction scales size, so for a
position of base size S on coin-day (c, t) the ML layer adds

    delta = S * w * conf * s_ml * r_next          (s_ml = +1 LONG / -1 SHORT / 0 FLAT)

-- independent of the trade's own direction. So the value of the layer to ANY strategy trading these coins
is the mean of w*conf*s_ml*r_next over the coin-days the layer is switched on. Coin-days on the same date
are correlated (one market), so significance is computed on the per-DATE mean (one number per day).

Gates compared:
  OFF        never
  ON         every day (today's live behaviour; the permutation test still forces most calls FLAT)
  EVENTS     only within +-1 day of a market-wide macro_events.EVENT_CALENDAR date (FOMC, CPI, BoJ...)
  HIGHVOL    only when BTC's 20d realised vol at the close of t is above its trailing-365d 80th percentile
  SHOCK      only the day after a BTC move bigger than 2 x its 20d daily sigma
  ALTDAY     every other day
  RAW_ON     every day, permutation gate removed (diagnostic: is the gate what's keeping it safe?)
Then the same gates applied to the bot's real trades since data_epochs.CLEAN_DATA_START.
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
LAB = os.path.dirname(os.path.dirname(HERE))
PARENT = os.path.join(os.path.dirname(LAB), "Crypto.Quant.AI.Bot.Auto")
OUT = os.path.join(HERE, "out")
W = 0.3


def gates(dates, btc):
    sys.path.insert(0, PARENT)
    import macro_events
    ev = set()
    for e in macro_events.EVENT_CALENDAR:
        if e.get("scope") != "ALL":
            continue
        d0 = pd.Timestamp(e["date"])
        d1 = pd.Timestamp(e.get("end_date") or e["date"])
        for d in pd.date_range(d0 - pd.Timedelta(days=1), d1 + pd.Timedelta(days=1)):
            ev.add(d.normalize())
    r = np.log(btc["c"]).diff()
    vol20 = r.rolling(20).std()
    vq = vol20.rolling(365, min_periods=120).quantile(0.80)
    shock = r.abs() > 2 * vol20.shift(1)
    g = pd.DataFrame(index=pd.DatetimeIndex(sorted(set(dates))))
    g["OFF"] = False
    g["ON"] = True
    g["EVENTS"] = [d.normalize() in ev for d in g.index]
    g["HIGHVOL"] = (vol20 > vq).reindex(g.index).fillna(False).values
    g["SHOCK"] = shock.reindex(g.index).fillna(False).values
    g["ALTDAY"] = (g.index.dayofyear % 2 == 0)
    g["RAW_ON"] = True
    return g


def raw_signal(df):
    p, th = df["proba_up"], df["conf_threshold"]
    s = np.where(p >= th, 1, np.where(p <= 1 - th, -1, 0))
    return s, (p - 0.5).abs() * 2


def overlay(calls, g):
    calls = calls.copy()
    gated = calls["signal"].map({"LONG": 1, "SHORT": -1}).fillna(0).values
    raw_s, raw_c = raw_signal(calls)
    rows = []
    for name in g.columns:
        on = g[name].reindex(calls["date"]).values.astype(bool)
        s = np.where(name == "RAW_ON", raw_s, gated) * on
        conf = np.where(name == "RAW_ON", raw_c, calls["confidence"].values)
        d = W * conf * s * calls["ret_1d"].values
        d3 = W * conf * s * calls["ret_3d"].values
        calls["_d"], calls["_d3"], calls["_act"] = d, d3, s != 0
        act = calls[calls["_act"]]
        daily = calls.groupby("date")["_d"].mean()
        se = daily.std(ddof=1) / np.sqrt(len(daily)) if len(daily) > 1 else np.nan
        hit = (np.sign(act["ret_1d"]) == np.where(name == "RAW_ON", raw_s, gated)[calls["_act"].values]).mean() if len(act) else np.nan
        rows.append({"gate": name, "days_on": int(g[name].sum()), "calls_acted": int(calls["_act"].sum()),
                     "pct_coin_days_changed": round(100 * calls["_act"].mean(), 2),
                     "hit_rate": round(hit, 3) if hit == hit else None,
                     "edge_bp_per_coin_day": round(1e4 * d.mean(), 3),
                     "t_stat_by_date": round(daily.mean() / se, 2) if se and se > 0 else None,
                     "edge_bp_3d": round(1e4 * d3.mean(), 3)})
    return pd.DataFrame(rows)


def real_trades(calls, g):
    sys.path.insert(0, PARENT)
    from data_epochs import CLEAN_DATA_START
    d = pd.read_csv(os.path.join(PARENT, "live_orders_log.csv"), low_memory=False)
    d["timestamp"] = pd.to_datetime(d["timestamp"], errors="coerce")
    t = d[(d.timestamp >= CLEAN_DATA_START) & d.status.isin(["PLACED", "SL_ONLY"]) & d.realized_pnl.notna()].copy()
    # the ML call available at entry was made on bars closed through the PREVIOUS UTC day
    t["call_date"] = t["timestamp"].dt.normalize() - pd.Timedelta(days=1)
    c = calls.set_index(["coin", "date"])
    raw_s, raw_c = raw_signal(calls)
    calls = calls.assign(raw_s=raw_s, raw_c=raw_c)
    c = calls.set_index(["coin", "date"])
    side = np.where(t["direction"] == "LONG", 1, -1)
    out = []
    for name in g.columns:
        pnl = []
        changed = 0
        for (_, row), sd in zip(t.iterrows(), side):
            key = (row["coin"], row["call_date"])
            f = 1.0
            if key in c.index and bool(g[name].get(row["call_date"], False)):
                cr = c.loc[key]
                if isinstance(cr, pd.DataFrame):
                    cr = cr.iloc[0]
                s = cr["raw_s"] if name == "RAW_ON" else {"LONG": 1, "SHORT": -1}.get(cr["signal"], 0)
                conf = cr["raw_c"] if name == "RAW_ON" else cr["confidence"]
                if s != 0:
                    f = 1 + W * conf if s == sd else 1 - W * conf
                    changed += 1
            pnl.append(row["realized_pnl"] * f)
        out.append({"gate": name, "trades": len(t), "trades_resized": changed,
                    "total_pnl_usd": round(float(np.sum(pnl)), 3)})
    covered = sum((r["coin"], r["call_date"]) in c.index for _, r in t.iterrows())
    return pd.DataFrame(out), covered


def drift_check(calls):
    """Is the drift flag informative? Live bot flags the top 10% max_psi of each cycle (>= 0.25)."""
    x = calls.dropna(subset=["max_psi"]).copy()
    cut = x.groupby("date")["max_psi"].transform(lambda v: v.quantile(0.9))
    x["flag"] = (x["max_psi"] >= cut) & (x["max_psi"] >= 0.25)
    rs, _ = raw_signal(x)
    x["lean_hit"] = np.sign(x["proba_up"] - 0.5) == np.sign(x["ret_1d"])
    return x.groupby("flag").agg(n=("lean_hit", "size"), lean_hit_rate=("lean_hit", "mean"),
                                 median_psi=("max_psi", "median")).round(3), \
        x["max_psi_feature"].value_counts().head(6)


def main():
    sys.path.insert(0, LAB)
    from core import hl
    calls = pd.read_csv(os.path.join(OUT, "calls.csv"), parse_dates=["date"])
    err = calls["error"].notna().sum() if "error" in calls else 0
    calls = calls[calls["signal"].notna()].copy()
    btc = hl.candles("BTC", "1d", 2000)
    g = gates(calls["date"], btc)
    print(f"calls: {len(calls)} coin-days, {calls.coin.nunique()} coins, {calls.date.min().date()} -> "
          f"{calls.date.max().date()}, errors {err}")
    print("signal mix:", calls["signal"].value_counts().to_dict(), "| perm-significant:",
          int(calls["perm_sig"].astype(bool).sum()))
    print("\n== ML overlay on every coin-day (edge = what the layer adds per unit of position, in bp) ==")
    print(overlay(calls, g).to_string(index=False))
    rt, covered = real_trades(calls, g)
    print(f"\n== Applied to the bot's real trades since CLEAN_DATA_START ({covered} of {rt.trades.iloc[0]} "
          f"have an ML replay row) ==")
    print(rt.to_string(index=False))
    flag, feats = drift_check(calls)
    print("\n== Drift flag (live calibration: top 10% max_psi per day) vs raw-lean hit rate ==")
    print(flag.to_string())
    print("\nfeature most often behind max_psi:", feats.to_dict())


if __name__ == "__main__":
    main()
