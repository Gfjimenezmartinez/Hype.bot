"""Scoreboard for the prediction-market bots (predbots/), venue vs venue per strategy.

Per bot: settled trades, win %, mean R (net / cost) with a 95% CI, net $, equity, fees,
and how its entries were priced (mean model edge at entry vs realised). Then the
calibration of the model on every settled market the runner saw (collect/predmkt +
predmkt_settle): model fair vs actual outcome, by venue -- the first thing to check
before trusting any edge.
  python predmkt_board.py
"""
import glob
import json
import math
import os
import sys

import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
from core.paths import data_root          # noqa: E402
from collectors.store import collect_root  # noqa: E402


def bot_rows():
    out = []
    for name in sorted(os.listdir(os.path.join(ROOT, "predbots"))):
        d = os.path.join(data_root(), name)
        hb = json.load(open(os.path.join(d, "heartbeat.json"))) if os.path.exists(os.path.join(d, "heartbeat.json")) else {}
        t = pd.read_csv(os.path.join(d, "trades.csv")) if os.path.exists(os.path.join(d, "trades.csv")) else pd.DataFrame()
        n = len(t)
        r = t["R"].astype(float) if n else pd.Series(dtype=float)
        se = r.std(ddof=1) / math.sqrt(n) if n > 1 else float("nan")
        out.append({"bot": name, "venue": hb.get("venue"), "strategy": hb.get("strategy"), "open": hb.get("open_positions"),
                    "trades": n, "win%": round(100 * (t["net"] > 0).mean(), 1) if n else None,
                    "mean_R": round(r.mean(), 3) if n else None,
                    "R_95ci": f"[{r.mean() - 1.96 * se:+.2f}, {r.mean() + 1.96 * se:+.2f}]" if n > 1 else "",
                    "net_$": round(t["net"].sum(), 2) if n else 0.0, "fees_$": round(t["fee"].sum(), 2) if n else 0.0,
                    "edge_at_entry": round(t["edge_at_entry"].astype(float).mean(), 3) if n else None,
                    "equity": hb.get("equity"), "ml": hb.get("ml_status"), "ml_n": hb.get("ml_labeled")})
    return pd.DataFrame(out)


def calibration():
    snaps = [pd.read_csv(f) for f in sorted(glob.glob(os.path.join(collect_root(), "predmkt", "*.csv.gz")))]
    sets = [pd.read_csv(f) for f in sorted(glob.glob(os.path.join(collect_root(), "predmkt_settle", "*.csv.gz")))]
    if not snaps or not sets:
        return None
    s, r = pd.concat(snaps), pd.concat(sets).drop_duplicates(["venue", "market"])
    s["market"], r["market"] = s["market"].astype(str), r["market"].astype(str)
    s = s.merge(r[["venue", "market", "yes_fraction"]], on=["venue", "market"])
    s = s[s["fair"].notna()]
    s["mid"] = (s["yes_bid"] + s["yes_ask"]) / 2
    s = s[(s["yes_ask"] - s["yes_bid"]) <= 0.10]           # only real two-sided quotes
    if s.empty:
        return None
    s["bucket"] = pd.cut(s["fair"], [0, .1, .3, .5, .7, .9, 1.0], include_lowest=True)
    g = s.groupby(["venue", "bucket"], observed=True).agg(snapshots=("fair", "size"), markets=("market", "nunique"),
                                                         model=("fair", "mean"), market_mid=("mid", "mean"),
                                                         actual=("yes_fraction", "mean"))
    brier = s.groupby("venue").apply(lambda x: pd.Series({
        "brier_model": ((x["fair"] - x["yes_fraction"]) ** 2).mean(),
        "brier_market": ((x["mid"] - x["yes_fraction"]) ** 2).mean(),
        "markets": x["market"].nunique()}), include_groups=False)
    return g.round(3), brier.round(4)


def main():
    pd.set_option("display.width", 220)
    print(bot_rows().to_string(index=False))
    c = calibration()
    if c is None:
        print("\ncalibration: no settled markets with model prices yet")
        return
    print("\ncalibration (model fair vs actual YES rate, by venue and fair-value bucket):")
    print(c[0].to_string())
    print("\nBrier score (lower is better; market mid vs our model):")
    print(c[1].to_string())


if __name__ == "__main__":
    main()
