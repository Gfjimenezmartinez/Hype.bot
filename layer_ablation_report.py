"""
Per-layer ablation of the meanrevert sizing chain against REAL exchange
fills (2026-10-05, architecture review #1: "for each layer, what would PnL
have been with that layer set to 1.0?"). Read-only -- public Hyperliquid
info API + local logs, never places or cancels anything.

How it works
------------
generate_plan() sizes a trade by risk_scale = (0.5 + conviction) *
hit_prob_factor, where conviction = conv_base * ml * bayes * control *
macro (each boost clipped at 1.0). 30_live_executor then multiplies size
by kelly * llm * order-book. Size scales P&L linearly, so for each layer:

    counterfactual P&L = real net P&L * (size with layer = 1.0) / (real size)
    contribution       = real P&L - counterfactual P&L   (> 0 = layer helped)

Rows logged since 2026-10-05 carry every factor (lt_* columns). Older rows
get only the Bayes factor, reconstructed from bayes_signal/confidence at
17_trade_planner's FIXED_MODULATOR_WEIGHT (what every live run used --
the adaptive weight never had enough graded history to kick in).

Limits: covers SIZING only. Gates/vetoes (hit-probability floor, pre-
allocator conviction floor, cooldown/loss-streak, persistence, trend/RSI
vetoes) remove trades entirely -- their counterfactual needs the blocked
trade simulated, which this does not do. Ignores allocator rescaling and
position caps. Positions with manual adds are excluded (not the bot's P&L).

Usage: python layer_ablation_report.py [--since 2026-09-16] [--profile main]
"""
import argparse
import json
import os
import re

import numpy as np
import pandas as pd

from data_epochs import CLEAN_DATA_START
from er_shadow_report import _round_trips

SUITE_DIR = os.path.dirname(os.path.abspath(__file__))
# Read the constant from source -- importing 17_trade_planner pulls in
# data_loader, which hits the exchange API at import time (rate limits the
# live bot sharing this IP).
with open(os.path.join(SUITE_DIR, "17_trade_planner.py"), encoding="utf-8") as _f:
    FIXED_W = float(re.search(r"^FIXED_MODULATOR_WEIGHT\s*=\s*([\d.]+)", _f.read(), re.M).group(1))
CONV_LAYERS = ("ml", "bayes", "control", "macro")
ENTRY_STATUSES = ("PLACED", "SL_ONLY", "TP_FAILED", "PENDING")


def _num(v, default=1.0):
    try:
        v = float(v)
        return v if np.isfinite(v) else default
    except (TypeError, ValueError):
        return default


def _conviction(conv_base, factors):
    c = conv_base
    for f in factors:
        c = min(c * f, 1.0) if f > 1.0 else c * f
    return c


def layer_factors(row):
    """Every layer's factor for one entry row; missing = 1.0 (no effect)."""
    f = {f"{k}_factor": _num(row.get(f"lt_{k}_factor")) for k in CONV_LAYERS}
    has_trace = pd.notna(row.get("lt_conv_base"))
    if not has_trace and row.get("strategy") == "meanrevert":
        sig, conf = row.get("bayes_signal"), _num(row.get("bayes_confidence"), 0.0)
        if sig in ("LONG", "SHORT"):
            f["bayes_factor"] = 1 + FIXED_W * conf if sig == row.get("direction") else 1 - FIXED_W * conf
    for k in ("hit_prob_factor", "kelly_mult", "llm_mult", "ob_mult"):
        f[k] = _num(row.get(f"lt_{k}"))
    conv_final = _num(row.get("lt_conv_final"), _num(row.get("conviction"), np.nan))
    if has_trace:
        conv_base = _num(row.get("lt_conv_base"), np.nan)
    else:
        # back out conv_base from the logged final conviction (bayes was the only
        # non-trivial factor on these rows); approximate if a boost was clipped
        conv_base = conv_final / f["bayes_factor"] if f["bayes_factor"] else conv_final
    return f, conv_base, conv_final


def size_ratio_without(layer, f, conv_base):
    """(size with `layer` neutralized) / (actual size)."""
    if layer in CONV_LAYERS:
        actual = _conviction(conv_base, [f[f"{k}_factor"] for k in CONV_LAYERS])
        without = _conviction(conv_base, [1.0 if k == layer else f[f"{k}_factor"] for k in CONV_LAYERS])
        return (0.5 + without) / (0.5 + actual) if (0.5 + actual) > 0 else 1.0
    m = f[layer]
    return 1.0 / m if m > 0 else 1.0


def _match_entries(trips, log):
    out = []
    for _, t in trips.iterrows():
        t0 = pd.Timestamp(t["t0"], unit="ms")
        m = log[(log["coin"] == t["coin"]) & (log["ts"] <= t0 + pd.Timedelta("10min"))
                & (log["ts"] >= t0 - pd.Timedelta("6h"))]
        if m.empty:
            continue
        out.append({**m.sort_values("ts").iloc[0].to_dict(), "net": t["net"]})
    return pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--since", default=CLEAN_DATA_START[:10],
                    help="default: data_epochs.CLEAN_DATA_START (older data mixes in manual trades)")
    ap.add_argument("--profile", default="main")
    ap.add_argument("--exclude-coins", default="ZEC", help="comma list (ZEC trips were accidental)")
    args = ap.parse_args()
    cfg = "config.json" if args.profile == "main" else f"config.{args.profile}.json"
    address = json.load(open(os.path.join(SUITE_DIR, cfg)))["account_address"]
    log_path = os.path.join(SUITE_DIR, "live_orders_log.csv" if args.profile == "main"
                            else f"{args.profile}_orders_log.csv")
    log = pd.read_csv(log_path, low_memory=False)
    log["ts"] = pd.to_datetime(log["timestamp"], format="mixed")
    log = log[(log["origin"] == "bot_entry") & log["status"].isin(ENTRY_STATUSES)]

    start_ms = int(pd.Timestamp(args.since, tz="UTC").timestamp() * 1000)
    trips = _round_trips(address, start_ms)
    trips = trips[~trips["manual"] & ~trips["coin"].isin(args.exclude_coins.split(","))]
    d = _match_entries(trips, log)
    if d.empty:
        print("no graded bot trades matched")
        return

    layers = [*CONV_LAYERS, "hit_prob_factor", "kelly_mult", "llm_mult", "ob_mult"]
    rng = np.random.default_rng(0)
    print(f"{len(d)} graded bot-only trades since {args.since} "
          f"({d['lt_conv_base'].notna().sum() if 'lt_conv_base' in d else 0} with full layer trace)\n")
    print(f"{'strategy':<11}{'layer':<16}{'n_active':>9}{'real':>10}{'without':>10}{'contrib':>10}   90% CI")
    d["strategy"] = d["strategy"].fillna("(unlabeled)")
    for strat, g in d.groupby("strategy"):
        fac = [layer_factors(r) for r in g.to_dict("records")]
        net = g["net"].to_numpy()
        for layer in layers:
            key = f"{layer}_factor" if layer in CONV_LAYERS else layer
            ratios = np.array([size_ratio_without(layer, f, cb) if np.isfinite(cb) else 1.0
                               for f, cb, _ in fac])
            active = np.array([abs(f[key] - 1.0) > 1e-9 for f, _, _ in fac])
            if not active.any():
                continue
            contrib = net - net * ratios
            boots = [contrib[rng.integers(0, len(contrib), len(contrib))].sum() for _ in range(5000)]
            lo, hi = np.percentile(boots, [5, 95])
            print(f"{strat:<11}{layer:<16}{active.sum():>9}{net.sum():>+10.2f}"
                  f"{(net * ratios).sum():>+10.2f}{contrib.sum():>+10.2f}   [{lo:+.2f}, {hi:+.2f}]")


if __name__ == "__main__":
    main()
