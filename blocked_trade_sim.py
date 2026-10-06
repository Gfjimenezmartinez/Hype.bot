"""
Blocked-trade simulator -- what would the trades each veto/gate BLOCKED
have done? (2026-10-05, architecture review #1/#2: every veto should report
trades blocked, P&L saved and P&L forgone.) Read-only: public Hyperliquid
candles + fills, local logs. Never places or cancels anything.

Complements guard_backtest.py, which can only ask "would this guard have
blocked trades that DID happen". This takes the SKIPPED rows in the order
log -- each one carries the full planned bracket (direction, entry, sl1,
tp1/tp2) -- and replays that bracket on 15m candles:

  * fill at the next bar's open after the decision, if within
    ENTRY_TOLERANCE of the planned entry (the live tolerant-entry band);
    momentum must fill within 45 min (its stale-entry cancel), meanrevert
    within 12h
  * then walk bars: SL checked BEFORE TP inside the same bar (conservative);
    meanrevert exits half at tp1 and half at tp2, momentum all at tp1
    (momentum SKIPPED rows log no TP, so tp1 = entry +/- the median
    reward:risk of executed momentum trades)
  * time-stop at MAX_HOLD_HOURS, exit at that bar's close; round-trip
    taker fees deducted
  * result in R = P&L per unit / planned risk per unit

Ignores the profit ratchet and tranche-2 adds, so it is a model of the
bracket, not of every live mechanic -- hence the CALIBRATION block: the
same simulator is run on the trades that WERE taken and compared against
their real exchange P&L. Trust the per-gate verdicts only as far as that
calibration supports.

A repeated block (same coin/direction/reason every cycle) counts once per
episode -- a new episode starts after a gap of EPISODE_GAP_HOURS.

Usage: python blocked_trade_sim.py [--since 2026-09-16] [--profile main]
"""
import argparse
import json
import os
import re
import time

import numpy as np
import pandas as pd

from data_epochs import CLEAN_DATA_START
from er_shadow_report import _post, _round_trips

SUITE_DIR = os.path.dirname(os.path.abspath(__file__))
ENTRY_TOLERANCE = 0.015
FILL_WINDOW_HOURS = {"momentum": 0.75, "meanrevert": 12.0}
MAX_HOLD_HOURS = 72.0
TAKER_FEE = 0.00045
EPISODE_GAP_HOURS = 2.0
# Profit ratchet, mirrored from 30_live_executor (main profile): once the
# favorable move reaches trigger, SL -> entry + lock * (peak - entry), moved
# only when at least min_step better. Live checks once per cycle against the
# mark; modeled here at each 15m bar close.
RATCHET = {"meanrevert": None, "momentum": None}   # live as of 2026-10-06: ratchet OFF (PROFIT_RATCHET_DISABLED_STRATEGIES); was (0.020, 0.65, 0.005) / (0.008, 0.40, 0.01)
BAR_MS = 15 * 60 * 1000
ENTRY_STATUSES = ("PLACED", "SL_ONLY", "TP_FAILED", "PENDING")

CATEGORIES = [   # (category, regex on detail) -- first match wins
    ("loss_streak", r"loss.streak"),
    ("cooldown", r"cooldown"),
    ("stale_anchor", r"diverged .* from plan anchor"),
    ("size_to_zero", r"size rounds to 0"),
    ("notional_floor", r"notional .* below"),
    ("utilization_ceiling", r"utilization ceiling"),
    ("spread_cap", r"spread .* exceeds"),
    ("hard_exposure_cap", r"hard (per-coin|gross) cap"),
]


def categorize(detail):
    detail = str(detail)
    for name, pattern in CATEGORIES:
        if re.search(pattern, detail, re.I):
            return name
    return None


_candles = {}


def candles(coin, start_ms):
    if coin not in _candles:
        rows, t, end = [], start_ms, int(time.time() * 1000)
        while t < end:
            batch = _post({"type": "candleSnapshot", "req": {"coin": coin, "interval": "15m",
                                                             "startTime": t, "endTime": end}})
            if not batch:
                break
            rows += batch
            t = int(batch[-1]["t"]) + BAR_MS
            if len(batch) < 4000:
                break
        df = pd.DataFrame(rows)
        if df.empty:
            _candles[coin] = df
        else:
            df = df.drop_duplicates("t")
            _candles[coin] = pd.DataFrame({"t": df["t"].astype("int64"), "o": df["o"].astype(float),
                                           "h": df["h"].astype(float), "l": df["l"].astype(float),
                                           "c": df["c"].astype(float)}).sort_values("t").reset_index(drop=True)
    return _candles[coin]


def simulate(bars, ts_ms, direction, entry, sl, tp1, tp2, strategy, ratchet=None, ratchet_fraction=1.0):
    """Returns (R, outcome) or (None, reason) if it never filled/was invalid.
    `ratchet` = (trigger_pct, lock_fraction, min_step_pct) or None.
    `ratchet_fraction` < 1 = the trailing stop covers only that fraction of the
    position; the rest keeps the original SL and runs to its TP."""
    long_ = direction == "LONG"
    if not all(np.isfinite([entry, sl, tp1])) or entry <= 0:
        return None, "bad_levels"
    if (sl >= entry) if long_ else (sl <= entry):
        return None, "bad_levels"
    after = bars[bars["t"] >= ts_ms - ts_ms % BAR_MS + BAR_MS]
    window = after[after["t"] <= ts_ms + FILL_WINDOW_HOURS[strategy] * 3_600_000]
    fill_i = next((i for i, o in zip(window.index, window["o"])
                   if abs(o - entry) / entry <= ENTRY_TOLERANCE), None)
    if fill_i is None:
        return None, "no_fill"
    fill = bars.at[fill_i, "o"]
    risk = abs(fill - sl)
    if (fill <= sl) if long_ else (fill >= sl):
        return None, "sl_already_breached"
    sign = 1 if long_ else -1
    legs = ([(0.5, tp1), (0.5, tp2 if np.isfinite(tp2) else tp1)] if strategy == "meanrevert"
            else [(1.0, tp1)])
    if ratchet and ratchet_fraction < 1.0:
        # split each TP leg: `ratchet_fraction` of it trails, the rest keeps the original SL
        legs = [(w * f, tp, trails) for w, tp in legs
                for f, trails in ((ratchet_fraction, True), (1 - ratchet_fraction, False))]
    else:
        legs = [(w, tp, bool(ratchet)) for w, tp in legs]
    open_legs, pnl, peak, stop = list(legs), 0.0, fill, sl
    hold = bars[(bars.index >= fill_i) & (bars["t"] <= bars.at[fill_i, "t"] + MAX_HOLD_HOURS * 3_600_000)]
    outcome = "time_stop"
    for _, b in hold.iterrows():
        for leg in list(open_legs):
            w, _, trails = leg
            leg_stop = stop if trails else sl
            if (b["l"] <= leg_stop) if long_ else (b["h"] >= leg_stop):
                pnl += w * sign * (leg_stop - fill)
                open_legs.remove(leg)
                kind = "stop" if leg_stop == sl else "ratchet_stop"
                outcome = kind if outcome == "time_stop" else outcome + "+" + kind
        if not open_legs:
            break
        for leg in list(open_legs):
            w, tp, _ = leg
            if (b["h"] >= tp) if long_ else (b["l"] <= tp):
                pnl += w * sign * (tp - fill)
                open_legs.remove(leg)
                outcome = "tp" if not open_legs else "tp1"
        if not open_legs:
            break
        if ratchet:
            trigger, lock, min_step = ratchet
            peak = max(peak, b["c"]) if long_ else min(peak, b["c"])
            if sign * (peak - fill) / fill >= trigger:
                new_stop = fill + lock * (peak - fill)
                if sign * (new_stop - stop) / fill >= min_step:
                    stop = new_stop
    if open_legs:
        last = hold["c"].iloc[-1] if not hold.empty else fill
        pnl += sum(leg[0] for leg in open_legs) * sign * (last - fill)
    pnl -= 2 * TAKER_FEE * fill
    return pnl / risk, outcome


def _episodes(skipped):
    skipped = skipped.sort_values("ts")
    keep, last_seen = [], {}
    for idx, r in skipped.iterrows():
        key = (r["coin"], r["direction"], r["category"])
        prev = last_seen.get(key)
        if prev is None or (r["ts"] - prev).total_seconds() > EPISODE_GAP_HOURS * 3600:
            keep.append(idx)
        last_seen[key] = r["ts"]
    return skipped.loc[keep]


def recover_original_stops(executed, address):
    """live_orders_log's sl1 on an EXECUTED row is overwritten by the profit
    ratchet / tranche-2 finalize, so it's usually the FINAL stop, not the one
    the trade was planned with -- simulating with it is meaningless. Recover
    the original from the exchange: the first Stop Market order placed on that
    coin within 15 min of the entry decision. historicalOrders only returns
    the latest 2000 orders, so older trades come back NaN (excluded)."""
    orders = _post({"type": "historicalOrders", "user": address})
    stops = pd.DataFrame([{"coin": o["order"]["coin"], "t": o["order"]["timestamp"],
                           "px": float(o["order"].get("triggerPx") or "nan")}
                          for o in orders if o["order"].get("orderType") == "Stop Market"])
    out = []
    for r in executed.to_dict("records"):
        t0 = int(pd.Timestamp(r["ts"], tz="UTC").timestamp() * 1000)
        m = stops[(stops["coin"] == r["coin"]) & (stops["t"] >= t0 - 120_000) & (stops["t"] <= t0 + 900_000)]             if not stops.empty else stops
        out.append(m.sort_values("t")["px"].iloc[0] if not m.empty else np.nan)
    return out


def _boot_ci(x, n=4000, seed=0):
    rng = np.random.default_rng(seed)
    x = np.asarray(x)
    means = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(n)]
    return np.percentile(means, [5, 95])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--since", default=CLEAN_DATA_START[:10],
                    help="default: data_epochs.CLEAN_DATA_START (older data mixes in manual trades)")
    ap.add_argument("--profile", default="main")
    ap.add_argument("--exclude-coins", default="ZEC")
    ap.add_argument("--no-ratchet", action="store_true", help="plain bracket, no profit ratchet")
    args = ap.parse_args()
    cfg = "config.json" if args.profile == "main" else f"config.{args.profile}.json"
    address = json.load(open(os.path.join(SUITE_DIR, cfg)))["account_address"]
    log_path = os.path.join(SUITE_DIR, "live_orders_log.csv" if args.profile == "main"
                            else f"{args.profile}_orders_log.csv")
    log = pd.read_csv(log_path, low_memory=False)
    log["ts"] = pd.to_datetime(log["timestamp"], format="mixed")
    log = log[(log["ts"] >= args.since) & (log["origin"] == "bot_entry")
              & log["strategy"].isin(["meanrevert", "momentum"])
              & ~log["coin"].isin(args.exclude_coins.split(","))].copy()
    for c in ("entry_price", "sl1", "tp1", "tp2", "size"):
        log[c] = pd.to_numeric(log[c], errors="coerce")

    executed = log[log["status"].isin(ENTRY_STATUSES)].copy()
    skipped = log[log["status"] == "SKIPPED"].copy()
    skipped["category"] = skipped["detail"].map(categorize)
    skipped = _episodes(skipped[skipped["category"].notna()])
    executed["sl1_logged"] = executed["sl1"]
    executed["sl1"] = recover_original_stops(executed, address)
    print(f"original SL recovered from exchange for {executed['sl1'].notna().sum()} of "
          f"{len(executed)} executed trades (rest predate historicalOrders' 2000-order window)")
    executed = executed[executed["sl1"].notna()]
    executed["category"] = "EXECUTED"
    rows = pd.concat([executed, skipped], ignore_index=True)
    mom = executed[executed["strategy"] == "momentum"]
    mom_rr = float(((mom["tp1"] - mom["entry_price"]).abs() / (mom["entry_price"] - mom["sl1"]).abs()).median())

    # fill in momentum's missing TP from the executed reward:risk
    miss = (rows["strategy"] == "momentum") & rows["tp1"].isna()
    sgn = np.where(rows["direction"] == "LONG", 1, -1)
    rows.loc[miss, "tp1"] = (rows["entry_price"] + sgn * mom_rr * (rows["entry_price"] - rows["sl1"]).abs())[miss]

    start_ms = int(pd.Timestamp(args.since, tz="UTC").timestamp() * 1000) - 86_400_000
    print(f"simulating {len(executed)} executed + {len(skipped)} blocked episodes "
          f"across {rows['coin'].nunique()} coins (momentum TP = {mom_rr:.2f}R)...")
    res = []
    for r in rows.to_dict("records"):
        try:
            bars = candles(r["coin"], start_ms)
        except Exception as e:
            res.append((None, f"candles_failed: {e}"))
            continue
        if bars.empty:
            res.append((None, "no_candles"))
            continue
        ts_ms = int(pd.Timestamp(r["ts"], tz="UTC").timestamp() * 1000)
        res.append(simulate(bars, ts_ms, r["direction"], r["entry_price"], r["sl1"],
                            r["tp1"], r.get("tp2", np.nan), r["strategy"],
                            ratchet=None if args.no_ratchet else RATCHET[r["strategy"]]))
    rows["sim_R"] = [x[0] for x in res]
    rows["sim_outcome"] = [x[1] for x in res]

    # ---- calibration: simulated vs real exchange P&L on executed trades ----
    trips = _round_trips(address, start_ms)
    trips = trips[~trips["manual"]]
    ex = rows[rows["category"] == "EXECUTED"].copy()
    real_R = []
    for r in ex.to_dict("records"):
        t = trips[(trips["coin"] == r["coin"]) & (trips["t0"] >= int(pd.Timestamp(r["ts"], tz="UTC").timestamp() * 1000) - 60_000)]
        risk_usd = abs(r["entry_price"] - r["sl1"]) * (r["size"] or 0)
        if t.empty or not risk_usd or (t.iloc[0]["t0"] - pd.Timestamp(r["ts"], tz="UTC").timestamp() * 1000) > 13 * 3_600_000:
            real_R.append(np.nan)
        else:
            real_R.append(t.iloc[0]["net"] / risk_usd)
    ex["real_R"] = real_R
    both = ex.dropna(subset=["sim_R", "real_R"])
    risk_usd = (ex["entry_price"] - ex["sl1"]).abs() * ex["size"]
    med_risk = float(risk_usd[risk_usd > 0].median())
    print(f"\nCALIBRATION on {len(both)} executed trades with both a simulation and a real exchange result:")
    if len(both) >= 5:
        print(f"  mean R  simulated {both.sim_R.mean():+.3f}   real {both.real_R.mean():+.3f}")
        print(f"  Spearman corr {both.sim_R.corr(both.real_R, method='spearman'):.2f}   "
              f"sign agreement {(np.sign(both.sim_R) == np.sign(both.real_R)).mean():.0%}")
    print(f"  median $ risk per executed trade: ${med_risk:.2f} (used for $ estimates below)")

    # ---- per-gate verdicts ----
    print(f"\n{'strategy':<11}{'gate':<21}{'episodes':>9}{'filled':>7}{'mean R':>8}   90% CI          "
          f"{'win%':>5}{'total R':>9}{'~$':>9}  verdict")
    for strat in ("meanrevert", "momentum"):
        base = rows[(rows["strategy"] == strat) & (rows["category"] == "EXECUTED")]["sim_R"].dropna()
        for cat, g in rows[rows["strategy"] == strat].groupby("category"):
            sim = g["sim_R"].dropna()
            if sim.empty:
                print(f"{strat:<11}{cat:<21}{len(g):>9}{0:>7}   (none filled)")
                continue
            lo, hi = _boot_ci(sim) if len(sim) >= 5 else (np.nan, np.nan)
            if cat == "EXECUTED":
                verdict = "(baseline)"
            elif hi < 0:
                verdict = "HELPS: blocked trades lose"
            elif lo > 0:
                verdict = "HURTS: blocked trades win"
            elif len(base) and sim.mean() < base.mean():
                verdict = "leans helpful (not significant)"
            else:
                verdict = "leans harmful (not significant)"
            print(f"{strat:<11}{cat:<21}{len(g):>9}{len(sim):>7}{sim.mean():>+8.3f}   "
                  f"[{lo:+.2f}, {hi:+.2f}]  {(sim > 0).mean():>5.0%}{sim.sum():>+9.1f}"
                  f"{sim.sum() * med_risk:>+9.2f}  {verdict}")
    out = os.path.join(SUITE_DIR, "blocked_trade_sim_results.csv")
    rows.drop(columns=["ts"]).assign(ts=rows["ts"].astype(str)).to_csv(out, index=False)
    print(f"\nper-row results -> {out}")
    print("Note: `~$` is total R x median executed $ risk -- what those blocked trades would have "
          "made/lost at typical size. A gate HELPS when the trades it blocked lose money.")


if __name__ == "__main__":
    main()
