"""
Shadow trade book (2026-11-21, user request: "this week I don't want to lose
further money but I want the bot to collect data"). Hyperliquid's paper wallet
didn't work, so this is the bot's own paper book.

30_live_executor.py --shadow runs the full pipeline (signals, every guard,
sizing, utilization ceilings) but at the moment it would send a NEW entry it
calls record() instead. update() then follows each shadow trade forward on
public 5m Hyperliquid candles with the same exit mechanics the live manager
uses, so a week of --shadow leaves a trade-by-trade log of what the bot would
have done and what it would have made.

Exit model per trade (mirrors 30_live_executor.py as of 2026-11-21; the
executor passes its live constants into record(), so they stay in sync):
  * fill: first 5m bar open after the decision within ENTRY_TOLERANCE of the
    planned entry, inside the strategy's fill window (meanrevert 12h,
    momentum 45 min stale-cancel, news 30 min) -- else NO_FILL
  * meanrevert / momentum: half at tp1, half at tp2; news: all at tp1
  * stop checked BEFORE take-profit inside a bar (conservative)
  * meanrevert + news: profit ratchet -- once the favorable move reaches the
    trigger, stop -> max(breakeven, entry + lock x peak move), moved only by
    >= min_step
  * momentum: profit lock -- once the peak move >= ARM_R x original risk,
    stop -> entry + FRACTION x peak move; after tp1 the runner keeps
    RUNNER_KEEP x peak move
  * news: unconditional NEWS_MAX_HOLD_HOURS time stop
  * peak tracked on bar closes (live samples the mark once per cycle)
  * taker fee both sides; STOP_SLIPPAGE extra on every stop exit

NOT modeled, so read results as an approximation of the bracket, not of every
live mechanic: tranche-2 adds, signal-invalidation closes, user exits, and
loss-cooldown guards that read real fills (a shadow loss does not trigger
them). Alt-book packages and Scout bets are logged as SHADOW rows in their own
logs but not simulated here.

Usage:
    python shadow_tracker.py                     # refresh + report (main profile)
    python shadow_tracker.py --since 2026-11-21  # only trades opened on/after
    python shadow_tracker.py --profile aggressive
"""
import argparse
import json
import os
import uuid
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from er_shadow_report import _post

SUITE_DIR = os.path.dirname(os.path.abspath(__file__))
LOG_PATH = os.path.join(SUITE_DIR, "shadow_trades_log.csv")   # remapped per profile by set_profile()

ENTRY_TOLERANCE = 0.015                 # live tolerant-entry band (ENTRY_PRICE_TOLERANCE)
FILL_WINDOW_HOURS = {"meanrevert": 12.0, "momentum": 0.75, "news": 0.5}
TAKER_FEE = 0.00045
STOP_SLIPPAGE = 0.002                   # 0.2% adverse on stop exits (live replays saw 0.15-0.40%)
BAR = "5m"
BAR_MS = 5 * 60 * 1000
UNRESOLVED = ("WAITING_FILL", "OPEN")

COLUMNS = ["id", "opened_at", "strategy", "ticker", "coin", "direction", "leverage",
           "entry_plan", "sl1", "tp1", "tp2", "size", "notional", "risk_usd", "conviction",
           "exit_rules", "status", "fill_at", "fill_px", "exit_at", "exit_px", "outcome",
           "peak_px", "last_px", "pnl_usd", "r_mult", "updated_at",
           # entry-time signal context (2026-11-26) so shadow outcomes can be scored
           # per forecast: fc_total drives decisions, fc_v2 is logged alongside only.
           "regime", "signal_type", "fc_total", "fc_v2"]


def set_profile(profile):
    global LOG_PATH
    LOG_PATH = os.path.join(SUITE_DIR, "shadow_trades_log.csv" if profile == "main"
                            else f"{profile}_shadow_trades_log.csv")


def _now_naive():
    return datetime.now(timezone.utc).replace(tzinfo=None)


def load():
    if not os.path.exists(LOG_PATH):
        return pd.DataFrame(columns=COLUMNS)
    df = pd.read_csv(LOG_PATH)
    for c in COLUMNS:
        if c not in df.columns:
            df[c] = None
    return df


def _save(df):
    tmp = LOG_PATH + ".tmp"
    df.to_csv(tmp, index=False)
    os.replace(tmp, LOG_PATH)


def _f(v):
    try:
        v = float(v)
        return v if np.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def record(row, exit_rules):
    """Append one would-be entry. `row` is the executor's order-log row
    (status SHADOW); `exit_rules` the live exit constants for its strategy."""
    entry, sl, size = _f(row.get("entry_price")), _f(row.get("sl1")), _f(row.get("size"))
    if not entry or not sl or not size:
        print(f"  [shadow] {row.get('ticker')}: missing entry/sl/size -- not recorded")
        return None
    rec = {"id": uuid.uuid4().hex[:10], "opened_at": row.get("timestamp") or _now_naive().isoformat(),
           "strategy": row.get("strategy") or "meanrevert", "ticker": row.get("ticker"),
           "coin": row.get("coin"), "direction": row.get("direction"), "leverage": row.get("leverage"),
           "entry_plan": entry, "sl1": sl, "tp1": _f(row.get("tp1")), "tp2": _f(row.get("tp2")),
           "size": size, "notional": size * entry, "risk_usd": size * abs(entry - sl),
           "conviction": row.get("conviction"), "exit_rules": json.dumps(exit_rules),
           "status": "WAITING_FILL", "updated_at": _now_naive().isoformat(),
           "regime": row.get("regime"), "signal_type": row.get("signal_type"),
           "fc_total": _f(row.get("fc_total")), "fc_v2": _f(row.get("fc_v2"))}
    df = load()
    new = pd.DataFrame([rec]).reindex(columns=COLUMNS)
    df = new if df.empty else pd.concat([df.astype(object), new.astype(object)], ignore_index=True)
    _save(df)
    print(f"  [shadow] recorded {rec['strategy']} {rec['coin']} {rec['direction']} "
          f"size={size} entry~{entry:.6g} sl={sl:.6g} risk=${rec['risk_usd']:.2f} -> {os.path.basename(LOG_PATH)}")
    return rec["id"]


def open_coins():
    """Coins with a shadow trade still waiting to fill or open -- the executor
    treats these as taken so it doesn't re-enter them every cycle."""
    df = load()
    if df.empty:
        return set()
    return set(df.loc[df["status"].isin(UNRESOLVED), "coin"].dropna())


def _candles(coin, start_ms, end_ms):
    rows, t = [], start_ms
    while t < end_ms:
        batch = _post({"type": "candleSnapshot", "req": {"coin": coin, "interval": BAR,
                                                         "startTime": t, "endTime": end_ms}}, attempts=3)
        if not batch:
            break
        rows += batch
        t = int(batch[-1]["t"]) + BAR_MS
        if len(batch) < 4000:
            break
    if not rows:
        return pd.DataFrame(columns=["t", "o", "h", "l", "c"])
    df = pd.DataFrame(rows).drop_duplicates("t")
    return pd.DataFrame({"t": df["t"].astype("int64"), "o": df["o"].astype(float), "h": df["h"].astype(float),
                         "l": df["l"].astype(float), "c": df["c"].astype(float)}).sort_values("t").reset_index(drop=True)


def simulate(bars, tr, now_ms):
    """Replays one shadow trade over `bars`. Returns a dict of the columns to
    update. Pure function of (bars, trade), so re-running it every cycle on
    fresh candles is idempotent."""
    rules = json.loads(tr["exit_rules"]) if isinstance(tr["exit_rules"], str) else {}
    strategy = tr["strategy"]
    long_ = tr["direction"] == "LONG"
    sign = 1 if long_ else -1
    entry, sl = float(tr["entry_plan"]), float(tr["sl1"])
    tp1 = _f(tr["tp1"])
    tp2 = _f(tr["tp2"]) or tp1
    size = float(tr["size"])
    ts_ms = int(pd.Timestamp(tr["opened_at"]).value // 1_000_000)
    if tp1 is None or ((sl >= entry) if long_ else (sl <= entry)):
        return {"status": "INVALID", "outcome": "bad_levels"}

    after = bars[bars["t"] >= ts_ms - ts_ms % BAR_MS + BAR_MS]
    window_end = ts_ms + FILL_WINDOW_HOURS.get(strategy, 12.0) * 3_600_000
    window = after[after["t"] <= window_end]
    fill_i = next((i for i, o in zip(window.index, window["o"]) if abs(o - entry) / entry <= ENTRY_TOLERANCE), None)
    if fill_i is None:
        if now_ms > window_end + BAR_MS:
            return {"status": "NO_FILL", "outcome": "no_fill"}
        return {"status": "WAITING_FILL"}
    fill = float(bars.at[fill_i, "o"])
    fill_t = int(bars.at[fill_i, "t"])
    if (fill <= sl) if long_ else (fill >= sl):
        return {"status": "NO_FILL", "outcome": "sl_already_breached"}
    risk = abs(fill - sl)

    legs = [[0.5, tp1], [0.5, tp2]] if strategy in ("meanrevert", "momentum") else [[1.0, tp1]]
    # Time-based exits are measured from the DECISION timestamp (ts_ms), as the
    # live manager does (row["timestamp"]), and act at the first bar open past
    # the limit -- live checks once per cycle. max_hold = close regardless;
    # stale_hold = close only while the open part is not in profit.
    max_hold = rules.get("max_hold_hours")
    stale_hold = rules.get("stale_hold_hours")
    stop, peak, pnl_px, exits, outcome = sl, fill, 0.0, [], []
    tp1_done = False
    last_c, exit_t = fill, None
    for _, b in bars[bars.index >= fill_i].iterrows():
        last_c = b["c"]
        hit_max = max_hold and b["t"] >= ts_ms + max_hold * 3_600_000
        hit_stale = (stale_hold and b["t"] >= ts_ms + stale_hold * 3_600_000
                     and sign * (b["o"] - fill) <= 0)
        if hit_max or hit_stale:
            w = sum(l[0] for l in legs)
            pnl_px += w * sign * (b["o"] - fill)
            exits.append((w, b["o"]))
            outcome.append("time_stop" if hit_max else "stale_thesis")
            legs, exit_t = [], int(b["t"])
            break
        if (b["l"] <= stop) if long_ else (b["h"] >= stop):
            px = stop * (1 - sign * STOP_SLIPPAGE)
            w = sum(l[0] for l in legs)
            pnl_px += w * sign * (px - fill)
            exits.append((w, px))
            outcome.append("stop" if stop == sl else "trail_stop")
            legs, exit_t = [], int(b["t"])
            break
        for leg in list(legs):
            if (b["h"] >= leg[1]) if long_ else (b["l"] <= leg[1]):
                pnl_px += leg[0] * sign * (leg[1] - fill)
                exits.append((leg[0], leg[1]))
                legs.remove(leg)
                tp1_done = True
                outcome.append("tp1" if legs else "tp")
        if not legs:
            exit_t = int(b["t"])
            break
        peak = max(peak, b["c"]) if long_ else min(peak, b["c"])
        move = sign * (peak - fill)
        target = None
        if strategy == "momentum":
            keep = None
            if move >= rules.get("lock_arm_r", 1.0) * risk:
                keep = rules.get("lock_fraction", 0.5)
            if tp1_done:
                keep = max(keep or 0.0, rules.get("runner_keep", 0.5))
            if keep is not None:
                target = fill + sign * keep * move
        elif rules.get("ratchet_trigger") is not None and move / fill >= rules["ratchet_trigger"]:
            target = fill + sign * max(0.0, rules["ratchet_lock"] * move)
        if target is not None and sign * (b["c"] - target) > 0 \
                and sign * (target - stop) / fill >= rules.get("min_step", 0.005):
            stop = target

    fees = TAKER_FEE * fill * (1 + 1)   # per unit, entry + exit
    out = {"fill_at": pd.Timestamp(fill_t, unit="ms").isoformat(), "fill_px": fill,
           "peak_px": peak, "last_px": last_c}
    if legs:   # still open -- mark the rest to the last close
        unreal = pnl_px + sum(l[0] for l in legs) * sign * (last_c - fill)
        out.update(status="OPEN", outcome="+".join(outcome) or "open",
                   pnl_usd=size * (unreal - fees), r_mult=(unreal - fees) / risk)
        return out
    w_tot = sum(w for w, _ in exits)
    out.update(status="CLOSED", outcome="+".join(outcome),
               exit_at=pd.Timestamp(exit_t, unit="ms").isoformat(),
               exit_px=sum(w * p for w, p in exits) / w_tot,
               pnl_usd=size * (pnl_px - fees), r_mult=(pnl_px - fees) / risk)
    return out


def update(verbose=True):
    """Re-simulates every unresolved shadow trade on fresh candles. Never
    raises -- a data hiccup leaves the trade as-is until the next cycle."""
    try:
        df = load()
    except Exception as e:
        print(f"  [shadow] could not read {LOG_PATH}: {e}")
        return
    todo = df.index[df["status"].isin(UNRESOLVED)]
    if len(todo) == 0:
        return
    now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
    for coin, idxs in df.loc[todo].groupby("coin").groups.items():
        start = min(int(pd.Timestamp(df.at[i, "opened_at"]).value // 1_000_000) for i in idxs) - BAR_MS
        try:
            bars = _candles(coin, start, now_ms)
        except Exception as e:
            print(f"  [shadow] {coin}: candle fetch failed ({e}) -- retry next cycle")
            continue
        for i in idxs:
            try:
                res = simulate(bars, df.loc[i], now_ms)
            except Exception as e:
                print(f"  [shadow] {coin} {df.at[i, 'id']}: simulate failed ({e})")
                continue
            before = df.at[i, "status"]
            for k, v in res.items():
                if k not in df.columns:
                    df[k] = None
                df[k] = df[k].astype(object)
                df.at[i, k] = v
            df.at[i, "updated_at"] = _now_naive().isoformat()
            if verbose and res.get("status") != before:
                pnl = res.get("pnl_usd")
                print(f"  [shadow] {df.at[i, 'strategy']} {coin} {df.at[i, 'direction']}: "
                      f"{before} -> {res['status']}"
                      + (f" ({res.get('outcome')}, ${pnl:+.2f}, {res.get('r_mult'):+.2f}R)" if pnl is not None else ""))
    _save(df)


def summary_lines(since=None):
    df = load()
    if since:
        df = df[pd.to_datetime(df["opened_at"]) >= pd.Timestamp(since)]
    if df.empty:
        return ["  [shadow] no shadow trades yet."]
    for c in ("pnl_usd", "r_mult"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    closed = df[df["status"] == "CLOSED"]
    opn = df[df["status"] == "OPEN"]
    lines = [f"  [shadow] {len(df)} signals: {len(closed)} closed, {len(opn)} open, "
             f"{(df['status'] == 'WAITING_FILL').sum()} waiting fill, {(df['status'] == 'NO_FILL').sum()} never filled"]
    if not closed.empty:
        wins = (closed["pnl_usd"] > 0).mean()
        lines.append(f"  [shadow] closed: win rate {wins:.0%}  realized ${closed['pnl_usd'].sum():+.2f}  "
                     f"avg {closed['r_mult'].mean():+.2f}R")
        for s, g in closed.groupby("strategy"):
            lines.append(f"           {s:<11} n={len(g):<3} win {(g['pnl_usd'] > 0).mean():.0%}  "
                         f"${g['pnl_usd'].sum():+.2f}  avg {g['r_mult'].mean():+.2f}R")
    if not opn.empty:
        lines.append(f"  [shadow] open unrealized ${opn['pnl_usd'].sum():+.2f}: " +
                     ", ".join(f"{r.coin} {r.direction} {r.r_mult:+.2f}R" for r in opn.itertuples()))
    return lines


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--profile", default="main")
    p.add_argument("--since", default=None, help="only trades opened on/after this date (YYYY-MM-DD)")
    p.add_argument("--no-update", action="store_true", help="report only, don't fetch candles")
    a = p.parse_args()
    set_profile(a.profile)
    if not a.no_update:
        update()
    print("\n".join(summary_lines(a.since)))
    df = load()
    if a.since:
        df = df[pd.to_datetime(df["opened_at"]) >= pd.Timestamp(a.since)]
    if not df.empty:
        cols = ["opened_at", "strategy", "coin", "direction", "status", "outcome", "fill_px", "exit_px", "pnl_usd", "r_mult"]
        with pd.option_context("display.width", 200, "display.max_columns", 20):
            print()
            print(df[cols].tail(40).to_string(index=False))


if __name__ == "__main__":
    main()
