"""
Script 67 -- Alternative-strategy router, 2026-10-20. Shadow log + feed for alt_executor.py.

Runs the four alternative strategies beside the live meanrevert/momentum
book and routes each by the regime it needs:

    Vol Squeeze  (GARCH forecast <= own 10th pctile) -> 65 vol breakout
    Correlated   (30d hourly-return corr >= 0.75)    -> 64 pairs / stat-arb
    High Funding (funding >= 15% APY, not Crisis)    -> 63 funding carry
    LST discount (ratio <= own 5th pctile)           -> 66 LST arb
    Crowded shorts (funding top-15% most negative)   -> 68 short squeeze (added 10/27)
    Peer divergence (fixed L1 pairs, |z| >= 2 cross) -> 69 peer pairs (added 10/29)

Each scanner applies its own regime gate (they need different data);
funding carry also gets 15_regime_detection's per-coin regime so a Crisis
regime (id 2) blocks it -- liquidation risk on the short leg.

Nothing here places orders. 30_live_executor.py calls run_shadow_cycle()
once per cycle (throttled to hourly here) inside a try/except that can
never affect trading. New signals go to shadow_alt_strategies_log.csv; a
repeat of the same signal inside its cooldown is not re-logged.
Grade with alt_strategy_report.py.

Not routed through 62_strategy_selector.py: that selector picks ONE
backtested single-ticker strategy for the meanrevert planner, and three of
these four are two-leg trades it can't represent. Promotion of any of them
to live needs (a) its shadow grade and (b) a linked two-leg position type
in the executor.
"""
import importlib
import json
import os
import time

import pandas as pd

SUITE_DIR = os.path.dirname(os.path.abspath(__file__))
LOG_PATH = os.path.join(SUITE_DIR, "shadow_alt_strategies_log.csv")
STATE_PATH = os.path.join(SUITE_DIR, "shadow_alt_strategies_state.json")
MIN_INTERVAL_S = 55 * 60
COOLDOWN_H = {"vol_breakout": 24, "pairs": 12, "funding_carry": 24, "lst_arb": 24,
              "short_squeeze": 6,   # = 68's ENTRY_VALID_H: re-arm once the last arm expired
              "peer_pairs": 24}     # a fresh |z| cross is required anyway; this only stops a re-log
SCANNERS = (("vol_breakout", "65_vol_breakout"), ("pairs", "64_pairs_stat_arb"),
            ("funding_carry", "63_funding_carry"), ("lst_arb", "66_lst_arb"),
            ("short_squeeze", "68_short_squeeze"),
            ("peer_pairs", "69_peer_pairs"))   # 10/29
BASE_COLS = ["timestamp", "strategy", "signal_type", "key", "direction", "entry", "sl", "bar_time"]


def _load_state():
    try:
        with open(STATE_PATH) as f:
            return json.load(f)
    except Exception:
        return {"last_run": 0, "last_logged": {}}


def _save_state(state):
    tmp = STATE_PATH + ".tmp"
    with open(tmp, "w") as f:
        json.dump(state, f)
    os.replace(tmp, STATE_PATH)


def _regime_lookup(coin):
    try:
        import data_loader as dl
        df = dl.fetch_ohlcv(f"{coin}/USDC:USDC")
        regime_id, _, _ = importlib.import_module("15_regime_detection").detect_regime(df, ticker=coin)
        return int(regime_id)
    except Exception:
        return None


def _signal_id(sig):
    return "|".join(str(sig.get(k, "")) for k in ("strategy", "signal_type", "key", "direction"))


def new_signals(signals, state, now):
    """Drop signals still inside their cooldown; stamp the rest in state."""
    out = []
    for sig in signals:
        sid = _signal_id(sig)
        last = state["last_logged"].get(sid, 0)
        if now - last < COOLDOWN_H.get(sig["strategy"], 24) * 3600:
            continue
        state["last_logged"][sid] = now
        out.append(sig)
    return out


def _append(rows):
    df = pd.DataFrame([{**{c: r.get(c) for c in BASE_COLS},
                        "details": json.dumps({k: v for k, v in r.items() if k not in BASE_COLS}, default=str)}
                       for r in rows])
    df.to_csv(LOG_PATH, mode="a", header=not os.path.exists(LOG_PATH), index=False)


def run_shadow_cycle(force=False):
    """Never raises. Returns the list of newly logged signals."""
    try:
        state = _load_state()
        now = time.time()
        if not force and now - state.get("last_run", 0) < MIN_INTERVAL_S:
            return []
        state["last_run"] = now
        found = []
        for name, module in SCANNERS:
            try:
                mod = importlib.import_module(module)
                sigs = mod.scan(regime_lookup=_regime_lookup) if name == "funding_carry" else mod.scan()
                found.extend(sigs)
            except Exception as e:
                print(f"  [alt-shadow] {name} scan failed: {e}")
        fresh = new_signals(found, state, now)
        stamp = pd.Timestamp.now(tz="UTC").tz_localize(None).isoformat()
        for s in fresh:
            s["timestamp"] = stamp
        if fresh:
            _append(fresh)
        _save_state(state)
        counts = {n: sum(s["strategy"] == n for s in fresh) for n, _ in SCANNERS}
        print(f"  [alt] scanned: {len(found)} active signal(s), {len(fresh)} new {counts} "
              f"-- new ones go to alt_executor (LIVE where alt_executor.LIVE_ENABLED).")
        return fresh
    except Exception as e:
        print(f"  [alt-shadow] cycle failed (trading unaffected): {e}")
        return []


if __name__ == "__main__":
    for s in run_shadow_cycle(force=True):
        print(f"  {s['strategy']:14s} {s.get('signal_type') or '':15s} {s['key']:10s} {s['direction']}")
