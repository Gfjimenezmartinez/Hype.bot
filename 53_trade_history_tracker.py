"""
================================================================
Script 53 — Trade History Tracker (ground truth from Hyperliquid fills)
================================================================
Builds a durable, append-only, authoritative round-trip trade history
directly from Hyperliquid's own fill records (hyperliquid_broker.py::
get_all_fills_since()), independent of this suite's own local CSV logs --
which only ever record what each bot BELIEVES it did, and can be lost or
corrupted by an unrelated local bug. Confirmed for real (2026-07-24): a
test-isolation mistake overwrote live_orders_log.csv's XMR/CASHCAT
history; Hyperliquid's own fills were completely unaffected and were
what let that history be reconstructed at all afterward. This script
exists so that reconstruction is a routine, incremental process, not a
one-off recovery.

Captures EVERY fill on the account regardless of origin -- manual trades
placed directly on Hyperliquid's UI and every strategy's bot-placed
fills are indistinguishable to the exchange, and indistinguishable here
too, by explicit design (2026-07-24 user request: "the data also has to
track our manual orders as well as yours so it catches all mistakes").

This is deliberately DATA COLLECTION ONLY -- no model, no learned
predictions, no neural network yet. A model trained on a few dozen
trades would memorize noise, not learn a real pattern (same small-n
discipline as MIN_ROWS/PERM_TEST_MIN_N/MIN_GRADED_FOR_ADAPTIVE elsewhere
in this suite -- see MIN_TRADES_FOR_ANALYSIS below). The point here is
to keep building a REAL, durable dataset so that once there's enough of
it, a learned model can be validated honestly instead of overfit
silently on noise.

Usage:
    python 53_trade_history_tracker.py                  # pull new fills, update history
    python 53_trade_history_tracker.py --profile main    # explicit wallet (default: main)
    python 53_trade_history_tracker.py --backfill-days 90   # first-run lookback window
================================================================
"""

import argparse
import json
import os
import time
import pandas as pd
import warnings
warnings.filterwarnings("ignore")

import data_loader as dl
from hyperliquid_broker import HyperliquidBroker

SUITE_DIR = os.path.dirname(os.path.abspath(__file__))
HISTORY_PATH = os.path.join(SUITE_DIR, "trade_history_ground_truth.csv")
HISTORY_COLS = ["coin", "direction", "entry_time", "exit_time", "entry_px", "exit_px",
                "total_size", "realized_pnl", "total_fees", "hold_hours", "n_fills"]

DEFAULT_BACKFILL_DAYS = 90   # first-run lookback -- Hyperliquid retains fill
                              # history far longer than this, but 90 days is
                              # plenty to seed real, recent trade context
                              # without pulling the account's entire lifetime
                              # on every fresh setup.

MIN_TRADES_FOR_ANALYSIS = 30   # same small-n discipline as this suite's
                                 # MIN_GRADED_FOR_ADAPTIVE/PERM_TEST_MIN_N --
                                 # below this many resolved round trips, don't
                                 # draw conclusions from the data, just keep
                                 # collecting it honestly.

FLATTEN_TOLERANCE = 1e-6   # abs(position) below this after a fill counts as
                             # "fully closed" -- absolute, not relative,
                             # tolerance is fine here since even the smallest-
                             # notional coins in this universe trade in sizes
                             # far larger than float rounding noise at this
                             # scale.


def _state_path(profile: str) -> str:
    return os.path.join(dl.CACHE_DIR, f"trade_history_tracker_state_{profile}.json")


def _load_state(profile: str) -> dict:
    path = _state_path(profile)
    if os.path.exists(path):
        try:
            with open(path) as f:
                return json.load(f)
        except Exception:
            pass
    return {"last_pulled_ms": None}


def _save_state(profile: str, state: dict):
    with open(_state_path(profile), "w") as f:
        json.dump(state, f)


def _load_history() -> pd.DataFrame:
    if os.path.exists(HISTORY_PATH):
        return pd.read_csv(HISTORY_PATH)
    return pd.DataFrame(columns=HISTORY_COLS)


# ============================================================
# Round-trip reconstruction
# ============================================================
def reconstruct_round_trips(fills: list) -> list:
    """
    fills: raw Hyperliquid fill dicts (as returned by
    broker.get_all_fills_since()), any order, potentially spanning many
    coins. Returns a list of CLOSED round-trip trade dicts (open through
    fully flat again) -- a coin still holding an open position at the end
    of `fills` is not returned; it'll complete (and be captured) on a
    later run once its closing fill(s) exist.

    Walks each coin's fills chronologically, tracking running position via
    each fill's own `startPosition` field (Hyperliquid provides this per
    fill, so no separate position-fetch is needed) -- a fill whose
    resulting position rounds to ~0 marks a completed round trip.
    Multiple entry fills (adds) and multiple exit fills (partial closes)
    within one round trip are aggregated into a single row: weighted-
    average entry/exit price, summed realized P&L, summed fees.
    """
    by_coin = {}
    for f in fills:
        by_coin.setdefault(f["coin"], []).append(f)

    trades = []
    for coin, coin_fills in by_coin.items():
        coin_fills = sorted(coin_fills, key=lambda f: f["time"])
        current = None
        for f in coin_fills:
            sz = float(f["sz"])
            signed = sz if f["side"] == "B" else -sz
            start_pos = float(f["startPosition"])
            end_pos = start_pos + signed

            if current is None:
                current = {"coin": coin, "direction": "LONG" if signed > 0 else "SHORT",
                           "entries": [], "closes": [], "realized_pnl": 0.0, "total_fees": 0.0}

            current["total_fees"] += float(f.get("fee", 0.0) or 0.0)
            pnl = float(f.get("closedPnl", 0.0) or 0.0)
            if pnl != 0.0:
                current["realized_pnl"] += pnl
                current["closes"].append((float(f["px"]), sz, f["time"]))
            else:
                current["entries"].append((float(f["px"]), sz, f["time"]))

            if abs(end_pos) < FLATTEN_TOLERANCE:
                entries, closes = current["entries"], current["closes"]
                if entries and closes:
                    entry_sz_total = sum(sz for _, sz, _ in entries)
                    exit_sz_total = sum(sz for _, sz, _ in closes)
                    entry_px = (sum(px * sz for px, sz, _ in entries) / entry_sz_total
                                if entry_sz_total else None)
                    exit_px = (sum(px * sz for px, sz, _ in closes) / exit_sz_total
                               if exit_sz_total else None)
                    entry_time_ms = min(t for _, _, t in entries)
                    exit_time_ms = max(t for _, _, t in closes)
                    trades.append({
                        "coin": coin, "direction": current["direction"],
                        "entry_time": pd.Timestamp(entry_time_ms, unit="ms").isoformat(),
                        "exit_time": pd.Timestamp(exit_time_ms, unit="ms").isoformat(),
                        "entry_px": entry_px, "exit_px": exit_px,
                        "total_size": entry_sz_total, "realized_pnl": current["realized_pnl"],
                        "total_fees": current["total_fees"],
                        "hold_hours": (exit_time_ms - entry_time_ms) / 3_600_000.0,
                        "n_fills": len(entries) + len(closes),
                    })
                current = None   # flat -- a later fill for this coin starts a fresh trade
    return trades


# ============================================================
# Main
# ============================================================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", default="main")
    parser.add_argument("--backfill-days", type=int, default=DEFAULT_BACKFILL_DAYS)
    args = parser.parse_args()

    broker = HyperliquidBroker(profile=args.profile)
    state = _load_state(args.profile)
    start_ms = state.get("last_pulled_ms") or int((time.time() - args.backfill_days * 86400) * 1000)

    print(f"Pulling fills since {pd.Timestamp(start_ms, unit='ms')}...")
    fills = broker.get_all_fills_since(start_ms)
    if not fills:
        print("No new fills since last pull.")
        return

    trades = reconstruct_round_trips(fills)
    history = _load_history()
    existing_keys = (set(zip(history["coin"], history["exit_time"])) if not history.empty else set())
    new_rows = [t for t in trades if (t["coin"], t["exit_time"]) not in existing_keys]

    if new_rows:
        history = pd.concat([history, pd.DataFrame(new_rows)], ignore_index=True)
        history.to_csv(HISTORY_PATH, index=False)

    state["last_pulled_ms"] = max(f["time"] for f in fills) + 1
    _save_state(args.profile, state)

    print(f"Tracked {len(new_rows)} newly-closed round-trip trade(s) this pull. "
          f"Total history: {len(history)} resolved trades.")

    if len(history) >= MIN_TRADES_FOR_ANALYSIS:
        win_rate = (history["realized_pnl"] > 0).mean()
        avg_pnl = history["realized_pnl"].mean()
        total_pnl = history["realized_pnl"].sum()
        total_fees = history["total_fees"].sum()
        print(f"\nWin rate ({len(history)} trades): {win_rate:.1%}  "
              f"avg_pnl=${avg_pnl:+.2f}  total_pnl=${total_pnl:+.2f}  total_fees=${total_fees:.2f}")
        by_coin = history.groupby("coin")["realized_pnl"].agg(["count", "sum", "mean"])
        print("\nBy coin:")
        print(by_coin.sort_values("sum").to_string())
    else:
        print(f"\nOnly {len(history)}/{MIN_TRADES_FOR_ANALYSIS} resolved trades so far -- "
              f"too few to draw conclusions yet. Still collecting real history "
              f"before any model gets trained on it.")


if __name__ == "__main__":
    main()
