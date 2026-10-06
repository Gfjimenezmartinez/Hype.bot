"""
================================================================
Script 60 — Momentum/Exhaustion Accuracy Check (real-fill grading)
================================================================
Script 29 grades the daily forecast stack's calls (predictions_log.csv)
against realized closes, and 17_trade_planner.py's adaptive conviction
weighting reads that history once 30 calls are graded
(MIN_GRADED_FOR_ADAPTIVE). Script 48 (momentum/exhaustion live
executor) has no equivalent: every `bot_entry` row it writes to
aggressive_orders_log.csv already carries a conviction score (blended
swing/day explosion score, see 48_momentum_executor.py's
conviction = (swing_explosion + day_explosion) / 200) and a real,
already-resolved P&L once closed -- but nothing has ever checked
whether that conviction score actually predicted anything. This script
closes that gap for the momentum track the same way Script 29 closes
it for the daily track. Unlike Script 29, there's no waiting for "next
close" needed: these are real fills, the outcome is already known the
moment `closed` flips True on a real Hyperliquid position.

Data source: aggressive_orders_log.csv's own self-reported
closed/realized_pnl columns -- the same source Script 29's "LIVE
TRADING PERFORMANCE" section already trusts for Script 30's daily
trades (see that script's summarize_live_performance). This IS a
self-reported bot log, not Hyperliquid's own fills -- it can drift
(53_trade_history_tracker.py exists precisely because a local-log bug
once corrupted history that Hyperliquid's own fills didn't lose). If a
number here looks wrong, cross-check trade_history_ground_truth.csv.

Scoped to origin=='bot_entry' rows only. 'adopted' rows (a manually- or
externally-opened position the bot found and attached a protective
stop to -- e.g. FARTCOIN, or HYPE's 2026-08-04 20:37 reconciliation
row) carry no conviction/swing_score/day_score, because the bot never
made that entry call; grading them here would be meaningless. They're
also the reason aggressive_orders_log_manual.csv exists at all -- it's
an exact mirror of the adopted rows already present in the main log
(same timestamps, same realized_pnl), so it is NOT concatenated here;
doing so would double-count real P&L (confirmed 2026-08-04: HYPE's
-$5.28 close appears in both files identically).

Same MIN_TRADES_FOR_ANALYSIS=30 small-n discipline used throughout
this suite (17_trade_planner.py's MIN_GRADED_FOR_ADAPTIVE,
25_ml_forecast_signal.py's PERM_TEST_MIN_N, 53_trade_history_tracker.py's
own MIN_TRADES_FOR_ANALYSIS): with only a handful of resolved momentum
trades, a conviction-bucket win rate is noise, not signal. Below that
bar this script still reports what it has, just labeled as too thin to
trust.

This script does NOT feed back into 48_momentum_executor.py's live
conviction/leverage sizing -- it's read-only reporting, same as Script
29. Wiring an adaptive weight into live sizing is a separate, higher-
stakes change (changes real order sizing) and should be a deliberate
follow-up once there's enough graded history to make it meaningful.

Usage:
    python 60_momentum_accuracy_check.py
================================================================
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")   # unattended-safe, see 29_live_accuracy_check.py's
                         # identical note -- never a blocking plt.show()
import matplotlib.pyplot as plt
from datetime import datetime
import warnings
warnings.filterwarnings("ignore")

SUITE_DIR = os.path.dirname(os.path.abspath(__file__))
AGGRESSIVE_LOG_PATH = os.path.join(SUITE_DIR, "aggressive_orders_log.csv")
PLOT_PATH = os.path.join(SUITE_DIR, "reports", "momentum_accuracy.png")

MIN_TRADES_FOR_ANALYSIS = 30    # see docstring -- same bar as the rest of the suite

CONVICTION_BINS = [0.0, 0.60, 0.70, 0.80, 1.01]
CONVICTION_LABELS = ["<0.60", "0.60-0.70", "0.70-0.80", "0.80+"]


def _load_graded_momentum_trades() -> pd.DataFrame:
    """Real, closed, bot-decided momentum/exhaustion trades with a known
    conviction score at entry. Empty frame (not an error) if the log is
    missing or nothing qualifies yet."""
    if not os.path.exists(AGGRESSIVE_LOG_PATH):
        return pd.DataFrame()
    df = pd.read_csv(AGGRESSIVE_LOG_PATH)
    if df.empty or "origin" not in df.columns:
        return pd.DataFrame()

    df["closed"] = df.get("closed", False)
    df["closed"] = df["closed"].fillna(False).astype(bool)

    mask = (
        (df.get("mode") == "LIVE")
        & (df["origin"] == "bot_entry")
        & df["closed"]
        & df["realized_pnl"].notna()
        & df["conviction"].notna()
    )
    graded = df[mask].copy()
    if graded.empty:
        return graded
    graded["realized_pnl"] = graded["realized_pnl"].astype(float)
    graded["conviction"] = graded["conviction"].astype(float)
    graded["win"] = graded["realized_pnl"] > 0
    graded["conviction_bucket"] = pd.cut(
        graded["conviction"], bins=CONVICTION_BINS, labels=CONVICTION_LABELS, right=False
    )
    return graded


def _pearson_or_none(x: pd.Series, y: pd.Series):
    """np.corrcoef on <2 points or a zero-variance series raises/NaNs --
    return None instead of letting either kill the report."""
    if len(x) < 2 or x.std() == 0 or y.std() == 0:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def plot_conviction_vs_outcome(graded: pd.DataFrame):
    if graded.empty:
        return
    plt.style.use("seaborn-v0_8-darkgrid")
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    colors = ["seagreen" if w else "crimson" for w in graded["win"]]
    axes[0].scatter(graded["conviction"], graded["realized_pnl"], c=colors, alpha=0.85, s=60)
    axes[0].axhline(0, color="gray", lw=1, ls="--")
    axes[0].set_xlabel("Conviction at entry")
    axes[0].set_ylabel("Realized P&L ($)")
    axes[0].set_title("Momentum trades: conviction vs. real outcome")
    axes[0].grid(alpha=0.3)

    bucket_pnl = graded.groupby("conviction_bucket", observed=True)["realized_pnl"].sum()
    bucket_colors = ["crimson" if v < 0 else "seagreen" for v in bucket_pnl.values]
    axes[1].bar(bucket_pnl.index.astype(str), bucket_pnl.values, color=bucket_colors, alpha=0.85)
    axes[1].set_title("Total P&L by conviction bucket")
    axes[1].set_ylabel("Total realized P&L ($)")
    axes[1].grid(axis="y", alpha=0.3)

    fig.suptitle("Script 48 Momentum Track — Conviction Accuracy Check", fontsize=13, fontweight="bold")
    plt.tight_layout()
    os.makedirs(os.path.dirname(PLOT_PATH), exist_ok=True)
    plt.savefig(PLOT_PATH, dpi=120)
    plt.close(fig)


def main():
    print("=" * 70)
    print("  MOMENTUM/EXHAUSTION ACCURACY CHECK -- Script 48's real fills")
    print(f"  {datetime.now():%Y-%m-%d %H:%M}")  # naive-ok: cosmetic console header only
    print("  (Read-only. Does not place orders or change live sizing.)")
    print("=" * 70)

    graded = _load_graded_momentum_trades()
    if graded.empty:
        print("\n  No closed, bot-decided (origin=bot_entry) momentum trades with a "
              "logged conviction score yet.")
        print("  Nothing to grade until Script 48 has closed at least one such trade.")
        return

    n = len(graded)
    win_rate = graded["win"].mean()
    total_pnl = graded["realized_pnl"].sum()
    avg_pnl = graded["realized_pnl"].mean()
    thin = n < MIN_TRADES_FOR_ANALYSIS

    print(f"\n  Graded momentum trades: {n}"
          + (f"  (below the {MIN_TRADES_FOR_ANALYSIS}-trade bar -- treat everything "
             f"below as noise, not signal)" if thin else ""))
    print(f"  Win rate: {win_rate:.1%}   Total P&L: ${total_pnl:+,.2f}   Avg P&L: ${avg_pnl:+,.2f}")

    best = graded.loc[graded["realized_pnl"].idxmax()]
    worst = graded.loc[graded["realized_pnl"].idxmin()]
    print(f"  Best:  {best['coin']}  ${best['realized_pnl']:+,.2f}  (conviction={best['conviction']:.2f})")
    print(f"  Worst: {worst['coin']}  ${worst['realized_pnl']:+,.2f}  (conviction={worst['conviction']:.2f})")

    print("\n  By conviction bucket:")
    bucket_stats = (graded.groupby("conviction_bucket", observed=True)
                     .agg(trades=("realized_pnl", "count"),
                          win_rate=("win", "mean"),
                          total_pnl=("realized_pnl", "sum"),
                          avg_pnl=("realized_pnl", "mean")))
    print(bucket_stats.to_string(formatters={
        "win_rate": "{:.1%}".format, "total_pnl": "${:+,.2f}".format, "avg_pnl": "${:+,.2f}".format,
    }))

    if "strategy" in graded.columns and graded["strategy"].nunique() > 1:
        print("\n  By strategy:")
        strat_stats = (graded.groupby("strategy", observed=True)
                        .agg(trades=("realized_pnl", "count"),
                             win_rate=("win", "mean"),
                             total_pnl=("realized_pnl", "sum")))
        print(strat_stats.to_string(formatters={
            "win_rate": "{:.1%}".format, "total_pnl": "${:+,.2f}".format,
        }))

    print("\n  Does the conviction score actually predict anything? "
          + ("(informal only -- n too small to trust)" if thin else "(n clears the 30-trade bar)"))
    for col in ("conviction", "swing_score", "day_score"):
        if col not in graded.columns or graded[col].isna().all():
            continue
        r_pnl = _pearson_or_none(graded[col], graded["realized_pnl"])
        r_win = _pearson_or_none(graded[col], graded["win"].astype(float))
        r_pnl_str = f"{r_pnl:+.2f}" if r_pnl is not None else "n/a"
        r_win_str = f"{r_win:+.2f}" if r_win is not None else "n/a"
        print(f"    {col:12s} corr(vs P&L)={r_pnl_str}   corr(vs win/loss)={r_win_str}")

    try:
        plot_conviction_vs_outcome(graded)
        print(f"\n  Chart saved to {PLOT_PATH}")
    except Exception as e:
        print(f"\n  Chart skipped ({e})")

    if thin:
        print(f"\n  {n}/{MIN_TRADES_FOR_ANALYSIS} graded -- re-run this after more momentum "
              f"trades close. This report always recomputes fresh from "
              f"aggressive_orders_log.csv, so there's no separate history file to maintain; "
              f"just run it again whenever you want an updated read.")

    print("\nMomentum accuracy check complete.")


if __name__ == "__main__":
    main()
