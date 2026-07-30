"""
================================================================
Script 49 — Momentum Feedback Loop
================================================================
Reviews 48_momentum_executor.py's own REAL trade history and reports
whether its score thresholds (EXPLOSION_SCORE_MIN / EXHAUSTION_SCORE_MIN)
and squeeze SL/TP calibration are actually earning their keep, instead of
guessing or "adding a neural network" to a strategy that's traded a
handful of times. Same philosophy as Script 26's walk-forward controller
selection and Script 29's prediction grading, applied to this bot's own
conviction scores: require real evidence before trusting a threshold.

Deliberately a REPORT, not an auto-tuner. With only a handful of real
trades so far (this strategy started trading 2026-07-17), any per-bucket
read is noise until MIN_TRADES_PER_BUCKET clears -- prints what it finds
either way, but only ever calls out an actionable suggestion once there's
enough evidence behind it. Re-run this periodically (weekly, or after
every N closed trades) as real history accumulates -- it has nothing
useful to say run twice in the same afternoon.

Usage:
    python 49_momentum_feedback.py                       # momentum wallet's log
    python 49_momentum_feedback.py --profile aggressive  # aggressive wallet's log
================================================================
"""

import argparse
import os
import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings("ignore")

SUITE_DIR = os.path.dirname(os.path.abspath(__file__))

MIN_TRADES_PER_BUCKET = 20   # same evidence bar as 21_optimal_control.py's
                              # CONTROLLER_MIN_REGIME_DAYS -- a bucket with fewer
                              # closed trades than this gets reported (so you can see
                              # it building up) but never used for a suggestion.
CONVICTION_BUCKET_EDGES = [0.60, 0.70, 0.80, 0.90, 1.01]   # conviction is swing/exhaustion
                              # score averaged /100 (see 48_momentum_executor.py's
                              # generate_momentum_signals()), so this range is where
                              # EXPLOSION_SCORE_MIN/EXHAUSTION_SCORE_MIN=65 already puts it


def log_path_for(profile: str) -> str:
    if profile == "momentum":
        return os.path.join(SUITE_DIR, "momentum_orders_log.csv")
    return os.path.join(SUITE_DIR, f"{profile}_orders_log.csv")


def load_closed_trades(path: str) -> pd.DataFrame:
    if not os.path.exists(path):
        return pd.DataFrame()
    df = pd.read_csv(path)
    if df.empty:
        return df
    df["closed"] = df.get("closed", False)
    df["closed"] = df["closed"].fillna(False).astype(bool)
    mask = (df["mode"] == "LIVE") & df["closed"] & df["realized_pnl"].notna()
    out = df[mask].copy()
    if out.empty:
        return out
    out["realized_pnl"] = out["realized_pnl"].astype(float)
    out["win"] = out["realized_pnl"] > 0
    # Which side of the bracket actually closed it -- not stored directly, but
    # derivable: for a SHORT, exit above entry can only be a loss (SL/ratchet-
    # stopped-out side), exit below entry a gain (TP/ratchet-locked-in side).
    # Mirrored for LONG. Imperfect for a ratchet-trailed exit that's still a
    # small loss relative to peak but a "stopped out on the way down from a
    # bigger gain" story -- good enough for a directional read, not a claim
    # of precision.
    is_long = out["direction"] == "LONG"
    exit_above_entry = out["exit_price"].astype(float) > out["entry_price"].astype(float)
    out["exit_side"] = np.where(exit_above_entry == is_long, "profit_side", "loss_side")
    return out


def summarize(df: pd.DataFrame, label: str) -> dict:
    n = len(df)
    if n == 0:
        return {"label": label, "n": n}
    win_rate = df["win"].mean()
    avg_pnl = df["realized_pnl"].mean()
    total_pnl = df["realized_pnl"].sum()
    expectancy = avg_pnl   # per-trade average IS the expectancy here (fixed risk framing
                             # per trade already baked into position sizing upstream)
    return {"label": label, "n": n, "win_rate": win_rate, "avg_pnl": avg_pnl,
            "total_pnl": total_pnl, "expectancy": expectancy}


def print_summary_row(s: dict):
    if s["n"] == 0:
        print(f"  {s['label']:<28} n=0     (no closed trades yet)")
        return
    evidence = "" if s["n"] >= MIN_TRADES_PER_BUCKET else f"  [insufficient evidence, need {MIN_TRADES_PER_BUCKET}]"
    print(f"  {s['label']:<28} n={s['n']:<5} win={s['win_rate']:>6.1%}  "
          f"avg_pnl=${s['avg_pnl']:>+7.4f}  total=${s['total_pnl']:>+8.4f}{evidence}")


def bucket_by_conviction(df: pd.DataFrame, edges=CONVICTION_BUCKET_EDGES) -> list:
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (df["conviction"] >= lo) & (df["conviction"] < hi)
        rows.append(summarize(df[mask], f"conviction [{lo:.2f}, {hi:.2f})"))
    return rows


def suggest_threshold(conviction_rows: list, current_min_score: float) -> str:
    """
    Only speaks up once EVERY bucket at/above the current threshold has
    cleared MIN_TRADES_PER_BUCKET -- a suggestion built on one well-sampled
    bucket and three empty ones is exactly the kind of overconfident read
    this whole script exists to avoid.
    """
    usable = [r for r in conviction_rows if r["n"] >= MIN_TRADES_PER_BUCKET]
    if len(usable) < len(conviction_rows):
        missing = len(conviction_rows) - len(usable)
        return (f"Not enough evidence yet to suggest a threshold change "
                f"({missing} conviction bucket(s) still under {MIN_TRADES_PER_BUCKET} trades).")

    best = max(usable, key=lambda r: r["expectancy"])
    worst = min(usable, key=lambda r: r["expectancy"])
    if best["expectancy"] <= 0:
        return ("Every conviction bucket has non-positive expectancy with enough "
                "evidence to trust it -- this points at the strategy's setup/exit "
                "logic itself, not the score threshold. Raising the threshold "
                "further won't fix a negative-expectancy signal.")
    if worst["label"].split()[1] == f"[{CONVICTION_BUCKET_EDGES[0]:.2f},":
        return (f"Lowest conviction bucket ({worst['label']}) is dragging down "
                f"performance (expectancy ${worst['expectancy']:+.4f} vs best "
                f"${best['expectancy']:+.4f}) -- consider raising EXPLOSION_SCORE_MIN/"
                f"EXHAUSTION_SCORE_MIN from {current_min_score:.0f} to cut it off.")
    return (f"Best-performing bucket is {best['label']} (expectancy ${best['expectancy']:+.4f}) "
            f"-- current threshold ({current_min_score:.0f}) already excludes weaker setups; "
            f"no evidence-backed change to suggest right now.")


def main():
    p = argparse.ArgumentParser(description="Script 49 — Momentum Feedback Loop")
    p.add_argument("--profile", default="momentum", metavar="PROFILE",
                    help="Which wallet's log to review (default momentum).")
    args = p.parse_args()

    path = log_path_for(args.profile)
    print("=" * 70)
    print(f"  MOMENTUM FEEDBACK LOOP -- profile={args.profile}")
    print(f"  {path}")
    print("=" * 70)

    df = load_closed_trades(path)
    if df.empty:
        print("\n  No closed LIVE trades yet -- nothing to review. Re-run once "
              "some positions have closed (via SL, TP, or the trailing ratchet).")
        return

    print(f"\n  {len(df)} closed trade(s) total.")
    print_summary_row(summarize(df, "OVERALL"))

    print("\n  By direction:")
    for direction in ("LONG", "SHORT"):
        print_summary_row(summarize(df[df["direction"] == direction], f"  {direction}"))

    print("\n  By exit side (imperfect proxy, see load_closed_trades() docstring):")
    for side in ("profit_side", "loss_side"):
        print_summary_row(summarize(df[df["exit_side"] == side], f"  {side}"))

    print("\n  By conviction bucket:")
    conviction_rows = bucket_by_conviction(df)
    for r in conviction_rows:
        print_summary_row(r)

    print("\n  By swing-score-only vs day-score-only (does one timeframe carry more signal?):")
    for col in ("swing_score", "day_score"):
        if col not in df.columns:
            continue
        median = df[col].median()
        print_summary_row(summarize(df[df[col] >= median], f"  {col} >= median ({median:.0f})"))
        print_summary_row(summarize(df[df[col] < median], f"  {col} < median ({median:.0f})"))

    print("\n" + "-" * 70)
    print("  THRESHOLD SUGGESTION")
    print("-" * 70)
    print(f"  {suggest_threshold(conviction_rows, current_min_score=65.0)}")

    print("\nFeedback review complete.")


if __name__ == "__main__":
    main()
