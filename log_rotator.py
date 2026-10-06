"""
================================================================
log_rotator.py — archive old CLOSED rows out of the order-log CSVs
================================================================
Standalone operational utility, same category as dead_mans_switch.py /
transfer_funds.py -- NOT invoked from any bot loop, run manually or on your
own schedule. Every order-log CSV in this suite uses the same
read-whole-file / rewrite-whole-file pattern (see 30_live_executor.py's
_save_log, 48_momentum_executor.py's equivalent, new_listing_sniper.py's
_append_log) with no growth bound, so left alone they grow forever.

Archive-only, never deletes: for each configured file, rows that are
CLOSED (the `closed` column the app itself already uses to decide what's
still actionable -- see reconcile_live_orders/reconcile_pending_entries/
reconcile_tranches, which only ever act on non-closed rows) AND older than
--days are moved out to a dated file under logs_archive/, one new archive
file per run. Everything else -- every open/pending row regardless of age,
and every closed row newer than the cutoff -- is written back to the
ORIGINAL filename unchanged, so the dashboard and every reconciliation
function keep reading the exact same path with no code changes needed.

Deliberately NOT in scope: predictions_log.csv / trade_outcomes_log.csv /
pairs_outcomes_log.csv (Script 29's accuracy-tracking logs -- the dashboard's
Signals page aggregates hit-rate over their FULL history; rotating them
would silently shrink that window, which needs to be a deliberate decision,
not a default). eval_results.csv (orphan file, no writer anywhere in the
codebase) and live_orders_log_manual.csv (actively written every cycle by
_save_log as the "adopted positions" mirror, different semantics) are also
excluded.

Usage:
    python log_rotator.py                  # dry run -- prints what WOULD move, writes nothing
    python log_rotator.py --apply          # actually rotates
    python log_rotator.py --apply --days 90
================================================================
"""
import argparse
import os

import pandas as pd

SUITE_DIR = os.path.dirname(os.path.abspath(__file__))
ARCHIVE_DIR = os.path.join(SUITE_DIR, "logs_archive")

DEFAULT_DAYS = 180

# name -> (closed_col, primary_date_col, fallback_date_col)
# primary_date_col is when the row actually closed (preferred for the age
# cutoff); fallback_date_col is used when that's blank (row somehow marked
# closed without an exit_time recorded).
LOG_CONFIGS = {
    "live_orders_log.csv":        ("closed", "exit_time", "timestamp"),
    "aggressive_orders_log.csv":  ("closed", "exit_time", "timestamp"),
    "conservative_orders_log.csv":("closed", "exit_time", "timestamp"),
    "testnet_orders_log.csv":     ("closed", "exit_time", "timestamp"),
    "momentum_orders_log.csv":    ("closed", "exit_time", "timestamp"),
    "main_orders_log.csv":        ("closed", "exit_time", "timestamp"),
    "main_listing_bets_log.csv":  ("closed", "exit_time", "detected_at"),
    "new_listing_bets_log.csv":   ("closed", "exit_time", "detected_at"),
}


def _naive(series):
    """Strip tz info if present -- files are written across runs/machines
    with inconsistent tz-aware vs. tz-naive timestamp strings, and the age
    cutoff only needs day-level precision, not tz correctness."""
    if isinstance(series, pd.Series) and isinstance(series.dtype, pd.DatetimeTZDtype):
        return series.dt.tz_localize(None)
    return series


def _to_bool(series):
    """Robust to whatever pandas inferred the `closed` column as (bool,
    object of 'True'/'False' strings, or float 1.0/0.0/NaN) -- all of these
    show up depending on which rows in the CSV are NaN and which script
    wrote it."""
    if series.dtype == bool:
        return series.fillna(False)
    return series.astype(str).str.strip().str.lower().isin(["true", "1", "1.0"])


def _effective_date(df, primary_col, fallback_col):
    primary = _naive(pd.to_datetime(df[primary_col], errors="coerce")) if primary_col in df.columns else pd.NaT
    fallback = _naive(pd.to_datetime(df[fallback_col], errors="coerce")) if fallback_col in df.columns else pd.NaT
    return primary.fillna(fallback) if primary_col in df.columns and fallback_col in df.columns else (
        primary if primary_col in df.columns else fallback)


def rotate_file(path, closed_col, primary_date_col, fallback_date_col, cutoff, apply):
    name = os.path.basename(path)
    if not os.path.exists(path):
        print(f"  {name}: not found, skipping (no-op)")
        return

    df = pd.read_csv(path)
    if df.empty:
        print(f"  {name}: empty, nothing to rotate")
        return
    if closed_col not in df.columns:
        print(f"  {name}: no '{closed_col}' column, skipping (unexpected schema)")
        return

    is_closed = _to_bool(df[closed_col])
    row_date = _effective_date(df, primary_date_col, fallback_date_col)
    is_old = row_date.notna() & (row_date < cutoff)

    to_archive = df[is_closed & is_old]
    to_keep = df[~(is_closed & is_old)]

    print(f"  {name}: {len(df)} rows total -> keep {len(to_keep)}, archive {len(to_archive)}")
    if to_archive.empty or not apply:
        return

    os.makedirs(ARCHIVE_DIR, exist_ok=True)
    stamp = cutoff.strftime("%Y-%m-%d")
    archive_path = os.path.join(ARCHIVE_DIR, f"{os.path.splitext(name)[0]}_archived_{stamp}.csv")
    to_archive.to_csv(archive_path, index=False)
    to_keep.to_csv(path, index=False)
    print(f"    -> archived to {archive_path}")


def main():
    p = argparse.ArgumentParser(description="Archive old closed rows out of the order-log CSVs.")
    p.add_argument("--days", type=int, default=DEFAULT_DAYS,
                    help=f"Archive closed rows older than this many days (default: {DEFAULT_DAYS}).")
    p.add_argument("--apply", action="store_true",
                    help="Actually write changes. Without this, only prints what would move.")
    args = p.parse_args()

    cutoff = pd.Timestamp.now() - pd.Timedelta(days=args.days)  # naive-ok: days-scale cutoff, a ~7h local/UTC offset never changes which rows qualify
    print(f"[log_rotator] cutoff: closed rows older than {cutoff.date()} "
          f"({'APPLYING' if args.apply else 'DRY RUN -- pass --apply to write'})")

    for name, (closed_col, primary_date_col, fallback_date_col) in LOG_CONFIGS.items():
        rotate_file(os.path.join(SUITE_DIR, name), closed_col, primary_date_col,
                    fallback_date_col, cutoff, args.apply)


if __name__ == "__main__":
    main()
