"""
================================================================
Script 50 — Replay Engine / Shadow Backtester
================================================================
Drives the REAL generate_plan() (17_trade_planner.py) over historical
daily bars, causally (no lookahead), with REAL position sizing/leverage
and REAL SL/TP bracket resolution -- not 16_backtesting.py's
strat_trade_planner(), which deliberately reduces generate_plan()'s
output to a bare +1/-1/0 direction and trades a fixed 95%-of-cash
allocation with no stop/target simulation at all (that file's own
docstring: "this measures whether the entry/exit LOGIC has historical
edge, not Script 17's leverage or position sizing"). This script exists
to answer the other question: given a candidate CODE CHANGE, what would
the bot's REAL sizing/brackets have produced against real history?

Motivating problem (2026-07-22): a real bug in hyperliquid_broker.py's
get_equity() (double-counting Spot+Perps, ~$260 equity overstatement)
was only caught because the user noticed something looked wrong on the
live account and asked about it. Every other fix that session was
validated by hand-running snippets against live/cached data in the
moment, not against a repeatable historical harness. The intended
workflow here: run this script against the OLD code (git stash / a
separate worktree checkout), run it again against the NEW code, then
--diff the two trade logs to see exactly what changed BEFORE trusting
the change live.

Reuses, does not duplicate:
  - 16_backtesting.py::trade_planner_lookahead_guard() -- disables the
    same 4 generate_plan()-reachable globals (ML_AVAILABLE,
    ADAPTIVE_SIGNAL_WEIGHTS, WALKFORWARD_MODEL_SELECTION,
    CONTROLLER_WALKFORWARD_SELECTION) that leak live/wall-clock state
    into a historical call -- see that function's own docstring for why
    each one specifically leaks. Traced directly (2026-07-22): with all
    four off, generate_plan() never touches .cache/walkforward_best_
    model.json, .cache/controller_walkforward_best.json,
    predictions_log.csv, trade_outcomes_log.csv, or live_orders_log.csv
    -- every one of those call sites is a guaranteed no-op, not just
    unlikely to fire. The only filesystem touch during a replay is the
    one-time load_all_assets() parquet read at the start (shared market-
    data caching, not live-decision state).
  - 29_live_accuracy_check.py::resolve_open_trades() -- the exact
    SL1/SL2/TP1/TP2 bracket-resolution logic (conservative SL-before-TP
    tie-break on an ambiguous daily bar) the live paper-tracking already
    uses, called here unmodified rather than re-implemented.
  - 16_backtesting.py::calc_metrics()/trade_stats() -- Sharpe/max-DD/
    win-rate/profit-factor, reused for this script's own summary output.

What's actually new here (the real gap the above didn't already cover):
build_daily_equity() -- a mark-to-market equity engine using each
trade's REAL position_pct/leverage (position_pct from
calc_position_size() is ALREADY the full notional-exposure percentage,
capped at leverage*100 -- see that function's own math -- so leverage is
NOT a further multiplier on top of position_pct; using both would
double-count it).

Momentum replay is explicitly OUT OF SCOPE: 27_momentum_screener.py::
scan_once() has no historical-data injection seam (always live-fetches
or hits a 1-hour rolling cache, never an accumulating archive), and
Hyperliquid's API caps intraday fetch depth (~208 days for 1h bars per
25_ml_forecast_signal.py's own TIMEFRAME_CANDIDATES comment, less for
finer intervals) -- a genuine momentum replay needs a separate intraday-
archival project first, not something to half-build here.

Book-level apply_portfolio_risk_adjustments() (gross exposure cap +
copula concentration) is also OUT OF SCOPE for v1: it needs every
ticker's SAME-DAY plan to compute cross-ticker concentration, which is
incompatible with this script's per-ticker "skip straight to resolved
exit" loop without a fully synchronized cross-ticker day-by-day
redesign. Per-ticker trade logs/equity curves already cover the
motivating use case (validating a signal/sizing/broker-adjacent change).

Usage:
    python 50_replay_engine.py --label baseline --tickers BTC ETH
    python 50_replay_engine.py --label candidate --tickers BTC ETH   # after a code change
    python 50_replay_engine.py --diff baseline candidate
================================================================
"""

import os
import json
import argparse
import subprocess
from datetime import datetime
from importlib import import_module as _im

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings("ignore")

from data_loader import load_all_assets, LOOKBACK_DAYS

_r16 = _im("16_backtesting")
_r17 = _im("17_trade_planner")
_r29 = _im("29_live_accuracy_check")

generate_plan = _r17.generate_plan
resolve_open_trades = _r29.resolve_open_trades
trade_planner_lookahead_guard = _r16.trade_planner_lookahead_guard
calc_metrics = _r16.calc_metrics
trade_stats = _r16.trade_stats

SUITE_DIR = os.path.dirname(os.path.abspath(__file__))
REPORTS_DIR = os.path.join(SUITE_DIR, "reports", "replay")

DEFAULT_MIN_HISTORY = 120   # matches 16_backtesting.TRADE_PLANNER_CONFIG["min_history"]
DEFAULT_HORIZON_DAYS = _r17.HORIZON_DAYS
DEFAULT_CAPITAL = _r17.CAPITAL


# ============================================================
# Walk-forward replay (per ticker)
# ============================================================
def replay_ticker(ticker, df, capital=DEFAULT_CAPITAL, min_history=DEFAULT_MIN_HISTORY,
                   max_risk_pct=None, max_leverage=None, max_position_pct=None,
                   horizon_days=None, refit_days=1, start_i=None, end_i=None):
    """
    Walk-forward replay of generate_plan() over df's real history, with
    real position sizing/leverage and real SL/TP bracket resolution (via
    Script 29's resolve_open_trades(), reused unmodified) -- not Script
    16's fixed-95%-cash/no-bracket TradePlanner strategy. At most one
    open position per ticker at a time, matching how the live bot
    operates ("at most one logical trade per coin", per 30_live_
    executor.py's own module docstring).

    df: full historical daily OHLCV for `ticker` (already loaded once via
    load_all_assets() -- never re-fetched inside this loop).
    Returns (trade_rows: list[dict], equity: np.ndarray of len(df)).
    """
    horizon_days = horizon_days or DEFAULT_HORIZON_DAYS
    n = len(df)
    i = max(min_history, start_i if start_i is not None else min_history)
    last_i = min(end_i if end_i is not None else n, n)
    trade_rows = []

    plan_kwargs = {}
    if max_risk_pct is not None:
        plan_kwargs["max_risk_pct"] = max_risk_pct
    if max_leverage is not None:
        plan_kwargs["max_leverage"] = max_leverage
    if max_position_pct is not None:
        plan_kwargs["max_position_pct"] = max_position_pct

    with trade_planner_lookahead_guard():
        while i < last_i:
            if (i - min_history) % refit_days != 0:
                i += 1
                continue

            window = df.iloc[:i + 1]   # bars up to and including i only -- causal, no lookahead
            try:
                plan = generate_plan(ticker, window, capital=capital, **plan_kwargs)
            except Exception as e:
                trade_rows.append({"ticker": ticker, "entry_date": str(df.index[i].date()),
                                    "status": "PLAN_ERROR", "error": str(e)})
                i += 1
                continue

            if plan["direction"] not in ("LONG", "SHORT"):
                i += 1
                continue

            # ---- Actionable: open a position, resolve it via Script 29's
            # existing bracket-resolution logic (direct reuse, not a port).
            entry_date = df.index[i]
            one_row = pd.DataFrame([{
                "ticker": ticker, "entry_date": str(entry_date.date()),
                "direction": plan["direction"], "entry_price": plan["entry"],
                "sl1": plan["sl1"], "sl2": plan["sl2"], "tp1": plan["tp1"], "tp2": plan["tp2"],
                "status": "OPEN", "exit_date": np.nan, "exit_price": np.nan,
                "return_pct": np.nan, "days_held": np.nan,
                "regime": plan["regime"], "crisis_pilot": plan.get("crisis_pilot", False),
            }])
            resolved = resolve_open_trades(one_row, {ticker: df}, max_hold_days=horizon_days)
            row = resolved.iloc[0].to_dict()

            bayes = plan.get("bayes_detect") or {}
            row.update({
                "position_pct": plan["position_pct"], "leverage": plan["leverage"],
                "conviction": plan["conviction"], "trend": plan["trend"],
                "fc_source": plan["fc_source"], "controller_method": plan["controller_method"],
                "bayes_signal": bayes.get("signal"), "bayes_confidence": bayes.get("confidence"),
                # Recorded explicitly rather than left implicit -- a --diff
                # between two runs should never be misread as "ML signal
                # changed" when really ML is off in both (see module
                # docstring: trade_planner_lookahead_guard() forces it off).
                "ml_disabled": True,
            })
            trade_rows.append(row)

            if row["status"] == "OPEN":
                break   # ran out of future bars to resolve this trade -- still open at replay end
            exit_i = df.index.get_loc(pd.Timestamp(row["exit_date"]))
            i = exit_i + 1   # skip forward -- at most one open position per ticker

    equity = build_daily_equity(df, trade_rows, capital)
    return trade_rows, equity


# ============================================================
# Mark-to-market equity engine -- the one real gap 16_backtesting.py's
# fixed-95%-cash/no-bracket backtest() doesn't cover.
# ============================================================
def build_daily_equity(df, trade_rows, initial_capital, commission=None, slippage=None):
    """
    Mark-to-market daily equity using each trade's REAL position_pct
    (already the full notional-exposure percentage from
    calc_position_size() -- capped at leverage*100, NOT a base amount
    leverage further multiplies; using both would double-count
    leverage). Flat between trades. Commission+slippage applied once at
    entry and once at exit. Same length/index as df, so
    16_backtesting.calc_metrics()/trade_stats() work on it unmodified.
    """
    commission = _r16.COMMISSION if commission is None else commission
    slippage = _r16.SLIPPAGE if slippage is None else slippage
    n = len(df)
    close = df["close"].values
    equity = np.empty(n)
    idx_of = {ts: k for k, ts in enumerate(df.index)}

    capital = float(initial_capital)   # settled cash, updates only at trade exit
    cursor = 0                         # next day not yet written into `equity`

    real_trades = [t for t in trade_rows if t.get("status") not in (None, "PLAN_ERROR")]
    real_trades.sort(key=lambda t: t["entry_date"])

    for t in real_trades:
        entry_ts = pd.Timestamp(t["entry_date"])
        entry_i = idx_of.get(entry_ts)
        if entry_i is None or entry_i < cursor:
            continue   # shouldn't happen (loop already skips to each exit), defensive only

        equity[cursor:entry_i] = capital   # flat leading up to entry

        direction_sign = 1 if t["direction"] == "LONG" else -1
        pos_frac = float(t["position_pct"]) / 100.0   # already leverage-capped, see docstring
        entry_price = float(t["entry_price"]) * (1 + slippage * direction_sign)
        entry_cost = abs(capital * pos_frac) * commission
        capital_at_entry = capital

        has_exit = t["status"] != "OPEN" and pd.notna(t.get("exit_date"))
        last_open_i = (idx_of.get(pd.Timestamp(t["exit_date"]), n - 1) if has_exit else n - 1)

        for k in range(entry_i, min(last_open_i, n - 1) + 1):
            ret = direction_sign * (close[k] - entry_price) / entry_price
            equity[k] = capital_at_entry - entry_cost + capital_at_entry * pos_frac * ret

        cursor = min(last_open_i, n - 1) + 1

        if has_exit and last_open_i < n:
            exit_price = float(t["exit_price"]) * (1 - slippage * direction_sign)
            exit_ret = direction_sign * (exit_price - entry_price) / entry_price
            exit_notional = capital_at_entry * pos_frac * (1 + exit_ret)
            exit_cost = abs(exit_notional) * commission
            realized_pnl = capital_at_entry * pos_frac * exit_ret - entry_cost - exit_cost
            capital = capital_at_entry + realized_pnl
            equity[last_open_i] = capital

    equity[cursor:] = capital
    return equity


# ============================================================
# Output: trade log, equity curve, summary, manifest
# ============================================================
def _git_sha():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=SUITE_DIR,
                                        stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return None


def run_replay(tickers, label, capital, min_history, max_risk_pct, max_leverage,
               max_position_pct, horizon_days, refit_days, lookback_days,
               commission, slippage, quiet=False):
    out_dir = os.path.join(REPORTS_DIR, label)
    os.makedirs(out_dir, exist_ok=True)

    assets = load_all_assets(period_days=lookback_days)
    if tickers:
        assets = {t: assets[t] for t in tickers if t in assets}

    all_trade_rows = []
    summary_rows = []
    for ticker, df in assets.items():
        trade_rows, equity = replay_ticker(
            ticker, df, capital=capital, min_history=min_history,
            max_risk_pct=max_risk_pct, max_leverage=max_leverage,
            max_position_pct=max_position_pct, horizon_days=horizon_days,
            refit_days=refit_days)
        for row in trade_rows:
            row["ticker"] = ticker
        all_trade_rows.extend(trade_rows)

        pd.DataFrame({"date": df.index, "equity": equity}).to_csv(
            os.path.join(out_dir, f"equity_{ticker}.csv"), index=False)

        fig, ax = plt.subplots(figsize=(10, 4))
        ax.plot(df.index, equity)
        ax.set_title(f"{ticker} — replay equity ({label})")
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, f"equity_{ticker}.png"))
        plt.close(fig)

        metrics = calc_metrics(equity, df)
        real_trades_for_stats = [
            {**t, "pnl": _trade_pnl(t, capital)} for t in trade_rows
            if t.get("status") not in (None, "PLAN_ERROR", "OPEN")
        ]
        stats = trade_stats(real_trades_for_stats)
        summary_rows.append({"ticker": ticker, **metrics, **stats})

        if not quiet:
            print(f"  {ticker}: {stats['n_trades']} trade(s), "
                  f"total_return={metrics['total_return']:.2f}%, "
                  f"sharpe={metrics['sharpe']:.2f}, max_dd={metrics['max_drawdown']:.2f}%")

    pd.DataFrame(all_trade_rows).to_csv(os.path.join(out_dir, "trade_log.csv"), index=False)
    pd.DataFrame(summary_rows).to_csv(os.path.join(out_dir, "summary.csv"), index=False)
    manifest = {
        "label": label, "timestamp": datetime.now().isoformat(), "git_sha": _git_sha(),  # naive-ok: human-readable run-manifest label only, never compared programmatically
        "tickers": list(assets.keys()), "capital": capital, "min_history": min_history,
        "max_risk_pct": max_risk_pct, "max_leverage": max_leverage,
        "max_position_pct": max_position_pct, "horizon_days": horizon_days,
        "refit_days": refit_days, "lookback_days": lookback_days,
        "commission": commission, "slippage": slippage,
    }
    with open(os.path.join(out_dir, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)

    print(f"\nReplay '{label}' complete -> {out_dir}")
    return out_dir


def _trade_pnl(trade_row, capital):
    """Approximate $ P&L for a single resolved trade, for trade_stats()'s
    win-rate/profit-factor computation (which only needs a 'pnl' sign/
    magnitude per trade, not a precise dollar figure tied to compounding
    capital across the whole replay)."""
    if pd.isna(trade_row.get("return_pct")):
        return 0.0
    pos_frac = float(trade_row.get("position_pct", 0)) / 100.0
    return capital * pos_frac * float(trade_row["return_pct"])


# ============================================================
# --diff mode
# ============================================================
def diff_labels(label_a, label_b):
    path_a = os.path.join(REPORTS_DIR, label_a, "trade_log.csv")
    path_b = os.path.join(REPORTS_DIR, label_b, "trade_log.csv")
    df_a = pd.read_csv(path_a)
    df_b = pd.read_csv(path_b)

    key = ["ticker", "entry_date"]
    merged = df_a.merge(df_b, on=key, how="outer", suffixes=(f"_{label_a}", f"_{label_b}"),
                         indicator=True)

    compare_cols = ["direction", "status", "exit_date", "return_pct", "position_pct", "leverage"]
    diff_mask = merged["_merge"] != "both"
    for col in compare_cols:
        ca, cb = f"{col}_{label_a}", f"{col}_{label_b}"
        if ca in merged.columns and cb in merged.columns:
            diff_mask |= (merged[ca].astype(str) != merged[cb].astype(str))

    diffs = merged[diff_mask]
    print(f"Comparing '{label_a}' vs '{label_b}': {len(diffs)} differing/one-sided row(s) "
          f"out of {len(merged)} total.")
    if len(diffs):
        pd.set_option("display.width", 200)
        print(diffs.to_string())
    return diffs


# ============================================================
# CLI
# ============================================================
def main():
    p = argparse.ArgumentParser(description="Script 50 — Replay Engine / Shadow Backtester")
    p.add_argument("--label", default=None, help="Namespaces reports/replay/<label>/; "
                   "auto-timestamp if omitted. Running two labels and --diff'ing them is the "
                   "core workflow -- validate a code change against real history before "
                   "trusting it live.")
    p.add_argument("--tickers", nargs="*", default=None, metavar="T",
                   help="Restrict to a subset (e.g. --tickers BTC ETH); default full universe.")
    p.add_argument("--lookback-days", type=int, default=LOOKBACK_DAYS)
    p.add_argument("--min-history", type=int, default=DEFAULT_MIN_HISTORY)
    p.add_argument("--capital", type=float, default=DEFAULT_CAPITAL)
    p.add_argument("--max-risk-pct", type=float, default=None)
    p.add_argument("--max-leverage", type=float, default=None)
    p.add_argument("--max-position-pct", type=float, default=None)
    p.add_argument("--horizon-days", type=int, default=DEFAULT_HORIZON_DAYS)
    p.add_argument("--refit-days", type=int, default=1,
                   help="1 = evaluate every flat day (default, full fidelity). >1 skips days "
                   "between evaluations -- an explicit speed/fidelity tradeoff, not the default, "
                   "since this tool's purpose is precision validation of a code change.")
    p.add_argument("--commission", type=float, default=_r16.COMMISSION)
    p.add_argument("--slippage", type=float, default=_r16.SLIPPAGE)
    p.add_argument("--quiet", action="store_true")
    p.add_argument("--diff", nargs=2, metavar=("LABEL_A", "LABEL_B"), default=None,
                   help="Skip replay; diff two existing labels' trade logs instead.")
    args = p.parse_args()

    if args.diff:
        diff_labels(*args.diff)
        return

    label = args.label or datetime.now().strftime("%Y%m%d_%H%M%S")  # naive-ok: human-readable folder-name label only
    run_replay(args.tickers, label, args.capital, args.min_history, args.max_risk_pct,
               args.max_leverage, args.max_position_pct, args.horizon_days, args.refit_days,
               args.lookback_days, args.commission, args.slippage, quiet=args.quiet)


if __name__ == "__main__":
    main()
