"""
================================================================
Guard Backtest — replays the loss-streak/cooldown/Kelly guards
against real historical trade history
================================================================
2026-09-11, built in direct response to a real gap: 50_replay_engine.py
replays generate_plan() itself (the SIGNAL layer, 17_trade_planner.py)
-- it has no path to the guards added this same session
(_check_loss_streak_guard, _check_cooldown_guard, _kelly_size_multiplier
in 30_live_executor.py), which live one layer up and depend on the LOG
of realized trades, not on the price data generate_plan() consumes.
This is a different, complementary kind of backtest: not "was the
signal right," but "would this specific risk-management rule have
changed the outcome, given the trades that actually happened."

METHOD: walk the real bot_entry trade history in EXACT chronological
order (by entry timestamp). At each entry's own moment, evaluate each
guard using ONLY the subset of the log that had ALREADY CLOSED by that
point -- a true lookahead-safe replay, calling this suite's OWN guard
functions directly (imported from 30_live_executor.py, not
reimplemented) via the log_df/as_of injection points added alongside
this file specifically so it could never silently drift from what's
actually live.

HONEST LIMITATION (stated up front, not discovered later): this can
only evaluate a guard's counterfactual effect on trades that WERE
actually placed and logged. It cannot resurrect a trade that some OTHER
gate (margin floor, notional floor, a scanner never flagging the coin
that cycle) already prevented from ever being logged -- there is
nothing to replay for a trade that never happened. This is a survivor-
biased view in that specific sense; still a legitimate and useful one
for "given what we know actually fired, would this guard have helped."

EXPLICITLY OUT OF SCOPE -- no historical data exists to test these:
  - Spread filter: needs the live bid/ask AT the moment of each
    historical entry, never recorded anywhere in this suite.
  - News/whale/macro dampeners: needs historical headline/on-chain data;
    news_feed.py's own docstring is explicit that its RSS cache is
    live-only (10-min TTL), not an archive. Reported as "not
    backtestable with available data," not silently skipped or faked.

Usage:
    python guard_backtest.py                    # all guards, live_orders_log.csv
    python guard_backtest.py --log-path main_orders_log.csv
================================================================
"""

import argparse
import warnings
warnings.filterwarnings("ignore")

import pandas as pd

import importlib
_r30 = importlib.import_module("30_live_executor")


def _load_bot_entry_trades(log_path: str) -> pd.DataFrame:
    df = pd.read_csv(log_path)
    if df.empty:
        return df
    for col in ("strategy", "origin"):
        if col not in df.columns:
            df[col] = None
    df["strategy"] = df["strategy"].fillna("meanrevert")
    df["origin"] = df["origin"].fillna("bot_entry")
    if "closed" not in df.columns:
        df["closed"] = False
    df["closed"] = df["closed"].fillna(False).astype(bool)

    # status filter (bug caught before reporting results, 2026-09-11): most
    # rows in this log are repeated "SKIPPED -- position already open"
    # entries logged every cycle for an already-open position, not new
    # entry attempts -- confirmed on real data: 4473 of 4590 bot_entry rows
    # were SKIPPED, only 160 were an actual order (PLACED/SL_ONLY/
    # TP_FAILED). Without this filter the backtest replays mostly noise
    # (the SAME already-open position re-logged dozens of times) instead
    # of genuine historical entry decisions.
    df = df[(df["origin"] == "bot_entry") & df["status"].isin(["PLACED", "SL_ONLY", "TP_FAILED"])].copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce", utc=True).dt.tz_localize(None)
    df = df[df["timestamp"].notna()]
    df = df.sort_values("timestamp").reset_index(drop=True)
    return df


def backtest_loss_streak_and_cooldown(full_log: pd.DataFrame, trades: pd.DataFrame) -> dict:
    """
    For each real bot_entry trade, in chronological order, ask: "as of
    the moment THIS trade was actually entered, would the loss-streak
    guard or cooldown guard -- evaluated on only the trades that had
    ALREADY CLOSED by then -- have blocked it?" Reports what would have
    been blocked and whether that trade actually went on to win or lose,
    so a blocked LOSER is the guard doing its job and a blocked WINNER
    is the real cost of having it active.
    """
    loss_streak_blocks, cooldown_blocks = [], []
    for _, row in trades.iterrows():
        as_of = row["timestamp"]
        coin, strategy = row["coin"], row["strategy"]
        if pd.isna(coin) or pd.isna(strategy):
            continue
        # Point-in-time view: only trades that had CLOSED before this entry existed
        visible = full_log[full_log["exit_time"].notna()].copy() if "exit_time" in full_log.columns else full_log.iloc[0:0]
        if not visible.empty:
            visible = visible.copy()
            visible["exit_time"] = pd.to_datetime(visible["exit_time"], errors="coerce", utc=True).dt.tz_localize(None)
            visible = visible[visible["exit_time"].notna() & (visible["exit_time"] < as_of)]

        blocked_ls, reason_ls = _r30._check_loss_streak_guard(coin, strategy, log_df=visible, as_of=as_of)
        blocked_cd, reason_cd = _r30._check_cooldown_guard(coin, strategy, log_df=visible, as_of=as_of)

        outcome_known = row["closed"] and pd.notna(row.get("realized_pnl"))
        pnl = float(row["realized_pnl"]) if outcome_known else None
        record = {"timestamp": as_of, "ticker": row.get("ticker"), "coin": coin, "strategy": strategy,
                   "actual_pnl": pnl, "would_block": True}
        if blocked_ls:
            loss_streak_blocks.append({**record, "reason": reason_ls})
        if blocked_cd:
            cooldown_blocks.append({**record, "reason": reason_cd})

    def _summarize(blocks, name):
        known = [b for b in blocks if b["actual_pnl"] is not None]
        blocked_losers = [b for b in known if b["actual_pnl"] < 0]
        blocked_winners = [b for b in known if b["actual_pnl"] > 0]
        pnl_saved = -sum(b["actual_pnl"] for b in blocked_losers)      # losses avoided (positive = good)
        pnl_forgone = sum(b["actual_pnl"] for b in blocked_winners)     # wins given up (positive = cost)
        print(f"\n=== {name}: {len(blocks)} historical entries would have been blocked ===")
        print(f"  Of {len(known)} with a known outcome: {len(blocked_losers)} were losers "
              f"(would have SAVED ${pnl_saved:+,.2f}), {len(blocked_winners)} were winners "
              f"(would have FORGONE ${pnl_forgone:+,.2f})")
        net = pnl_saved - pnl_forgone
        print(f"  Net counterfactual effect: ${net:+,.2f} ({'net positive -- guard would have helped' if net > 0 else 'net negative -- guard would have cost more than it saved' if net < 0 else 'net neutral'})")
        return {"n_blocked": len(blocks), "n_known": len(known), "pnl_saved": pnl_saved,
                "pnl_forgone": pnl_forgone, "net": net}

    return {"loss_streak": _summarize(loss_streak_blocks, "Loss-streak guard"),
            "cooldown": _summarize(cooldown_blocks, "Cooldown guard")}


MOMENTUM_STOP_VETO_CASCADE_EXEMPT = "cascade_continuation"   # mirrors _apply_momentum_max_stop_
                                                                # veto()'s own exemption exactly


def _backtest_max_stop_veto(trades: pd.DataFrame, strategy: str, max_stop_pct: float,
                            cascade_exempt: bool = False, cap_by_signal_type: dict = None) -> dict:
    """
    Shared by backtest_momentum_max_stop_veto()/backtest_meanrevert_max_
    stop_veto() -- for each real bot_entry trade in the given strategy,
    would that strategy's own max-stop veto (30_live_executor.py,
    _apply_momentum_max_stop_veto()/_apply_meanrevert_max_stop_veto(),
    2026-09-30/2026-10-01) have skipped it? No lookahead concern at all --
    unlike the loss-streak/cooldown/Kelly guards above, these vetoes only
    ever look at the candidate's OWN entry/sl1, never prior history, so
    there's nothing to replay point-in-time; it's a pure per-row check.

    cap_by_signal_type: optional {signal_type: cap} overriding max_stop_pct
    for specific signal_types -- mirrors 30_live_executor.MOMENTUM_STOP_
    CAP_BY_SIGNAL_TYPE (daily_breakout/major_breakout get a wider, formula-
    matched ceiling than the generic max_stop_pct every other signal_type
    still uses).
    """
    rows = trades[trades["strategy"] == strategy].copy()
    label = strategy.capitalize()
    if rows.empty:
        print(f"\n=== {label} max-stop veto: no {strategy} bot_entry trades in this log ===")
        return {"n_vetoed": 0, "pnl_saved": 0.0, "pnl_forgone": 0.0, "net": 0.0}

    if cascade_exempt and "signal_type" in rows.columns:
        exempt = rows["signal_type"] == MOMENTUM_STOP_VETO_CASCADE_EXEMPT
    else:
        exempt = pd.Series(False, index=rows.index)
    stop_pct = (rows["sl1"] - rows["entry_price"]).abs() / rows["entry_price"]
    if cap_by_signal_type and "signal_type" in rows.columns:
        cap = rows["signal_type"].map(cap_by_signal_type).fillna(max_stop_pct)
    else:
        cap = max_stop_pct
    would_veto = (stop_pct > cap) & ~exempt.fillna(False)

    vetoed = rows[would_veto]
    known = vetoed[vetoed["closed"].fillna(False) & vetoed["realized_pnl"].notna()]
    losers = known[known["realized_pnl"] < 0]
    winners = known[known["realized_pnl"] > 0]
    pnl_saved = float(-losers["realized_pnl"].sum())
    pnl_forgone = float(winners["realized_pnl"].sum())
    net = pnl_saved - pnl_forgone

    cap_label = f"implied stop > {max_stop_pct:.0%}" if not cap_by_signal_type else \
        f"implied stop > its signal_type's own cap ({max_stop_pct:.0%} default)"
    print(f"\n=== {label} max-stop veto: {len(vetoed)} of {len(rows)} historical {strategy} "
          f"entries would have been blocked ({cap_label}) ===")
    print(f"  Of {len(known)} with a known outcome: {len(losers)} were losers "
          f"(would have SAVED ${pnl_saved:+,.2f}), {len(winners)} were winners "
          f"(would have FORGONE ${pnl_forgone:+,.2f})")
    print(f"  Net counterfactual effect: ${net:+,.2f} "
          f"({'net positive -- veto would have helped' if net > 0 else 'net negative -- veto would have cost more than it saved' if net < 0 else 'net neutral'})")
    return {"n_vetoed": len(vetoed), "n_known": len(known), "pnl_saved": pnl_saved,
            "pnl_forgone": pnl_forgone, "net": net}


def backtest_momentum_max_stop_veto(trades: pd.DataFrame) -> dict:
    """Real finding this backstops (see MOMENTUM_MAX_STOP_PCT's own comment
    in 30_live_executor.py): bucketing all 111 closed momentum trades by
    stop distance, 0-1.5% -> +$33.81, 1.5-3% -> +$2.17, 3%+ -> -$104.84.
    This re-derives that same split directly from bot_entry ORDER rows
    (PLACED/SL_ONLY/TP_FAILED only, not the repeated SKIPPED noise)
    rather than the closed-trades-only view used to FIND the pattern, as
    an independent check that the two agree. Uses MOMENTUM_STOP_CAP_BY_
    SIGNAL_TYPE's per-signal_type split (2026-10-01 refinement), not a
    flat cap -- daily_breakout/major_breakout get their own wider,
    formula-matched ceiling."""
    return _backtest_max_stop_veto(trades, "momentum", _r30.MOMENTUM_MAX_STOP_PCT, cascade_exempt=True,
                                   cap_by_signal_type=_r30.MOMENTUM_STOP_CAP_BY_SIGNAL_TYPE)


def backtest_meanrevert_max_stop_veto(trades: pd.DataFrame) -> dict:
    """Real finding this backstops (see MEANREVERT_MAX_STOP_PCT's own
    comment in 30_live_executor.py): bucketing all 137 closed meanrevert
    trades by stop distance, 0-1.5% -> +$32.04, 1.5-3% -> +$10.45,
    3-5% -> +$7.36, 5%+ -> -$79.73."""
    return _backtest_max_stop_veto(trades, "meanrevert", _r30.MEANREVERT_MAX_STOP_PCT, cascade_exempt=False)


CONCENTRATION_CLUSTER_GAP_SECONDS = 120   # consecutive same-(strategy,direction) entries within
                                            # this many seconds of each other are treated as the
                                            # same live cycle -- no explicit cycle_id is logged, so
                                            # this is a time-proximity proxy; 120s comfortably
                                            # covers the real 2026-09-24 incident (4 entries across
                                            # ~50s) with margin, without merging genuinely separate
                                            # cycles (meanrevert/momentum run every few minutes at
                                            # minimum, see --interval/--momentum-interval defaults)


def backtest_concentration_cap(trades: pd.DataFrame) -> dict:
    """
    For each cluster of same-(strategy,direction) bot_entry trades fired
    within CONCENTRATION_CLUSTER_GAP_SECONDS of each other, would
    30_live_executor._cap_same_direction_concentration() (2026-09-30)
    have dropped the lowest-conviction excess beyond MAX_SAME_DIRECTION_
    NEW_ENTRIES_PER_CYCLE? Real incident this backstops: 2026-09-24
    09:47:10-09:47:59, 4 simultaneous meanrevert SHORTs (XPL/KAITO/JTO/
    FARTCOIN) -- -$40.95 of the bot's entire -$61.93 all-time net loss.

    HONEST LIMITATION (same class as this file's module docstring):
    `trades` only contains candidates that actually reached a real order
    attempt (PLACED/SL_ONLY/TP_FAILED) -- a real cycle may have proposed
    MORE candidates than that before other gates (already-positioned,
    spread, notional floor) thinned them, so a cluster size here is a
    LOWER BOUND on what the live guard would have actually seen that
    cycle, not necessarily the exact number.
    """
    cap = _r30.MAX_SAME_DIRECTION_NEW_ENTRIES_PER_CYCLE
    vetoed_rows = []
    for (strategy, direction), group in trades.groupby(["strategy", "direction"]):
        group = group.sort_values("timestamp")
        gap_sec = group["timestamp"].diff().dt.total_seconds()
        cluster_id = (gap_sec > CONCENTRATION_CLUSTER_GAP_SECONDS).fillna(True).cumsum()
        for _, cluster in group.groupby(cluster_id):
            if len(cluster) <= cap:
                continue
            ranked = cluster.sort_values("conviction", ascending=False)
            vetoed_rows.append(ranked.iloc[cap:])

    if not vetoed_rows:
        print(f"\n=== Concentration cap: no cluster of more than {cap} same-direction, "
              f"same-strategy entries within {CONCENTRATION_CLUSTER_GAP_SECONDS}s found ===")
        return {"n_vetoed": 0, "pnl_saved": 0.0, "pnl_forgone": 0.0, "net": 0.0}

    vetoed = pd.concat(vetoed_rows)
    known = vetoed[vetoed["closed"].fillna(False) & vetoed["realized_pnl"].notna()]
    losers = known[known["realized_pnl"] < 0]
    winners = known[known["realized_pnl"] > 0]
    pnl_saved = float(-losers["realized_pnl"].sum())
    pnl_forgone = float(winners["realized_pnl"].sum())
    net = pnl_saved - pnl_forgone

    print(f"\n=== Concentration cap: {len(vetoed)} historical entries would have been blocked "
          f"(excess beyond top-{cap}-by-conviction in a same-direction, same-strategy cluster) ===")
    print(f"  Of {len(known)} with a known outcome: {len(losers)} were losers "
          f"(would have SAVED ${pnl_saved:+,.2f}), {len(winners)} were winners "
          f"(would have FORGONE ${pnl_forgone:+,.2f})")
    print(f"  Net counterfactual effect: ${net:+,.2f} "
          f"({'net positive -- guard would have helped' if net > 0 else 'net negative -- guard would have cost more than it saved' if net < 0 else 'net neutral'})")
    return {"n_vetoed": len(vetoed), "n_known": len(known), "pnl_saved": pnl_saved,
            "pnl_forgone": pnl_forgone, "net": net}


def backtest_kelly_sizing(full_log: pd.DataFrame, trades: pd.DataFrame) -> dict:
    """
    For each real bot_entry trade, compute the Kelly multiplier that
    would have applied at that moment (using only PRIOR closed trades
    for that exact coin+strategy). Approximates the hypothetical PnL as
    actual_pnl * multiplier -- valid because realized PnL scales
    ~linearly with position size for a fixed entry/exit price pair and
    unchanged leverage/direction, which is exactly what this multiplier
    adjusts (size only, never price/leverage/direction).
    """
    total_actual, total_hypothetical, n_adjusted = 0.0, 0.0, 0
    for _, row in trades.iterrows():
        if not (row["closed"] and pd.notna(row.get("realized_pnl"))):
            continue
        as_of = row["timestamp"]
        coin, strategy, pnl = row["coin"], row["strategy"], float(row["realized_pnl"])
        visible = full_log[full_log["exit_time"].notna()].copy() if "exit_time" in full_log.columns else full_log.iloc[0:0]
        if not visible.empty:
            visible["exit_time"] = pd.to_datetime(visible["exit_time"], errors="coerce", utc=True).dt.tz_localize(None)
            visible = visible[visible["exit_time"].notna() & (visible["exit_time"] < as_of)]
        mult = _r30._kelly_size_multiplier(coin, strategy, log_df=visible)
        total_actual += pnl
        total_hypothetical += pnl * mult
        if mult != 1.0:
            n_adjusted += 1

    print(f"\n=== Fractional-Kelly sizing: {n_adjusted} of {len(trades)} historical entries "
          f"would have had a non-1.0x multiplier ===")
    print(f"  Actual total pnl:        ${total_actual:+,.2f}")
    print(f"  Hypothetical (Kelly-sized): ${total_hypothetical:+,.2f}")
    print(f"  Difference: ${total_hypothetical - total_actual:+,.2f}")
    if n_adjusted == 0:
        print("  (No trades ever cleared KELLY_MIN_TRADES=10 for their exact coin+strategy at the "
              "time they were entered -- consistent with the live finding that this is currently a "
              "near-total no-op. Not enough bot-only history existed yet at ANY point in this log "
              "for Kelly to have done anything differently.)")
    return {"n_adjusted": n_adjusted, "total_actual": total_actual, "total_hypothetical": total_hypothetical}


def main():
    p = argparse.ArgumentParser(description="Backtest the loss-streak/cooldown/Kelly guards against real trade history")
    p.add_argument("--log-path", default="live_orders_log.csv")
    args = p.parse_args()

    full_log = pd.read_csv(args.log_path)
    trades = _load_bot_entry_trades(args.log_path)
    print(f"Loaded {len(full_log)} total rows, {len(trades)} bot_entry entries to replay from {args.log_path}")
    if trades.empty:
        print("No bot_entry trades found -- nothing to backtest.")
        return

    print("\n" + "=" * 70)
    print("  NOTE: spread filter and news/whale/macro dampeners are NOT")
    print("  backtestable -- no historical bid/ask or headline/on-chain data")
    print("  is archived anywhere in this suite. Reporting that honestly")
    print("  rather than testing only what's convenient.")
    print("=" * 70)

    backtest_loss_streak_and_cooldown(full_log, trades)
    backtest_kelly_sizing(full_log, trades)
    backtest_momentum_max_stop_veto(trades)
    backtest_meanrevert_max_stop_veto(trades)
    backtest_concentration_cap(trades)


if __name__ == "__main__":
    main()
