"""
Grade the trade-context shadow flags (trade_context.py) against real
outcomes in the trade ledger (main_trades_log.csv), 2026-11-14.

Each flag splits closed main-book trades into flagged / not flagged; the
report compares win rate, average R and net $ between the two groups.
A flag only earns a live role (block, resize, move a stop) once BOTH groups
hold enough trades -- MIN_GROUP below -- and the gap holds in each half of
the sample. Until then the verdict says how many more trades it needs.

  python trade_context_report.py              # grade the live shadow log
  python trade_context_report.py --backfill   # also replay every ledger trade since
                                              # the clean epoch, rebuilding each one's
                                              # context from daily data before its entry

The backfill is the bot's own trades replayed with information available
at entry (levels and bands from bars that closed before the entry day), so
it is a fair first look -- but it is the same small sample, not new evidence.
"""
import argparse
import os

import numpy as np
import pandas as pd

import trade_context

SUITE_DIR = os.path.dirname(os.path.abspath(__file__))
LEDGER_PATH = os.path.join(SUITE_DIR, "main_trades_log.csv")
SHADOW_PATH = os.path.join(SUITE_DIR, "shadow_trade_context_log.csv")
BACKFILL_PATH = os.path.join(SUITE_DIR, "shadow_trade_context_backfill.csv")
MATCH_WINDOW = pd.Timedelta("15min")
MIN_GROUP = 20          # trades needed on EACH side of a flag before it's decidable

FLAGS = [("would_caution", "any caution"),
         ("barrier_too_close", "S/R barrier < 0.25R from entry"),
         ("tp1_past_barrier", "TP1 beyond the nearest barrier"),
         ("stop_inside_1d_noise", "stop inside 1-day noise"),
         ("stop_beyond_floor", "stop placed beyond support"),
         ("no_floor", "no support/resistance behind entry (365d)"),
         ("tp1_beyond_1w_q95", "TP1 beyond 1-week q95")]


CONTINUOUS = [("barrier_room_R", "room to nearest barrier (R)"),
              ("stop_hit_prob_1d", "share of days a dip reaches the stop"),
              ("floor_dist_pct", "distance to support behind entry (%)"),
              ("barrier_dist_pct", "distance to nearest barrier (%)")]


def _main_trades():
    t = pd.read_csv(LEDGER_PATH)
    t = t[t["book"] == "main"].copy()
    t["opened"] = pd.to_datetime(t["opened_utc"])
    t["coin_u"] = t["key"].astype(str).str.upper()
    return t


def backfill(trades):
    rows = []
    for _, t in trades.iterrows():
        coin = "kPEPE" if t["coin_u"] == "KPEPE" else t["key"]
        try:
            ctx = trade_context.entry_context(coin, t["direction"], t["entry_px"], t["stop_px"],
                                              t["tp1_px"], t.get("tp2_px"), as_of=t["opened"])
        except Exception as e:
            print(f"  {t['key']} {t['opened_utc']}: backfill failed ({e})")
            continue
        if ctx:
            rows.append({"timestamp": t["opened"].isoformat(), "ticker": t["key"], "strategy": t["strategy"],
                         "signal_type": t.get("signal_type") if isinstance(t.get("signal_type"), str) else "",
                         **ctx})
    df = pd.DataFrame(rows)
    df.to_csv(BACKFILL_PATH, index=False)
    print(f"backfill: {len(df)} of {len(trades)} trades -> {BACKFILL_PATH}")
    return df


def join(ctx, trades):
    """Each context row -> the ledger trade it belongs to (same coin and side,
    opened within MATCH_WINDOW). Unmatched rows are still-open or unfilled."""
    if ctx is None or ctx.empty:
        return pd.DataFrame()
    ctx = ctx.copy()
    ctx["ts"] = pd.to_datetime(ctx["timestamp"])
    ctx["coin_u"] = ctx["coin"].astype(str).str.upper()
    out = []
    for _, c in ctx.iterrows():
        m = trades[(trades["coin_u"] == c["coin_u"]) & (trades["direction"] == c["direction"])]
        m = m[(m["opened"] - c["ts"]).abs() <= MATCH_WINDOW]
        if m.empty:
            continue
        t = m.iloc[(m["opened"] - c["ts"]).abs().argmin()]
        out.append({**c.to_dict(), "result": t["result"], "pnl": t["pnl"], "r_multiple": t["r_multiple"],
                    "exit_type": t["exit_type"], "trade_id": t["trade_id"]})
    j = pd.DataFrame(out).drop_duplicates("trade_id")
    if not j.empty:
        j["barrier_too_close"] = j["barrier_room_R"].astype(float) < trade_context.BARRIER_MIN_ROOM_R
    return j


def grade(j, title):
    print(f"\n=== {title}: {len(j)} closed trades ===")
    if j.empty:
        print("  nothing to grade yet -- the shadow log fills as new entries close.")
        return
    lines = []
    half = j.sort_values("timestamp").reset_index(drop=True)
    half["half"] = np.where(half.index < len(half) // 2, 1, 2)
    for col, name in FLAGS:
        if col not in j:
            continue
        f = j[col].astype(str).str.lower() == "true"
        g = {k: j[mask] for k, mask in (("flagged", f), ("not", ~f))}
        stat = {k: (len(v), (v["result"] == "WIN").mean() if len(v) else np.nan,
                    pd.to_numeric(v["r_multiple"], errors="coerce").mean() if len(v) else np.nan,
                    v["pnl"].sum()) for k, v in g.items()}
        nf, nn = stat["flagged"][0], stat["not"][0]
        if min(nf, nn) < MIN_GROUP:
            verdict = f"not decidable: needs {MIN_GROUP} per side (has {nf} / {nn})"
        else:
            fh = half[half[col].astype(str).str.lower() == "true"]
            nh = half[half[col].astype(str).str.lower() != "true"]
            gaps = [pd.to_numeric(fh[fh.half == h]["r_multiple"], errors="coerce").mean()
                    - pd.to_numeric(nh[nh.half == h]["r_multiple"], errors="coerce").mean() for h in (1, 2)]
            verdict = ("flagged worse in both halves" if all(x < 0 for x in gaps) else
                       "flagged better in both halves" if all(x > 0 for x in gaps) else "halves disagree")
        lines.append({"flag": name,
                      "flagged n / win% / avg R / $": f"{nf} / {100 * stat['flagged'][1]:.0f}% / {stat['flagged'][2]:+.2f} / {stat['flagged'][3]:+.2f}" if nf else "0",
                      "not flagged n / win% / avg R / $": f"{nn} / {100 * stat['not'][1]:.0f}% / {stat['not'][2]:+.2f} / {stat['not'][3]:+.2f}" if nn else "0",
                      "verdict": verdict})
    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 80)
    print(pd.DataFrame(lines).to_string(index=False))

    # Continuous measures, split at their own median -- no cutoff to argue about.
    rows = []
    r = pd.to_numeric(j["r_multiple"], errors="coerce")
    for col, name in CONTINUOUS:
        x = pd.to_numeric(j.get(col), errors="coerce")
        ok = x.notna() & r.notna()
        if ok.sum() < 6:
            continue
        med = x[ok].median()
        lo, hi = ok & (x <= med), ok & (x > med)
        rho = x[ok].rank().corr(r[ok].rank())
        rows.append({"measure": name, "median": round(med, 3),
                     "low half n / win% / avg R": f"{lo.sum()} / {100 * (j[lo]['result'] == 'WIN').mean():.0f}% / {r[lo].mean():+.2f}",
                     "high half n / win% / avg R": f"{hi.sum()} / {100 * (j[hi]['result'] == 'WIN').mean():.0f}% / {r[hi].mean():+.2f}",
                     "rank corr with R": round(rho, 2),
                     "decidable": "yes" if min(lo.sum(), hi.sum()) >= MIN_GROUP else f"no (needs {MIN_GROUP} per half)"})
    if rows:
        print("\nMedian splits:")
        print(pd.DataFrame(rows).to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backfill", action="store_true",
                    help="replay every main-book ledger trade's entry context (slow: ~1s per trade)")
    args = ap.parse_args()
    trades = _main_trades()
    live = pd.read_csv(SHADOW_PATH) if os.path.exists(SHADOW_PATH) else pd.DataFrame()
    grade(join(live, trades), "live shadow log")
    if args.backfill:
        grade(join(backfill(trades), trades), "backfill (replayed at entry, same trades)")


if __name__ == "__main__":
    main()
