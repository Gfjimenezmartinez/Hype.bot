"""Shadow-period review (2026-11-28; scheduled for 2026-12-02 10:00 local via
the QuantShadowReview task -> run_shadow_review.ps1).

Read-only: places no orders and changes no state. Grades everything the
shadow bot has logged since it went to paper equity (Nov 24), and writes
reports/shadow_review_<date>.md:

  1. Health     tracebacks / restarts in the bot log
  2. Shadow book  per strategy and signal type: n, win %, avg R, total R,
                  P&L, day-clustered t of R (trades on the same day are not
                  independent)
  3. Forecasts  does fc_total / fc_v2 (signed by trade direction) line up
                with realized R?
  4. Weekly gate  meanrevert entries by weekday before / after the 11-27 fix
  5. Overlays   rows per per-entry overlay log
  6. Alt strategies  67's shadow signals graded on candles (last 30 days)

A verdict needs n >= 20 closed trades; below that the table says so.

Run:  python shadow_review.py [out_dir]
"""
import contextlib
import importlib
import io
import os
import re
from datetime import datetime, timezone

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
SHADOW_START = pd.Timestamp("2026-11-24")          # paper-equity shadow run began
GATE_FIX = pd.Timestamp("2026-11-27 19:24")        # 11:24 PST restart, in UTC
MIN_N = 20
OVERLAYS = ["quantile_tranche", "efficiency_ratio", "token_unlock", "btc_vol",
            "weekly_rsi", "key_levels", "trade_context"]


def _p(name):
    return os.path.join(ROOT, name)


def _md(df, floatfmt=3):
    if df is None or df.empty:
        return "_none_\n"
    df = df.copy()
    for c in df.columns:
        if pd.api.types.is_float_dtype(df[c]):
            df[c] = df[c].round(floatfmt)
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join("" if pd.isna(v) else str(v) for v in r.values) + " |")
    return "\n".join(lines) + "\n"


def _cluster_t(r, day):
    """t-stat of mean R with trades clustered by day."""
    g = pd.DataFrame({"r": r.values, "d": day.values}).groupby("d")["r"].sum()
    n = len(r)
    if len(g) < 3 or n == 0:
        return np.nan
    m = r.mean()
    resid = pd.DataFrame({"e": (r - m).values, "d": day.values}).groupby("d")["e"].sum()
    se = np.sqrt((resid ** 2).sum()) / n
    return float(m / se) if se > 0 else np.nan


def health():
    out = ["## 1. Health\n"]
    log = _p(os.path.join("bot_logs", "main_shadow.log"))
    wrap = _p(os.path.join("bot_logs", "shadow_wrapper.log"))
    if os.path.exists(wrap):
        lines = [l for l in open(wrap, encoding="utf-8", errors="replace")
                 if l[:10] >= str(SHADOW_START.date())]
        exits = [l for l in lines if "exited with code" in l]
        out.append(f"- Wrapper restarts since {SHADOW_START.date()}: **{len(exits)}** "
                   "(includes deliberate restarts for code updates)\n")
    if os.path.exists(log):
        with open(log, "rb") as f:
            f.seek(max(0, os.path.getsize(log) - 60_000_000))
            text = f.read().decode("utf-8", errors="replace")
        tb = text.count("Traceback")
        errs = re.findall(r"^.*(?:Error|error)[^\n]{0,80}", text, re.M)
        kinds = pd.Series([re.sub(r"[0-9a-fA-F]{6,}|\d+(\.\d+)?", "N", e)[:90] for e in errs]).value_counts()
        out.append(f"- Traceback blocks in the recent log: **{tb}** (one error with chained "
                   "'During handling...' causes prints several; the distinct errors are listed below)\n")
        if tb:
            # the exception line that ends each traceback, plus the latest bot clock line before it
            lines = text.splitlines()
            kinds_tb, last_seen = {}, {}
            clock = None
            in_tb = False
            for l in lines:
                m = re.search(r"(20\d\d-\d\d-\d\d[ T]\d\d:\d\d)", l)
                if m and not in_tb:
                    clock = m.group(1)
                if l.startswith("Traceback"):
                    in_tb = True
                elif in_tb and re.match(r"^[A-Za-z_.]+(Error|Exception|Interrupt|Exit)\b", l):
                    k = re.sub(r"\d+(\.\d+)?", "N", l.strip())[:110]
                    kinds_tb[k] = kinds_tb.get(k, 0) + 1
                    last_seen[k] = clock
                    in_tb = False
            for k, v in sorted(kinds_tb.items(), key=lambda kv: -kv[1]):
                out.append(f"  - {v}x `{k}` (last near {last_seen[k] or '?'})\n")
        if not kinds.empty:
            out.append("- Most common error lines (handled unless a traceback is shown):\n")
            for k, v in kinds.head(6).items():
                out.append(f"  - {v}x `{k.strip()}`\n")
        last = [l for l in text.splitlines() if "Sleeping" in l][-1:]
        out.append(f"- Last cycle line: `{last[0].strip() if last else 'none found'}`\n")
    return "".join(out)


def shadow_book():
    path = _p("shadow_trades_log.csv")
    if not os.path.exists(path):
        return "## 2. Shadow book\n\n_no shadow_trades_log.csv_\n", None
    s = pd.read_csv(path)
    s["opened"] = pd.to_datetime(s["opened_at"], errors="coerce")
    s = s[s["opened"] >= SHADOW_START]
    out = ["## 2. Shadow book (paper, $10k)\n\n",
           f"Status counts: {s['status'].value_counts().to_dict()}\n\n"]
    c = s[s["status"] == "CLOSED"].copy()
    if c.empty:
        out.append("_no closed trades yet_\n")
        return "".join(out), c
    c["day"] = c["opened"].dt.normalize()
    c["signal_type"] = c["signal_type"].fillna("-")

    def table(keys):
        rows = []
        for k, g in c.groupby(keys):
            k = k if isinstance(k, tuple) else (k,)
            n = len(g)
            rows.append({**dict(zip(keys, k)), "n": n, "win%": round(100 * (g.r_mult > 0).mean()),
                         "avg_R": g.r_mult.mean(), "total_R": g.r_mult.sum(), "pnl_$": g.pnl_usd.sum(),
                         "t(day)": _cluster_t(g.r_mult, g.day),
                         "verdict": ("too few" if n < MIN_N else
                                     "edge?" if _cluster_t(g.r_mult, g.day) > 2 else
                                     "losing" if _cluster_t(g.r_mult, g.day) < -2 else "no edge yet")})
        return pd.DataFrame(rows)

    out.append("### By strategy\n\n" + _md(table(["strategy"])) + "\n")
    out.append("### By strategy and signal type\n\n" + _md(table(["strategy", "signal_type"])) + "\n")
    out.append("### By outcome\n\n" + _md(c.groupby("outcome").r_mult.agg(n="count", avg_R="mean")
                                           .reset_index()) + "\n")
    out.append(f"Total: **{len(c)}** closed, P&L **${c.pnl_usd.sum():,.2f}**, "
               f"total R **{c.r_mult.sum():+.2f}**. Verdicts need n >= {MIN_N}.\n")
    return "".join(out), c


def forecasts(c):
    out = ["## 3. Forecasts vs realized R\n\n"]
    if c is None or c.empty:
        return out[0] + "_no closed trades_\n"
    sign = np.where(c["direction"] == "LONG", 1, -1)
    rows = []
    for col in ("fc_total", "fc_v2"):
        if col not in c.columns:
            continue
        x = pd.to_numeric(c[col], errors="coerce") * sign
        m = x.notna()
        if m.sum() < 3:
            rows.append({"forecast": col, "n": int(m.sum()), "agree%": None, "corr_with_R": None,
                         "avg_R_when_agree": None, "avg_R_when_not": None})
            continue
        xr, r = x[m], c.loc[m, "r_mult"]
        rows.append({"forecast": col, "n": int(m.sum()),
                     "agree%": round(100 * (xr > 0).mean()),
                     "corr_with_R": float(np.corrcoef(xr, r)[0, 1]) if xr.std() > 0 else None,
                     "avg_R_when_agree": r[xr > 0].mean() if (xr > 0).any() else None,
                     "avg_R_when_not": r[xr <= 0].mean() if (xr <= 0).any() else None})
    out.append(_md(pd.DataFrame(rows)))
    out.append("\n`agree` = the forecast pointed the same way as the trade. fc_total drives "
               "decisions; fc_v2 is logged only. Rows before 11-26 have no forecast columns.\n")
    return "".join(out)


def weekly_gate(c):
    out = ["## 4. Meanrevert entries by weekday (weekly-gate fix 11-27)\n\n"]
    if c is None:
        return out[0] + "_no data_\n"
    path = _p("shadow_trades_log.csv")
    s = pd.read_csv(path)
    s["opened"] = pd.to_datetime(s["opened_at"], errors="coerce")
    mr = s[(s["strategy"] == "meanrevert") & (s["opened"] >= SHADOW_START)].copy()
    if mr.empty:
        return out[0] + "_no meanrevert entries_\n"
    mr["period"] = np.where(mr["opened"] >= GATE_FIX, "after fix", "before fix")
    mr["weekday"] = mr["opened"].dt.day_name().str[:3]
    t = mr.pivot_table(index="period", columns="weekday", values="id", aggfunc="count", fill_value=0)
    t = t.reindex(columns=[d for d in ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"] if d in t.columns])
    out.append(_md(t.reset_index()))
    out.append("\nThe old gate opened for long fades on ~2% of Mondays vs ~20% of Sundays "
               "(replay); after the fix early-week entries should no longer be rare.\n")
    return "".join(out)


def overlays():
    rows = []
    for o in OVERLAYS:
        p = _p(f"main_shadowbook_{o}_log.csv")
        n = max(0, sum(1 for _ in open(p, encoding="utf-8", errors="replace")) - 1) if os.path.exists(p) else None
        rows.append({"overlay log": o, "rows": n})
    return "## 5. Per-entry overlay logs (shadow book)\n\n" + _md(pd.DataFrame(rows)) + \
        "\nOne row per shadow entry each; grade them with the matching *_report.py once n is useful.\n"


def alt_strategies():
    out = ["## 6. Alt strategies (67 router, shadow signals, last 30 days)\n\n"]
    try:
        router = importlib.import_module("67_alt_strategy_router")
        rep = importlib.import_module("alt_strategy_report")
        log = pd.read_csv(router.LOG_PATH)
        ts = pd.to_datetime(log["timestamp"], errors="coerce")
        log = log[ts >= pd.Timestamp.now() - pd.Timedelta(days=30)]
        with contextlib.redirect_stdout(io.StringIO()):
            g = rep.grade(log)
        done = g[g.ret_pct.notna()]
        out.append(f"{len(log)} signals, {len(done)} graded, {(g.outcome == 'open').sum()} open, "
                   f"{g.outcome.astype(str).str.startswith('error').sum()} grading errors.\n\n")
        if not done.empty:
            t = done.groupby(["strategy", "signal_type"], dropna=False).ret_pct.agg(
                n="count", mean_pct="mean", total_pct="sum", win=lambda x: (x > 0).mean()).reset_index()
            out.append(_md(t) + "\n% of gross notional, net of fees.\n")
    except Exception as e:
        out.append(f"_could not grade: {e}_\n")
    return "".join(out)


def main(out_dir=None):
    os.chdir(ROOT)
    now = datetime.now()
    parts = [f"# Shadow review — {now:%Y-%m-%d %H:%M} local\n\n",
             f"Period: {SHADOW_START.date()} (paper-equity shadow start) to now. Read-only report; "
             f"nothing was traded or changed.\n\n"]
    for fn in (health,):
        parts.append(fn() + "\n")
    book, closed = shadow_book()
    parts += [book + "\n", forecasts(closed) + "\n", weekly_gate(closed) + "\n", overlays() + "\n",
              alt_strategies() + "\n"]
    lab = os.path.join(os.path.dirname(ROOT), "Crypto.Bots.Lab", "reports", "LATEST.txt")
    if os.path.exists(lab):
        parts.append(f"## 7. Lab\n\nThe lab's own review (29 bots) is at `{open(lab).read().strip()}` "
                     "(written by CryptoBotsLabReview at 10:30 / 18:30).\n")
    out_dir = out_dir or _p("reports")
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"shadow_review_{now:%Y-%m-%d}.md")
    base, k = path[:-3], 2
    while os.path.exists(path):                       # never overwrite an earlier review
        path, k = f"{base}_v{k}.md", k + 1
    with open(path, "w", encoding="utf-8") as f:
        f.write("".join(parts))
    print(f"wrote {path}  ({datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC)")
    return path


if __name__ == "__main__":
    import sys
    main(sys.argv[1] if len(sys.argv) > 1 else None)   # optional output folder (dry runs)
