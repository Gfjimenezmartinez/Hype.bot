"""
Real P&L of the live alt-strategy packages (alt_executor.py), 2026-10-20 --
read-only, public Hyperliquid info API, no orders.

Attribution: alt_executor never shares a coin with the main book (see
owned_coins()), so every fill on a package's coins inside its
[opened_at, closed_at] window belongs to that package. That keeps alt
results out of the main bot's record and out of manual-trade attribution
(the 10/20 review's FIFO lot method would otherwise count alt IOC fills as
"bot"). Perp legs: closedPnl - fees. Spot legs: sell proceeds - buy cost -
fees (spot fills carry no closedPnl). Funding-carry packages also add the
funding received on the perp leg.

Trade ledger (2026-11-13): every completed package (filled and closed;
"never triggered" stop entries are not trades) is appended once to
<profile>_alt_trades_log.csv with its real P&L, the method it traded
(METHODS) and its concrete setup (entry/stop/target/z/beta...).
alt_executor.manage() calls update_ledger() after every pass, so a row
lands on the first pass after a package closes; this report syncs it too.

Usage: python alt_pnl_report.py [--profile main]
"""
import argparse
import csv
import json
import os
import time

import pandas as pd

import alt_executor
import alt_strategy_data as data

SUITE_DIR = os.path.dirname(os.path.abspath(__file__))
WINDOW_PAD_MS = 120_000
# A filled package whose exchange fills don't show up yet is retried each
# pass; after this long it is logged anyway with a note, so it can't stall.
LEDGER_FILL_WAIT_S = 3600

# The rule each live alt method trades, in plain words -- keep in step with
# the strategy modules named in brackets.
METHODS = {
    ("short_squeeze", None): (
        "Crowded-short breakout [68_short_squeeze]: 24h mean funding < 0 and in the top 15% "
        "most-negative of the universe; resting buy-stop at the high of the last 24 closed 1h bars; "
        "SL = box midpoint, TP = 2R, 48h time stop after the fill, entry valid 6h; "
        "0.5% of equity at risk."),
    ("vol_breakout", None): (
        "Volatility-squeeze breakout [65_vol_breakout]: GARCH(1,1) vol forecast <= its 30-day 10th "
        "percentile and price in a compressed daily density zone; buy-stop at the 24h high and "
        "sell-stop at the 24h low (first fill wins); SL = range midpoint, TP = 2R, 48h time stop."),
    ("peer_pairs", "revert"): (
        "Peer-pairs fade [69_peer_pairs]: beta-hedged spread cumsum(rA - beta*rB), beta = OLS on the "
        "trailing 720 1h bars (refit every 24, clipped 0.3-3), z vs its 168-bar mean/std; enter on a "
        "fresh |z| >= 2 betting the gap closes; target z back through 0, stop |z| >= 4, 72h time stop; "
        "8% exchange stop on each leg as a backstop."),
    ("peer_pairs", "follow"): (
        "Peer-pairs follow [69_peer_pairs]: same spread and z as the fade, traded the other way "
        "(betting the divergence keeps going); target |z| >= 4, stop z back through 0, 72h time stop; "
        "8% exchange stop on each leg as a backstop."),
    ("pairs", "kalman_spread"): (
        "Kalman pairs [64_pairs_stat_arb]: Kalman-filtered hedge ratio, Student-t fitted to the 30d "
        "spread level; enter beyond its 10th/90th percentile, target the median, stop beyond the "
        "1st/99th; needs 30d corr >= 0.75 and Engle-Granger p < 0.10; 168h max hold."),
    ("pairs", "relative_move"): (
        "Relative-move fade [64_pairs_stat_arb]: A outran B by >= 2.5% over 24h -> fade it for 5 days, "
        "stop if the gap widens to its stop; needs 30d corr >= 0.75."),
    ("funding_carry", None): (
        "Delta-neutral funding carry [63_funding_carry]: buy spot, short the same size on the perp "
        "while funding is >= 15% APY; exit when 24h funding falls below 5% APY or after 14 days."),
    ("lst_arb", None): (
        "LST discount arb [66_lst_arb]: buy the staked-HYPE token on spot and short HYPE perp when its "
        "ratio is at/below the 30-day 5th-percentile discount to its 7-day median; exit when the "
        "discount closes or after 72h."),
}


def _address(profile):
    cfg = "config.json" if profile == "main" else f"config.{profile}.json"
    with open(os.path.join(SUITE_DIR, cfg)) as f:
        return json.load(f)["account_address"]


def _fills(address, start_ms):
    out, t = [], start_ms
    while True:
        batch = data.info({"type": "userFillsByTime", "user": address, "startTime": t, "aggregateByTime": True})
        out += batch
        if len(batch) < 2000:
            return out
        t = batch[-1]["time"] + 1


def package_pnl(pkg, fills, funding):
    """Pure: realized P&L of one package from the account's fills/funding."""
    t0 = int(pkg["opened_at"] * 1000) - WINDOW_PAD_MS
    t1 = int((pkg.get("closed_at") or time.time()) * 1000) + WINDOW_PAD_MS
    total, fees, fund = 0.0, 0.0, 0.0
    for leg in pkg["legs"]:
        mine = [f for f in fills if f["coin"] == leg["market"] and t0 <= f["time"] <= t1]
        for f in mine:
            fee = float(f.get("fee", 0.0))
            fees += fee
            if leg["kind"] == "perp":
                total += float(f.get("closedPnl", 0.0)) - fee
            else:
                notional = float(f["sz"]) * float(f["px"])
                total += (notional if f["side"] == "A" else -notional) - fee
        if leg["kind"] == "perp" and pkg["strategy"] == "funding_carry":
            fund += sum(float(x["delta"]["usdc"]) for x in funding
                        if x["delta"].get("coin") == leg["market"] and t0 <= x["time"] <= t1)
    return {"pnl": total + fund, "fees": fees, "funding": fund}


# ── trade ledger ────────────────────────────────────────────────────────

LEDGER_COLUMNS = ["package_id", "opened_utc", "filled_utc", "closed_utc", "hours_open", "strategy",
                  "signal_type", "key", "direction", "result", "pnl", "fees", "funding", "close_reason",
                  "method", "setup", "legs", "n_fills", "note"]


def _ledger_path(profile):
    return os.path.join(SUITE_DIR, f"{profile}_alt_trades_log.csv")


def method_for(pkg):
    """Plain-words rule of the method this package traded."""
    s, st = pkg["strategy"], pkg.get("signal_type")
    return METHODS.get((s, st)) or METHODS.get((s, None)) or f"{s} {st or ''}".strip()


def _fmt(x):
    if x is None or (isinstance(x, float) and x != x):
        return "?"
    x = float(x)
    return f"{x:.6g}"


def setup_for(pkg):
    """The concrete numbers this package traded with."""
    s, prm, legs = pkg["strategy"], pkg.get("params") or {}, pkg["legs"]
    if s in alt_executor.BREAKOUT_STRATEGIES:
        side = pkg.get("fill_side")
        leg = next((l for l in legs if side is None or l["is_buy"] == (side == "LONG")), legs[0])
        parts = [f"{side or pkg['direction']} stop entry {_fmt(leg.get('entry_px'))}",
                 f"SL {_fmt(leg.get('sl'))}", f"TP {_fmt(leg.get('tp'))}",
                 f"box {_fmt(prm.get('box_lo'))}-{_fmt(prm.get('box_hi'))}"
                 + (f" ({prm['box_width_pct']:.1f}% wide)" if prm.get("box_width_pct") is not None else "")]
        if prm.get("crowd_pctile") is not None:
            parts.append(f"{prm.get('crowding_source', 'funding')} crowding pctile {prm['crowd_pctile']:.2f}")
        parts.append(f"time stop {prm.get('hold_h', 48)}h")
        return "; ".join(parts)
    if s == "peer_pairs":
        return (f"{pkg['direction']} entry z {_fmt(prm.get('z'))}, beta {_fmt(prm.get('beta'))}, "
                f"spread sd {_fmt(prm.get('spread_sd'))}, stop distance {_fmt(prm.get('stop_dist'))}, "
                f"time stop {prm.get('hold_h', 72)}h")
    keys = [k for k in ("entry", "sl", "tp", "beta", "fair_ratio", "discount_pct", "apy") if k in prm]
    return ", ".join(f"{k} {_fmt(prm[k])}" for k in keys) or ""


def _legs_text(pkg):
    exits = pkg.get("exit_px") or {}
    out = []
    for leg in pkg["legs"]:
        txt = (f"{'BUY' if leg['is_buy'] else 'SELL'} {leg.get('size', '?')} {leg['market']}"
               f" @ {_fmt(leg.get('entry_px'))}")
        if exits.get(leg["market"]) is not None:
            txt += f" -> {_fmt(exits[leg['market']])}"
        out.append(txt)
    return " | ".join(out)


def _n_fills(pkg, fills):
    t0 = int(pkg["opened_at"] * 1000) - WINDOW_PAD_MS
    t1 = int((pkg.get("closed_at") or time.time()) * 1000) + WINDOW_PAD_MS
    markets = {leg["market"] for leg in pkg["legs"]}
    return sum(1 for f in fills if f["coin"] in markets and t0 <= f["time"] <= t1)


def _utc(ts):
    return pd.Timestamp(ts, unit="s").strftime("%Y-%m-%d %H:%M:%S") if ts else ""


def ledger_row(pkg, pnl, n_fills, note=""):
    closed = pkg.get("closed_at")
    return {
        "package_id": pkg["id"], "opened_utc": _utc(pkg["opened_at"]), "filled_utc": _utc(pkg.get("filled_at")),
        "closed_utc": _utc(closed),
        "hours_open": round((closed - pkg["opened_at"]) / 3600, 2) if closed else "",
        "strategy": pkg["strategy"], "signal_type": pkg.get("signal_type") or "", "key": pkg["key"],
        "direction": pkg.get("fill_side") or pkg["direction"],
        "result": "WIN" if pnl["pnl"] > 0 else "LOSS",
        "pnl": round(pnl["pnl"], 4), "fees": round(pnl["fees"], 4), "funding": round(pnl["funding"], 4),
        "close_reason": pkg.get("close_reason", ""), "method": method_for(pkg), "setup": setup_for(pkg),
        "legs": _legs_text(pkg), "n_fills": n_fills, "note": note,
    }


def _logged_ids(path):
    try:
        with open(path, newline="", encoding="utf-8") as f:
            return {r["package_id"] for r in csv.DictReader(f)}
    except FileNotFoundError:
        return set()


def update_ledger(profile="main", fills=None, funding=None, now=None):
    """Append every newly completed package to the trade ledger, once.
    Cheap when nothing is new (no network). Returns the rows written."""
    now = time.time() if now is None else now
    path = _ledger_path(profile)
    done = _logged_ids(path)
    pending = [p for p in alt_executor.load_state(profile)["packages"]
               if p.get("status") == "CLOSED" and p.get("close_reason") != "never triggered"
               and p.get("id") not in done]
    if not pending:
        return []
    if fills is None or funding is None:
        address = _address(profile)
        start = int(min(p["opened_at"] for p in pending) * 1000) - WINDOW_PAD_MS
        fills = _fills(address, start)
        funding = data.info({"type": "userFunding", "user": address, "startTime": start})
    rows = []
    for p in pending:
        n = _n_fills(p, fills)
        note = ""
        if n == 0:
            if now - (p.get("closed_at") or now) < LEDGER_FILL_WAIT_S:
                continue                  # fills not visible yet -- next pass
            note = "no exchange fills found in the package window"
        rows.append(ledger_row(p, package_pnl(p, fills, funding), n, note))
    if rows:
        new_file = not os.path.exists(path)
        with open(path, "a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=LEDGER_COLUMNS)
            if new_file:
                w.writeheader()
            w.writerows(rows)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", default="main")
    args = ap.parse_args()
    pkgs = alt_executor.load_state(args.profile)["packages"]
    if not pkgs:
        print("No alt packages opened yet.")
        return
    address = _address(args.profile)
    start = int(min(p["opened_at"] for p in pkgs) * 1000) - WINDOW_PAD_MS
    fills = _fills(address, start)
    funding = data.info({"type": "userFunding", "user": address, "startTime": start})
    new_rows = update_ledger(args.profile, fills, funding)
    rows = []
    for p in pkgs:
        r = package_pnl(p, fills, funding)
        rows.append({"opened": pd.Timestamp(p["opened_at"], unit="s").strftime("%m-%d %H:%M"),
                     "strategy": p["strategy"], "type": p.get("signal_type") or "", "key": p["key"],
                     "direction": p["direction"], "status": p["status"],
                     "close_reason": p.get("close_reason", ""), **{k: round(v, 2) for k, v in r.items()}})
    df = pd.DataFrame(rows)
    pd.set_option("display.width", 220)
    print(df.to_string(index=False))
    closed = df[df.status == "CLOSED"]
    if not closed.empty:
        print("\nClosed packages by strategy (real $, net of fees, incl. funding):")
        print(closed.groupby(["strategy", "type"]).pnl.agg(n="count", total="sum", mean="mean",
                                                           win=lambda s: (s > 0).mean()).round(2).to_string())
    still = df[df.status != "CLOSED"]
    if not still.empty:
        print(f"\n{len(still)} package(s) still open/armed -- their P&L so far is realized fills only.")

    print("\nMethods used (setup per trade in the ledger):")
    seen = []
    for p in pkgs:
        k = (p["strategy"], p.get("signal_type"))
        if k not in seen:
            seen.append(k)
            n = sum(1 for q in pkgs if (q["strategy"], q.get("signal_type")) == k)
            print(f"  - {' / '.join(x for x in k if x)} ({n} package(s)): {method_for(p)}")
    print(f"\nTrade ledger: {_ledger_path(args.profile)}"
          + (f" ({len(new_rows)} new row(s) added)" if new_rows else " (up to date)"))


if __name__ == "__main__":
    main()
