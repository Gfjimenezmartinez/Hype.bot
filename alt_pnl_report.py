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

Trade ledger (2026-11-13): EVERY completed trade -- main book (meanrevert /
momentum, live_orders_log.csv since data_epochs.CLEAN_DATA_START) and alt
book (filled-and-closed packages; "never triggered" stop entries are not
trades) -- is appended once to <profile>_trades_log.csv: entry / exit /
stop / targets, which one closed it, net P&L, R multiple, the method's rule
in plain words (MAIN_METHODS / METHODS) and the trade's own setup numbers.
alt_executor.manage() calls update_ledger() after every pass, so a row
lands on the first pass after a trade closes; this report syncs it too.

Usage: python alt_pnl_report.py [--profile main]
"""
import argparse
import csv
import json
import os
import re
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


def closed_package_summary(profile="main"):
    """Return exchange-fill P&L totals for completed alt packages only."""
    packages = [p for p in alt_executor.load_state(profile)["packages"]
                if p.get("status") == "CLOSED" and p.get("close_reason") != "never triggered"]
    if not packages:
        return {"n_trades": 0, "n_wins": 0, "total_pnl": 0.0, "fees": 0.0, "funding": 0.0}

    address = _address(profile)
    start = int(min(p["opened_at"] for p in packages) * 1000) - WINDOW_PAD_MS
    fills = _fills(address, start)
    funding = data.info({"type": "userFunding", "user": address, "startTime": start})
    results = [package_pnl(p, fills, funding) for p in packages]
    pnls = [r["pnl"] for r in results]
    return {
        "n_trades": len(pnls),
        "n_wins": sum(pnl > 0 for pnl in pnls),
        "total_pnl": sum(pnls),
        "fees": sum(r["fees"] for r in results),
        "funding": sum(r["funding"] for r in results),
    }


# ── trade ledger: every completed trade, main book + alt book ───────────

# Main-book methods (30_live_executor + its signal modules), same idea as
# METHODS above. Keyed (strategy, signal_type); signal_type None = default.
MAIN_METHODS = {
    ("meanrevert", None): (
        "Regime planner [17_trade_planner.generate_plan], daily bars. Mean-reverting regime: LONG when "
        "the last return is below the fitted 10th percentile of the last 60 returns (SHORT above the "
        "90th) and the trend doesn't point the other way; otherwise LONG/SHORT when the Kalman+MRAC "
        "forecast is beyond +/-0.5% with a trend that doesn't oppose it. Trending regime: follow the "
        "trend when the forecast agrees. ML, Bayes, controller, macro, order-book and LLM checks only "
        "scale conviction and size, never flip the side. SL1 = 1.5x daily vol from entry (vetoed past "
        "10%); TP1 = (1.5 + 1.5 x conviction) x vol, TP2 = (3 + 3 x conviction) x vol capped by the 60d "
        "q90/q95; half the size exits at each TP. Tranche 2 adds at the quantile q10/q90 level "
        "(fallback: halfway to SL1) with the total dollar risk unchanged. Profit ratchet: after a 2.5% "
        "favorable move the stop trails to lock 80% of the peak gain. Stale-thesis exit after 4 days "
        "still underwater; force-closes on adverse news or short-squeeze risk."),
    ("momentum", "daily_breakout"): (
        "Daily breakout [majors_breakout.scan_daily_breakout]: the latest daily return is >= 2.5 sigma "
        "against the coin's own last 120 daily returns, with volume z >= 1; a long also needs the day "
        "to close in the top 30% of its range and within 5% of its high, and price must still hold at "
        "least half the move. Trend, RSI-chase and macro vetoes apply. Stop capped at 5%. Exits: two "
        "halves at the 60th/85th percentile of the coin's best move over the next 8h (15m bars, "
        "ignored if under 0.5R, fallback 1R/2R); stop to breakeven once TP1 fills."),
    ("momentum", "major_breakout"): (
        "BTC/ETH breakout [majors_breakout.scan_majors_breakout]: the last ~2h (8 x 15m) return is "
        ">= 2.5 sigma against its own last 200 such returns, with volume z >= 1, seen on 2 scans in a "
        "row. Same vetoes, 5% stop cap, q60/q85 TP halves and stop-to-breakeven after TP1 as the daily "
        "breakout."),
    ("momentum", "ma_cross"): (
        "MA cross [ma_cross_screener]: a fresh SMA10/SMA30 cross on daily bars, traded in the cross "
        "direction. Stop = 1.5 x 20-day vol clipped to 1-5%. Exits: q60/q85 TP halves, stop to "
        "breakeven once TP1 fills."),
    ("momentum", "structure_fade"): (
        "Structure fade [30_live_executor momentum scan]: price within 2.5% of a repeatedly tested daily "
        "support with day RSI <= 40 (LONG), or of daily resistance with RSI >= 60 (SHORT), the trend not "
        "against it and the weekly level confirming. Stop 0.5% beyond the level, target capped at the "
        "opposite level; q60/q85 TP halves, stop to breakeven once TP1 fills."),
    ("momentum", "cascade_continuation"): (
        "ETH cascade continuation [majors_breakout.scan_eth_cascade_continuation]: the last closed 1h "
        "bar's return is >= 3 sigma against the prior 30 hours -> follow its direction. Exit is a 1-hour "
        "time stop; the 3% stop and 0.8% target are only a safety bracket."),
    ("momentum", None): (
        "Momentum screener [27_momentum_screener]: EXPLOSIVE (long) / EXHAUSTION (short) score above the "
        "floor on both the 4h and 15m profiles, trend not opposing. q60/q85 TP halves, stop to "
        "breakeven once TP1 fills."),
}

LEDGER_COLUMNS = ["trade_id", "book", "opened_utc", "closed_utc", "hours_open", "strategy", "signal_type",
                  "key", "direction", "entry_px", "exit_px", "stop_px", "final_stop_px", "tp1_px", "tp2_px", "size",
                  "exit_type", "close_detail", "result", "pnl", "fees", "funding", "risk_usd", "r_multiple",
                  "method", "setup", "legs", "note"]
PRICE_MATCH_TOL = 0.0025     # exit within 0.25% of entry price of a level = that level fired


def _ledger_path(profile):
    return os.path.join(SUITE_DIR, f"{profile}_trades_log.csv")


def _orders_log_path(profile):
    return os.path.join(SUITE_DIR, "live_orders_log.csv" if profile == "main" else f"{profile}_orders_log.csv")


def method_for(pkg):
    """Plain-words rule of the method an alt package traded."""
    s, st = pkg["strategy"], pkg.get("signal_type")
    return METHODS.get((s, st)) or METHODS.get((s, None)) or f"{s} {st or ''}".strip()


def main_method_for(strategy, signal_type):
    st = signal_type if isinstance(signal_type, str) and signal_type else None
    return (MAIN_METHODS.get((strategy, st)) or MAIN_METHODS.get((strategy, None))
            or f"{strategy} {st or ''}".strip())


def _num(x):
    try:
        v = float(x)
        return None if v != v else v
    except (TypeError, ValueError):
        return None


def _fmt(x):
    v = _num(x)
    return "?" if v is None else f"{v:.6g}"


def _utc(ts):
    return pd.Timestamp(ts, unit="s").strftime("%Y-%m-%d %H:%M:%S") if ts else ""


def _near(a, b, ref):
    return a is not None and b is not None and ref and abs(a - b) / ref <= PRICE_MATCH_TOL


def _hit_stop(direction, exit_px, stop, ref):
    """Exit at or beyond the stop (stop fills slip past the level)."""
    if exit_px is None or stop is None:
        return False
    if direction in ("LONG", "BUY"):
        return exit_px <= stop + PRICE_MATCH_TOL * ref
    return exit_px >= stop - PRICE_MATCH_TOL * ref


def classify_exit(direction, entry, exit_px, stop, tp1, tp2, pnl):
    """Which level closed the trade, judged from the actual exit price."""
    if exit_px is None or entry is None:
        return "unknown (no exit price)"
    if tp2 is not None and tp2 != tp1 and _near(exit_px, tp2, entry):
        return "take profit 2"
    if _near(exit_px, tp1, entry):
        return "take profit 1"
    if _hit_stop(direction, exit_px, stop, entry):
        return "stop loss"
    if _near(exit_px, entry, entry):
        return "breakeven stop"
    return "trailing / moved stop (in profit)" if pnl > 0 else "exit before stop or target"


# -- alt book rows --

def _setup_alt(pkg):
    s, prm, legs = pkg["strategy"], pkg.get("params") or {}, pkg["legs"]
    if s in alt_executor.BREAKOUT_STRATEGIES:
        parts = [f"box {_fmt(prm.get('box_lo'))}-{_fmt(prm.get('box_hi'))}"
                 + (f" ({prm['box_width_pct']:.1f}% wide)" if prm.get("box_width_pct") is not None else "")]
        if prm.get("crowd_pctile") is not None:
            parts.append(f"{prm.get('crowding_source', 'funding')} crowding pctile {prm['crowd_pctile']:.2f}")
        parts.append(f"time stop {prm.get('hold_h', 48)}h")
        return "; ".join(parts)
    if s == "peer_pairs":
        return (f"entry z {_fmt(prm.get('z'))}, beta {_fmt(prm.get('beta'))}, spread sd "
                f"{_fmt(prm.get('spread_sd'))}, stop distance {_fmt(prm.get('stop_dist'))}, "
                f"time stop {prm.get('hold_h', 72)}h")
    keys = [k for k in ("entry", "sl", "tp", "beta", "fair_ratio", "discount_pct", "apy") if k in prm]
    return ", ".join(f"{k} {_fmt(prm[k])}" for k in keys)


def _window_fills(pkg, fills, market):
    t0 = int(pkg["opened_at"] * 1000) - WINDOW_PAD_MS
    t1 = int((pkg.get("closed_at") or time.time()) * 1000) + WINDOW_PAD_MS
    return [f for f in fills if f["coin"] == market and t0 <= f["time"] <= t1]


def _vwap(fs):
    sz = sum(float(f["sz"]) for f in fs if f.get("sz"))
    return sum(float(f["sz"]) * float(f["px"]) for f in fs if f.get("sz")) / sz if sz else None


def _closing_px(pkg, fills, leg):
    """Average price of this leg's closing fills; falls back to the mid the
    executor recorded at close."""
    fs = [f for f in _window_fills(pkg, fills, leg["market"]) if str(f.get("dir", "")).startswith("Close")]
    if not fs:
        opening_side = "B" if leg["is_buy"] else "A"
        fs = [f for f in _window_fills(pkg, fills, leg["market"]) if f.get("side") and f["side"] != opening_side]
    return _vwap(fs) or _num((pkg.get("exit_px") or {}).get(leg["market"]))


def alt_ledger_row(pkg, fills, funding, note=""):
    r = package_pnl(pkg, fills, funding)
    legs, prm = pkg["legs"], pkg.get("params") or {}
    closed = pkg.get("closed_at")
    row = {"trade_id": f"alt:{pkg['id']}", "book": "alt", "opened_utc": _utc(pkg.get("filled_at") or pkg["opened_at"]),
           "closed_utc": _utc(closed), "strategy": pkg["strategy"], "signal_type": pkg.get("signal_type") or "",
           "key": pkg["key"], "direction": pkg.get("fill_side") or pkg["direction"],
           "close_detail": pkg.get("close_reason", ""), "result": "WIN" if r["pnl"] > 0 else "LOSS",
           "pnl": round(r["pnl"], 4), "fees": round(r["fees"], 4), "funding": round(r["funding"], 4),
           "method": method_for(pkg), "setup": _setup_alt(pkg), "note": note}
    start = pkg.get("filled_at") or pkg["opened_at"]
    row["hours_open"] = round((closed - start) / 3600, 2) if closed else ""
    exits = {leg["market"]: _closing_px(pkg, fills, leg) for leg in legs}
    row["legs"] = " | ".join(f"{'BUY' if l['is_buy'] else 'SELL'} {l.get('size', '?')} {l['market']} @ "
                             f"{_fmt(l.get('entry_px'))} -> {_fmt(exits[l['market']])}" for l in legs)
    if pkg["strategy"] in alt_executor.BREAKOUT_STRATEGIES:
        side = pkg.get("fill_side")
        leg = next((l for l in legs if side is None or l["is_buy"] == (side == "LONG")), legs[0])
        entry, exit_px, stop, tp = (_num(leg.get("entry_px")), exits[leg["market"]],
                                    _num(leg.get("sl")), _num(leg.get("tp")))
        risk = abs(entry - stop) * float(leg["size"]) if entry and stop else None
        exit_type = classify_exit(row["direction"], entry, exit_px, stop, tp, tp, r["pnl"])
        if "time stop" in row["close_detail"]:
            exit_type = "time stop"
        row.update(entry_px=entry, exit_px=exit_px, stop_px=stop, final_stop_px="", tp1_px=tp, tp2_px="",
                   size=leg["size"],
                   exit_type=exit_type, risk_usd=round(risk, 4) if risk else "")
    else:
        a = legs[0]
        risk = (prm.get("stop_dist") or 0) * float(a.get("size") or 0) * float(a.get("entry_px") or 0) or None
        reason = row["close_detail"]
        exit_type = ("stop loss" if "stop" in reason and "time stop" not in reason else
                     "time stop" if "time stop" in reason or "max hold" in reason else
                     "take profit" if "target" in reason else reason or "unknown")
        row.update(entry_px="", exit_px="", stop_px="", final_stop_px="", tp1_px="", tp2_px="", size="",
                   exit_type=exit_type, risk_usd=round(risk, 4) if risk else "")
    row["r_multiple"] = round(r["pnl"] / row["risk_usd"], 2) if row["risk_usd"] else ""
    return row


# -- main book rows --

def _main_trade_id(row):
    return f"main:{row['timestamp']}:{row['ticker']}"


def _entry_stops_path(profile):
    name = "shadow_quantile_tranche_log.csv" if profile == "main" else f"{profile}_shadow_quantile_tranche_log.csv"
    return os.path.join(SUITE_DIR, name)


def _load_entry_stops(profile):
    """The order log's sl1 is overwritten when the bot moves a stop (profit
    ratchet, breakeven after TP1, tranche-2 final stop). The quantile-tranche
    shadow log records sl1 at entry for every meanrevert/momentum entry, so
    it is where the ORIGINAL stop -- the trade's real risk -- comes from."""
    try:
        return pd.read_csv(_entry_stops_path(profile), usecols=["timestamp", "ticker", "direction", "entry", "sl1"])
    except Exception:
        return None


def _entry_stop(stops, row):
    if stops is None or stops.empty:
        return None
    entry = _num(row.get("entry_price"))
    if not entry:
        return None
    m = stops[(stops["ticker"] == row["ticker"]) & (stops["direction"] == row.get("direction"))
              & ((stops["entry"] - entry).abs() / entry < 0.002)]
    if m.empty:
        return None
    dt = (pd.to_datetime(m["timestamp"]) - pd.Timestamp(row["timestamp"])).abs()
    m = m[dt < pd.Timedelta("10min")]
    return _num(m.iloc[(pd.to_datetime(m["timestamp"]) - pd.Timestamp(row["timestamp"])).abs().argmin()]["sl1"]) \
        if not m.empty else None


def _on_loss_side(direction, entry, stop):
    return stop < entry if direction == "LONG" else stop > entry


def main_ledger_row(row, note="", entry_stop=None):
    direction = row.get("direction")
    entry, exit_px = _num(row.get("entry_price")), _num(row.get("exit_price"))
    final_stop, tp1, tp2 = _num(row.get("sl1")), _num(row.get("tp1")), _num(row.get("tp2"))
    size = _num(row.get("size"))
    gross, fees = _num(row.get("realized_pnl")) or 0.0, _num(row.get("fees_paid")) or 0.0
    pnl = gross - fees
    detail = str(row.get("detail") or "")
    tranche2 = row.get("tranche2_status") if isinstance(row.get("tranche2_status"), str) else ""
    avg = re.search(r"avg entry ([0-9.eE+-]+)", detail) if tranche2 == "FILLED" else None
    eff_entry = float(avg.group(1)) if avg else entry

    # Original (entry-time) stop: shadow log, else the logged sl1 while it is
    # still on the loss side of entry (i.e. never moved).
    orig_stop = entry_stop
    if orig_stop is None and entry and final_stop and _on_loss_side(direction, entry, final_stop):
        orig_stop = final_stop
    moved = (final_stop is not None and orig_stop is not None and entry
             and abs(final_stop - orig_stop) / entry > 1e-6)
    stop_now_safe = final_stop is not None and eff_entry and not _on_loss_side(direction, eff_entry, final_stop)

    if detail.startswith("force-closed:"):
        exit_type = "force-close: " + detail.split(":", 2)[1].strip()
    elif "time-stop" in detail or "time stop" in detail:
        exit_type = "time stop"
    elif "TP1 filled" in detail:
        exit_type = ("TP1, then rest stopped at breakeven"
                     if _hit_stop(direction, exit_px, final_stop, entry or 1.0) else "TP1, then rest closed in profit")
    elif "tranche-1 TP hit" in detail:
        exit_type = "take profit (tranche 1)"
    elif _hit_stop(direction, exit_px, final_stop, entry or 1.0) and ("profit ratchet" in detail or stop_now_safe):
        # entry_price is the planned price; the fill can be better, so a ratchet
        # stop can sit just under the logged entry and still lock a profit.
        exit_type = "ratcheted stop (profit locked)"
    else:
        exit_type = classify_exit(direction, eff_entry, exit_px, final_stop, tp1, tp2, pnl)
        if exit_type == "stop loss" and tranche2 == "FILLED":
            exit_type = "stop loss (after tranche 2 add)"
        elif exit_type == "stop loss" and moved:
            exit_type = "moved stop"

    risk = abs(entry - orig_stop) * size if entry and orig_stop and size else None
    t0 = pd.Timestamp(row["timestamp"])
    t1 = pd.Timestamp(row["exit_time"]) if isinstance(row.get("exit_time"), str) and row["exit_time"] else None
    st = row.get("signal_type") if isinstance(row.get("signal_type"), str) else ""
    setup = [f"regime {row.get('regime')}" if isinstance(row.get("regime"), str) else "",
             f"conviction {_fmt(row.get('lt_conv_final') if _num(row.get('lt_conv_final')) is not None else row.get('conviction'))}",
             f"forecast {row.get('fc_source')} {_fmt(row.get('fc_total'))}" if isinstance(row.get("fc_source"), str) else "",
             f"quantile signal {row.get('quantile_signal')}" if isinstance(row.get("quantile_signal"), str) else "",
             f"tranche 2 {tranche2} @ {_fmt(row.get('tranche2_trigger_px'))}" if tranche2 else "",
             f"avg entry after tranche 2 {_fmt(eff_entry)}" if avg else "",
             f"structure level {_fmt(row.get('structure_level'))}" if _num(row.get("structure_level")) else "",
             f"MFE {_fmt(row.get('mfe_pct'))}% / MAE {_fmt(row.get('mae_pct'))}%" if _num(row.get("mfe_pct")) is not None else ""]
    if risk is None:
        note = "; ".join(x for x in (note, "original stop unknown, no R multiple") if x)
    return {"trade_id": _main_trade_id(row), "book": "main", "opened_utc": t0.strftime("%Y-%m-%d %H:%M:%S"),
            "closed_utc": t1.strftime("%Y-%m-%d %H:%M:%S") if t1 is not None else "",
            "hours_open": round((t1 - t0).total_seconds() / 3600, 2) if t1 is not None else "",
            "strategy": row.get("strategy"), "signal_type": st, "key": row["ticker"],
            "direction": direction, "entry_px": entry, "exit_px": exit_px, "stop_px": orig_stop,
            "final_stop_px": final_stop if moved else "", "tp1_px": tp1, "tp2_px": tp2, "size": size,
            "exit_type": exit_type, "close_detail": detail,
            "result": "WIN" if pnl > 0 else "LOSS", "pnl": round(pnl, 4), "fees": round(fees, 4), "funding": "",
            "risk_usd": round(risk, 4) if risk else "", "r_multiple": round(pnl / risk, 2) if risk else "",
            "method": main_method_for(row.get("strategy"), st), "setup": "; ".join(x for x in setup if x),
            "legs": "", "note": note}


def _main_book_rows(profile, done, now):
    """Closed main-book trades since the clean epoch not yet in the ledger.
    Waits for fees_paid (backfilled by the executor) up to LEDGER_FILL_WAIT_S."""
    from data_epochs import CLEAN_DATA_START
    path = _orders_log_path(profile)
    if not os.path.exists(path):
        return []
    df = pd.read_csv(path, low_memory=False)
    df = df[(df["timestamp"] >= CLEAN_DATA_START) & (df["closed"].astype(str) == "True")
            & pd.to_numeric(df["realized_pnl"], errors="coerce").notna()]
    out, stops = [], None
    for _, r in df.iterrows():
        r = r.to_dict()
        if _main_trade_id(r) in done:
            continue
        note = ""
        if _num(r.get("fees_paid")) is None:
            closed = pd.Timestamp(r["exit_time"]).timestamp() if isinstance(r.get("exit_time"), str) else now
            if now - closed < LEDGER_FILL_WAIT_S:
                continue                      # fees not backfilled yet -- next pass
            note = "fees not recorded; P&L is gross"
        if stops is None:
            stops = _load_entry_stops(profile)
        out.append(main_ledger_row(r, note, _entry_stop(stops, r)))
    return out


def _logged_ids(path):
    try:
        with open(path, newline="", encoding="utf-8") as f:
            return {r["trade_id"] for r in csv.DictReader(f)}
    except FileNotFoundError:
        return set()


def update_ledger(profile="main", fills=None, funding=None, now=None):
    """Append every newly completed trade (main book since the clean epoch,
    plus filled-and-closed alt packages) to <profile>_trades_log.csv, once.
    No network unless an alt package is waiting to be logged. The file is
    kept grouped by asset (most-traded first). Returns the new rows, oldest
    close first."""
    now = time.time() if now is None else now
    path = _ledger_path(profile)
    done = _logged_ids(path)
    rows = _main_book_rows(profile, done, now)
    pending = [p for p in alt_executor.load_state(profile)["packages"]
               if p.get("status") == "CLOSED" and p.get("close_reason") != "never triggered"
               and f"alt:{p.get('id')}" not in done]
    if pending:
        if fills is None or funding is None:
            address = _address(profile)
            start = int(min(p["opened_at"] for p in pending) * 1000) - WINDOW_PAD_MS
            fills = _fills(address, start)
            funding = data.info({"type": "userFunding", "user": address, "startTime": start})
        for p in pending:
            n = sum(len(_window_fills(p, fills, leg["market"])) for leg in p["legs"])
            note = ""
            if n == 0:
                if now - (p.get("closed_at") or now) < LEDGER_FILL_WAIT_S:
                    continue                  # fills not visible yet -- next pass
                note = "no exchange fills found in the package window"
            rows.append(alt_ledger_row(p, fills, funding, note))
    if rows:
        rows.sort(key=lambda r: r["closed_utc"])
        _write_grouped(path, _read_rows(path) + rows)
    return rows


def _read_rows(path):
    try:
        with open(path, newline="", encoding="utf-8") as f:
            return list(csv.DictReader(f))
    except FileNotFoundError:
        return []


def _write_grouped(path, rows):
    """Rewrite the whole ledger grouped by asset -- most-traded asset first,
    each asset's trades oldest close first -- atomically (tmp + replace)."""
    counts = {}
    for r in rows:
        counts[r["key"]] = counts.get(r["key"], 0) + 1
    rows = sorted(rows, key=lambda r: (-counts[r["key"]], str(r["key"]).upper(), str(r["closed_utc"])))
    with open(path + ".tmp", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=LEDGER_COLUMNS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    os.replace(path + ".tmp", path)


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
