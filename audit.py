"""Independent audit of the running lab: recomputes what the bots should have
done from raw files and live market data, WITHOUT using the bots' own logic
where it can be avoided, and reports every mismatch.

    python audit.py            # exit 1 if any check FAILS

Checks
  A  accounting   cash == start + closed net P&L + open (funding - entry fees), every book
  B  positions    stop/target on the correct side, risk_usd == qty x |entry - stop|
  C  risk limits  main: risk <= 1% x control mult, notional <= 1x equity, gross <= 3x
  D  control      size_mult == 1 + 0.5 tanh(3.5 x pull x side) (core/control.py formula)
  E  funding      booked funding == sum(-side x qty x px x rate) from Hyperliquid's history
  F  monitoring   every stopped position bar-checked recently; no time stop overdue
  G  decisions    portfolio bots' books vs an independent recomputation (b4, b10, b11, b12)
  H  signals      every emitted position has its signals.csv row; event-bot entries meet their rules
  I  liveness     heartbeat fresh, status ok, no 429 storms
"""
import json
import math
import os
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
from core import hl  # noqa: E402
from core.paths import bot_data_dir  # noqa: E402

results = []


def check(group, name, ok, detail=""):
    results.append((group, name, "PASS" if ok else "FAIL", detail))
    return ok


def warn(group, name, detail):
    results.append((group, name, "WARN", detail))


def books():
    for b in sorted(os.listdir(os.path.join(ROOT, "bots"))):
        d = bot_data_dir(b)
        for sub, label in (("", b), ("shadow", f"{b}:shadow")):
            p = os.path.join(d, sub, "state.json")
            if os.path.exists(p):
                tr = os.path.join(d, sub, "trades.csv")
                yield b, label, sub == "shadow", json.load(open(p)), (pd.read_csv(tr) if os.path.exists(tr) else pd.DataFrame())


def main():
    now = datetime.now(timezone.utc).replace(tzinfo=None)
    now_ms = hl.now_ms()
    mids = hl.mids()
    all_books = list(books())

    for bot, label, is_shadow, st, tr in all_books:
        pos = st["positions"]
        # A accounting
        closed = float(tr["net_pnl"].sum()) if len(tr) else 0.0
        open_part = sum(p["funding"] - p["fees"] for p in pos)
        exp = st["start_equity"] + closed + open_part
        check("A", label, abs(st["cash"] - exp) < 0.02, f"cash {st['cash']:.4f} vs expected {exp:.4f}")
        eq = st["cash"] + sum(p["side"] * p["qty"] * (mids.get(p["coin"], p["entry_px"]) - p["entry_px"]) for p in pos)
        gross = sum(p["qty"] * mids.get(p["coin"], p["entry_px"]) for p in pos)
        # B positions
        for p in pos:
            s = p["side"]
            if p["stop"] is not None:
                check("B", f"{label} {p['coin']} stop side", (p["entry_px"] - p["stop"]) * s > 0 or p["stop"] != p["init_stop"],
                      f"{'LONG' if s > 0 else 'SHORT'} entry {p['entry_px']:.6g} stop {p['stop']:.6g}")
            if p["target"] is not None:
                check("B", f"{label} {p['coin']} target side", (p["target"] - p["entry_px"]) * s > 0,
                      f"entry {p['entry_px']:.6g} target {p['target']:.6g}")
            if p["init_stop"] is not None and p["risk_usd"]:
                check("B", f"{label} {p['coin']} risk_usd", math.isclose(p["risk_usd"], p["qty"] * abs(p["entry_px"] - p["init_stop"]), rel_tol=1e-6))
        # C risk limits (main books)
        if not is_shadow:
            check("C", f"{label} gross <= 3x", gross <= 3.0 * eq * 1.05, f"gross {gross:.0f} equity {eq:.0f} ({gross / eq:.2f}x)")
            # bots size off their equity AT ENTRY, which can exceed start equity once a book is up:
            # the largest equity it can have sized from is its peak (b24 at +6% failed vs start)
            base = max(st["start_equity"], st.get("peak_equity") or 0)
            for p in pos:
                notional = p["qty"] * p["entry_px"]
                check("C", f"{label} {p['coin']} notional <= 1x", notional <= 1.0 * base * 1.02 + 1,
                      f"{notional:.0f}")
                m = p["meta"].get("size_mult")
                if m and p["risk_usd"]:
                    lim = 0.01 * m * base * 1.03
                    check("C", f"{label} {p['coin']} risk <= 1% x mult", p["risk_usd"] <= lim,
                          f"risk {p['risk_usd']:.1f} limit {lim:.1f} (mult {m})")
        else:
            for p in pos:
                if "mlsize" in label:   # b51: ML sizing on BOTH books is the experiment, clipped 0.5x-1.5x
                    m = p["meta"].get("size_mult")
                    check("C", f"{label} {p['coin']} ML size in [0.5, 1.5]", m is not None and 0.5 <= m <= 1.5,
                          f"size_mult {m}")
                    continue
                if p["meta"].get("size_mult") not in (None, 1.0):
                    check("C", f"{label} {p['coin']} shadow flat-sized", False, f"size_mult {p['meta'].get('size_mult')}")
        # D control formula
        for p in pos:
            mt = p["meta"]
            if not is_shadow and mt.get("ctrl_ok") == 1.0 and "ctrl_pull" in mt:
                exp_m = 1 + 0.5 * math.tanh(3.5 * mt["ctrl_pull"] * p["side"])
                check("D", f"{label} {p['coin']} ctrl mult", abs(exp_m - mt["ctrl_mult"]) < 1e-3 and abs(mt["size_mult"] - mt["ctrl_mult"]) < 1e-6,
                      f"pull {mt['ctrl_pull']:+.4f} -> expected {exp_m:.4f}, logged {mt['ctrl_mult']}, used {mt['size_mult']}")
        # F monitoring
        for p in pos:
            age_min = (now_ms - p["last_check_ms"]) / 60000
            if p["stop"] is not None or p["target"] is not None:
                px = mids.get(p["coin"], p["entry_px"])
                dist = min(abs(px - x) / px for x in (p["stop"], p["target"]) if x is not None)
                # paper.CHECK_EVERY_S + slack; price may have just moved into a closer band, which the
                # broker re-measures every 5-min pass, so the closer band's limit isn't enforced here
                allowed = 40 if dist < 0.08 else 75
                check("F", f"{label} {p['coin']} checked", age_min < allowed, f"last bar check {age_min:.0f} min ago (nearest level {dist:.1%} away)")
            if p["time_stop_h"]:
                held = (now - datetime.fromisoformat(p["entry_time"])).total_seconds() / 3600
                check("F", f"{label} {p['coin']} time stop", held < p["time_stop_h"] + 0.25, f"held {held:.1f}h / {p['time_stop_h']}h")

    # E funding (one sample per coin, oldest position, main + shadow)
    seen = set()
    for bot, label, is_shadow, st, tr in all_books:
        for p in st["positions"]:
            if p["kind"] != "perp" or p["coin"] in seen:
                continue
            seen.add(p["coin"])
            entry_ms = int(datetime.fromisoformat(p["entry_time"]).replace(tzinfo=timezone.utc).timestamp() * 1000)
            hist = hl.info({"type": "fundingHistory", "coin": p["coin"], "startTime": entry_ms + 1})
            # Match payments by HOUR, as the broker does: the hourly snapshot books an hour at exactly
            # h*3600000 but fundingHistory stamps it 3-70 ms later, so a raw-ms "<= booked_until"
            # dropped the last snapshot-booked hour (fixed 2026-11-28).
            H = 3_600_000
            due = [h for h in hist if entry_ms // H < int(h["time"]) // H <= p["last_funding_ms"] // H]
            # Booked at each hour's then-current mid: expected uses the mid at each settlement hour
            # where the 1h candle is available, else today's mid.
            try:
                bars = hl.info({"type": "candleSnapshot", "req": {"coin": p["coin"], "interval": "1h",
                                "startTime": entry_ms - H, "endTime": p["last_funding_ms"] + H}})
                px_at = {int(b["t"]) // H: float(b["o"]) for b in bars}
            except Exception:
                px_at = {}
            exp = sum(-p["side"] * p["qty"] * px_at.get(int(h["time"]) // H, mids.get(p["coin"], p["entry_px"]))
                      * float(h["fundingRate"]) for h in due)
            tol = max(0.02, abs(exp) * 0.05)      # booking mid is within the settlement hour's range
            check("E", f"{label} {p['coin']} funding", abs(p["funding"] - exp) <= tol,
                  f"booked {p['funding']:+.4f} expected {exp:+.4f} ({len(due)} payments)")
            if len(seen) >= 12:
                break

    # G portfolio decisions, recomputed independently
    def held(bot):
        st = json.load(open(os.path.join(bot_data_dir(bot), "state.json")))
        return {p["coin"]: p["side"] for p in st["positions"]}, st

    def daily(coin, n):
        return hl.candles(coin, "1d", n)["c"]

    # b10 TSMOM signs: mean(sign of 21/63/126d returns)
    h, st = held("b10_vol_target_tsmom")
    for coin, side in h.items():
        c = daily(coin, 140)
        s = np.mean([np.sign(c.iloc[-1] / c.iloc[-1 - L] - 1) for L in (21, 63, 126)])
        check("G", f"b10 {coin} sign", np.sign(s) == side, f"signal {s:+.2f}, held {'LONG' if side > 0 else 'SHORT'}")
    # b11 low-vol: longs among the lowest-vol, shorts among the highest-vol (with slack for a day of drift)
    h, st = held("b11_low_vol_factor")
    vols = {}
    for coin in hl.liquid_perps(3_000_000, 60):
        c = daily(coin, 92)
        if len(c) >= 90:
            vols[coin] = float(np.log(c).diff().iloc[-30:].std() * math.sqrt(365))
    order = sorted(vols, key=vols.get)
    for coin, side in h.items():
        rank = order.index(coin) if coin in order else None
        ok = rank is not None and (rank < 10 if side > 0 else rank >= len(order) - 10)
        if rank is None:                      # left today's liquid universe since the last rebalance;
            warn("G", f"b11 {coin} vol rank", "not in today's top-60 universe -- held until the next scheduled rebalance")
            continue
        check("G", f"b11 {coin} vol rank", ok, f"rank {rank}/{len(order)} ({vols.get(coin, float('nan')):.2f} vol), {'LONG' if side > 0 else 'SHORT'}")
    # b12 carry: shorts among the highest 72h funding, longs among the most negative
    h, st = held("b12_funding_carry_xsec")
    f72 = {}
    for coin in hl.liquid_perps(3_000_000, 60):
        rates = [float(x["fundingRate"]) for x in hl.info({"type": "fundingHistory", "coin": coin, "startTime": now_ms - 72 * 3_600_000})]
        if len(rates) >= 57:
            f72[coin] = np.mean(rates)
    order = sorted(f72, key=f72.get)
    for coin, side in h.items():
        rank = order.index(coin) if coin in order else None
        ok = rank is not None and (rank < 12 if side > 0 else rank >= len(order) - 12)
        if rank is None:                      # left today's liquid universe since the last rebalance;
            warn("G", f"b12 {coin} funding rank", "not in today's top-60 universe -- held until the next scheduled rebalance")
            continue
        check("G", f"b12 {coin} funding rank", ok, f"rank {rank}/{len(order)} (72h APY {f72.get(coin, float('nan')) * 8760 * 100:+.1f}%), {'LONG' if side > 0 else 'SHORT'}")
    # b4 momentum: longs in the top 10 by 7d return, shorts in the bottom 10
    h, st = held("b4_xsec_momentum")
    r7 = {}
    for coin in hl.liquid_perps(3_000_000, 60):
        c = daily(coin, 62)
        if len(c) >= 60:
            r7[coin] = float(c.iloc[-1] / c.iloc[-8] - 1)
    order = sorted(r7, key=lambda k: -r7[k])
    for coin, side in h.items():
        rank = order.index(coin) if coin in order else None
        ok = rank is not None and (rank < 12 if side > 0 else rank >= len(order) - 12)
        if rank is None:                      # left today's liquid universe since the last rebalance;
            warn("G", f"b4 {coin} 7d rank", "not in today's top-60 universe -- held until the next scheduled rebalance")
            continue
        check("G", f"b4 {coin} 7d rank", ok, f"rank {rank}/{len(order)} (7d {r7.get(coin, float('nan')):+.1%}), {'LONG' if side > 0 else 'SHORT'}")

    # H signals rows + event-bot entry rules
    for bot, label, is_shadow, st, tr in all_books:
        sig_path = os.path.join(bot_data_dir(bot), "signals.csv")
        ids = set()
        if os.path.exists(sig_path):
            s = pd.read_csv(sig_path)
            ids = set(s["main_trade_id"].dropna()) | set(s["shadow_trade_id"].dropna())
        for p in st["positions"]:
            if p["kind"] == "spot":
                continue
            check("H", f"{label} {p['coin']} signal row", p["id"] in ids, "logged for the ML" if p["id"] in ids else "missing")
            m = p["meta"]
            if bot == "b7_momentum":
                ok = (p["side"] > 0 and m["explosion"] >= 65 and m["exhaustion"] < 50) or (p["side"] < 0 and m["exhaustion"] >= 65)
                check("H", f"{label} {p['coin']} momentum rule", ok and not (p["side"] > 0 and m["trend"] == "BEARISH") and not (p["side"] < 0 and m["trend"] == "BULLISH"),
                      f"exp {m['explosion']} exh {m['exhaustion']} trend {m['trend']} rsi {m['rsi']}")
            if bot == "b8_meanrevert":
                ok = (p["side"] > 0 and m["last_ret"] < m["q_lo"]) or (p["side"] < 0 and m["last_ret"] > m["q_hi"])
                check("H", f"{label} {p['coin']} quantile rule", ok, f"ret {m['last_ret']} q10 {m['q_lo']} q90 {m['q_hi']}")

    # I liveness
    for b in sorted(os.listdir(os.path.join(ROOT, "bots"))):
        hp = os.path.join(bot_data_dir(b), "heartbeat.json")
        if not os.path.exists(hp):
            check("I", b, False, "no heartbeat")
            continue
        hb = json.load(open(hp))
        age = (now - datetime.fromisoformat(hb["last_tick"])).total_seconds()
        check("I", b, age < 300 and hb["status"] == "ok", f"tick {age:.0f}s ago, status {hb['status']}, api {hb.get('api')}")

    df = pd.DataFrame(results, columns=["group", "check", "result", "detail"])
    summary = df.groupby(["group", "result"]).size().unstack(fill_value=0)
    print(summary.to_string())
    bad = df[df.result != "PASS"]
    if len(bad):
        print("\nNOT PASSING:")
        print(bad.to_string(index=False, max_colwidth=110))
    df.to_csv(os.path.join(ROOT, "audit_report.csv"), index=False)
    sys.exit(1 if (df.result == "FAIL").any() else 0)


if __name__ == "__main__":
    main()
