"""
================================================================
Key Levels -- watch-list of support/resistance with break tracking
================================================================
2026-11-08: the two-week outlook (pivots + density zones + bootstrap
ranges) produced hand-picked key levels per coin. This module makes the
bot WATCH them. It is alert/log-only: it never places, cancels, sizes or
vetoes an order.

Every cycle (30_live_executor -> check_cycle):
  * intraday: live mid crosses a level vs the last COMPLETED daily close
    -> "intraday break, unconfirmed" (a wick, not a break yet).
Once per new UTC daily close:
  * close 1 / close 2 beyond a level -> "break, day N of 3"
  * close 3 beyond                   -> "break CONFIRMED" + next-level target
  * broke, then closed back inside within 3 closes -> "FAKE break"
Why 3 closes: pooled over 16 coins / 365d, ~half of all daily-close
breaks of a 20d high/low were back inside within 3 days; a break that
held 3 closes reached the next level 52% (up) / 46% (down) of the time,
a fake one 12% / 30% (see key_levels.json "breakout_stats").

Levels live in key_levels.json (dated, `valid_until`); after expiry the
check prints one reminder per day and does nothing. Refresh by editing the
JSON. Every event is appended to key_levels_log.csv so whether breaks held
can be graded later.

CLI:  python key_levels.py        status of every coin vs its levels now
================================================================
"""
import json
import os
from datetime import datetime, timezone

_DIR = os.path.dirname(os.path.abspath(__file__))
LEVELS_PATH = os.path.join(_DIR, "key_levels.json")
STATE_PATH = os.path.join(_DIR, "key_levels_state.json")
LOG_PATH = os.path.join(_DIR, "key_levels_log.csv")

CONFIRM_CLOSES = 3
NEAR_PCT = 0.005   # console-only "near level" note


def _today_utc():
    return datetime.now(timezone.utc).date()


def load_levels(path=None):
    try:
        with open(path or LEVELS_PATH) as f:
            return json.load(f)
    except Exception:
        return None


def is_expired(levels, today=None):
    try:
        return (today or _today_utc()).isoformat() > levels["valid_until"]
    except Exception:
        return True


def fmt(x):
    return f"{x:,.2f}" if x >= 100 else (f"{x:,.4f}" if x >= 1 else f"{x:.6g}")


def fetch_daily_closes(coin, days=30):
    """Completed daily closes (oldest -> newest), today's forming bar dropped.
    Fresh fetch (no 12h cache) -- only called once per coin per UTC day."""
    from data_loader import fetch_ohlcv
    df = fetch_ohlcv(f"{coin}/USDC:USDC", period_days=days, use_cache=False)
    if df is None or len(df) == 0:
        return None
    today = _today_utc()
    df = df[[d.date() < today for d in df.index]]
    return [float(x) for x in df["close"].values]


def _beyond(close, level, side):
    return close > level if side == "resistance" else close < level


def daily_status(closes, level, side, confirm=CONFIRM_CLOSES):
    """Break state of `level` from completed daily closes.
    Returns (status, n) with status in:
      None                 -- nothing new
      "break_day"          -- n consecutive closes beyond (n < confirm)
      "confirmed"          -- exactly `confirm` consecutive closes beyond
      "fake"               -- latest close back inside after a 1..confirm-1
                              close excursion beyond (n = closes it lasted)
    Only the transition is reported (a break 5 closes old returns None)."""
    if not closes or len(closes) < 2:
        return None, 0
    run = 0
    for c in reversed(closes):
        if _beyond(c, level, side):
            run += 1
        else:
            break
    if run == len(closes):          # beyond for the whole window: not a new break
        return None, run
    if 1 <= run < confirm:
        return "break_day", run
    if run == confirm:
        return "confirmed", run
    if run > confirm:
        return None, run
    # run == 0: latest close inside -- was the excursion just before it short?
    prev = closes[:-1]
    exc = 0
    for c in reversed(prev):
        if _beyond(c, level, side):
            exc += 1
        else:
            break
    if 1 <= exc < confirm and exc < len(prev):
        return "fake", exc
    return None, 0


def _next_level(levels_side, level):
    try:
        i = levels_side.index(level)
        return levels_side[i + 1] if i + 1 < len(levels_side) else None
    except ValueError:
        return None


def _load_state():
    try:
        with open(STATE_PATH) as f:
            return json.load(f)
    except Exception:
        return {}


def _save_state(state):
    try:
        with open(STATE_PATH + ".tmp", "w") as f:
            json.dump(state, f)
        os.replace(STATE_PATH + ".tmp", STATE_PATH)
    except Exception:
        pass


def _log(row):
    try:
        import pandas as pd
        is_new = not os.path.exists(LOG_PATH)
        pd.DataFrame([row]).to_csv(LOG_PATH, mode="a", header=is_new, index=False)
    except Exception:
        pass


def _held_tag(coin, held):
    side = (held or {}).get(coin)
    return f" [you hold {side}]" if side else ""


def daily_messages(coin, spec, closes, held=None):
    out = []
    last = closes[-1]
    for side, key in (("support", "supports"), ("resistance", "resistances")):
        lv = spec.get(key) or []
        for level in lv:
            status, n = daily_status(closes, level, side)
            if status is None:
                continue
            word = "above resistance" if side == "resistance" else "below support"
            nxt = _next_level(lv, level)
            fake_pct = spec.get("fake_up_pct" if side == "resistance" else "fake_down_pct")
            if status == "break_day":
                msg = (f"KEY LEVEL {coin}: daily close {fmt(last)} {word} {fmt(level)} -- day {n} of "
                       f"{CONFIRM_CLOSES}, UNCONFIRMED" + (f" ({fake_pct}% of {coin}'s breaks were fake)" if fake_pct is not None else ""))
            elif status == "confirmed":
                msg = (f"KEY LEVEL {coin}: break {word} {fmt(level)} CONFIRMED ({CONFIRM_CLOSES} daily closes)"
                       + (f" -> next {'resistance' if side == 'resistance' else 'support'} {fmt(nxt)}" if nxt else " -> no mapped level beyond"))
            else:
                msg = (f"KEY LEVEL {coin}: FAKE break of {side} {fmt(level)} -- closed back inside "
                       f"({fmt(last)}) after {n} close(s)")
            msg += _held_tag(coin, held)
            out.append((msg, {"coin": coin, "kind": status, "side": side, "level": level,
                              "closes_beyond": n, "price": last, "next_level": nxt}))
    return out


def intraday_messages(coin, spec, price, last_close, held=None):
    out, notes = [], []
    for side, key in (("support", "supports"), ("resistance", "resistances")):
        for level in spec.get(key) or []:
            crossed = _beyond(price, level, side) and not _beyond(last_close, level, side)
            if crossed:
                word = "above resistance" if side == "resistance" else "below support"
                msg = (f"KEY LEVEL {coin}: price {fmt(price)} {word} {fmt(level)} intraday -- "
                       f"unconfirmed until a daily close" + _held_tag(coin, held))
                out.append((msg, {"coin": coin, "kind": "intraday_cross", "side": side, "level": level,
                                  "closes_beyond": 0, "price": price, "next_level": None}))
            elif abs(price / level - 1) <= NEAR_PCT:
                notes.append(f"{coin} {fmt(price)} near {side} {fmt(level)}")
    return out, notes


def check_cycle(mids, alert=print, held=None, levels=None, fetch=None, today=None):
    """Called once per executor cycle. Never raises, never touches orders.
    mids: coin -> live mid. held: coin -> "LONG"/"SHORT" for open positions."""
    try:
        levels = levels if levels is not None else load_levels()
        if not levels:
            return []
        today = today or _today_utc()
        state = _load_state()
        maybe_spawn_weekly_refresh(levels, state, today, held_coins=tuple((held or {}).keys()))
        if levels.get("as_of") and state.get("announced_as_of") != levels["as_of"]:
            if state.get("announced_as_of") is not None:   # skip the very first load
                alert("KEY LEVELS refreshed -- " + summary_text(levels)[:3500])
            state["announced_as_of"] = levels["as_of"]
        if is_expired(levels, today):
            if state.get("expired_note") != today.isoformat():
                print(f"  [key-levels] levels expired {levels.get('valid_until')} -- refresh key_levels.json")
                state["expired_note"] = today.isoformat()
                _save_state(state)
            return []
        fetch = fetch or fetch_daily_closes
        sent, notes = [], []
        closes_cache = state.setdefault("closes", {})
        for coin, spec in levels.get("coins", {}).items():
            price = mids.get(coin)
            if price is None:
                continue
            ent = closes_cache.get(coin)
            if not ent or ent.get("date") != today.isoformat():
                closes = fetch(coin)
                if closes:
                    closes_cache[coin] = {"date": today.isoformat(), "closes": closes[-10:]}
                    for msg, row in daily_messages(coin, spec, closes, held):
                        alert(msg); sent.append(msg)
                        _log({"timestamp": datetime.now(timezone.utc).replace(tzinfo=None).isoformat(), **row})
                ent = closes_cache.get(coin)
            if not ent:
                continue
            last_close = ent["closes"][-1]
            msgs, n = intraday_messages(coin, spec, float(price), last_close, held)
            notes += n
            for msg, row in msgs:
                key = f"{coin}|{row['side']}|{row['level']}"
                seen = state.setdefault("intraday_sent", {})
                if seen.get(key) == today.isoformat():
                    continue   # one intraday alert per level per day
                seen[key] = today.isoformat()
                alert(msg); sent.append(msg)
                _log({"timestamp": datetime.now(timezone.utc).replace(tzinfo=None).isoformat(), **row})
        _save_state(state)
        if notes:
            print("  [key-levels] near: " + "; ".join(notes))
        return sent
    except Exception as e:
        print(f"  [key-levels] check failed (non-fatal, no order affected): {e}")
        return []


# ================================================================
# Weekly refresh (every Sunday UTC) -- rebuilds key_levels.json from data
# ================================================================
CORE_COINS = ["BTC", "ETH", "SOL", "HYPE", "ZEC", "PENGU", "PONS", "XRP", "DOGE", "BNB",
              "SUI", "LINK", "AAVE", "XPL", "UNI"]
REFRESH_WEEKDAY = 6          # Sunday
HORIZON_DAYS = 14            # levels/ranges are a two-week view, rebuilt weekly
REPORT_PATH = os.path.join(_DIR, "key_levels_report.txt")
LEVEL_MERGE_PCT = 0.015      # candidate levels closer than this are one level
ENTRY_CAUTION_PCT = 0.015    # shadow: LONG with resistance this close above (or SHORT/support)


def _pick_levels(cands, price, side, k=3, merge_pct=LEVEL_MERGE_PCT):
    """cands: [(level, weight)] from pivots + density zones. Merge within
    merge_pct (weighted mean), keep the k nearest on `side`. build_coin()
    scales merge_pct to the coin's daily vol so minor bumps don't crowd out
    real levels."""
    c = sorted((l, w) for l, w in cands if (l > price if side == "resistance" else l < price))
    merged = []
    for l, w in c:
        if merged and abs(l / merged[-1][0] - 1) <= merge_pct:
            L, W = merged[-1]
            merged[-1] = ((L * W + l * w) / (W + w), W + w)
        else:
            merged.append((l, w))
    merged.sort(key=lambda x: x[0], reverse=(side == "support"))
    return [float(f"{l:.6g}") for l, _ in merged[:k]]


def _breakout_fake_pct(df, side):
    import numpy as np
    cl, h, l = df["close"].values, df["high"].values, df["low"].values
    fakes, last = [], -99
    for t in range(20, len(cl) - 3):
        lvl = h[t-20:t].max() if side == "up" else l[t-20:t].min()
        if not (cl[t] > lvl if side == "up" else cl[t] < lvl) or t - last < 5:
            continue
        last = t
        nxt = cl[t+1:t+4]
        fakes.append(bool((nxt < lvl).any() if side == "up" else (nxt > lvl).any()))
    return (int(round(100 * np.mean(fakes))) if fakes else None), len(fakes)


def _bootstrap_range(df, horizon=HORIZON_DAYS, n=5000, blk=5, seed=0):
    import numpy as np
    r = np.log(df["close"]).diff().dropna().tail(365).values
    r = r - r.mean()
    if len(r) < blk * 4:
        return None
    rng = np.random.default_rng(seed)
    tot = np.zeros(n)
    pos = 0
    while pos < horizon:
        L = min(blk, horizon - pos)
        st = rng.integers(0, len(r) - L, n)
        tot += r[st[:, None] + np.arange(L)[None, :]].sum(1)
        pos += L
    px = float(df["close"].iloc[-1])
    q = np.quantile(tot, [0.16, 0.84])
    return [float(f"{px * np.exp(q[0]):.6g}"), float(f"{px * np.exp(q[1]):.6g}")]


def build_coin(coin):
    import daily_structure as ds
    from data_loader import fetch_ohlcv, drop_forming_bar
    sym = f"{coin}/USDC:USDC"
    df = fetch_ohlcv(sym, period_days=365, use_cache=False)
    if df is None or len(df) < 30:
        return None
    px = float(df["close"].iloc[-1])
    cands = []
    for lb in (90, 180):
        ph, pl = ds._find_pivots(drop_forming_bar(df), lb, ds.PIVOT_WINDOW_DAYS)   # closed days only
        for l, n in ds._cluster_levels(ph, ds.CLUSTER_PCT) + ds._cluster_levels(pl, ds.CLUSTER_PCT):
            cands.append((l, float(n)))
    for tf in ("daily", "weekly"):
        try:
            z = ds.get_density_zones(coin, symbol=sym, price=px, timeframe=tf, lookback_days=180)
            for p, _ in z["resistance_zones"][:3] + z["support_zones"][:3]:
                cands.append((float(p), 1.0))
        except Exception:
            pass
    cl = df["close"]
    for w in (50, 200):          # moving averages act as levels too
        if len(cl) >= w:
            cands.append((float(cl.tail(w).mean()), 1.0))
    fu, nu = _breakout_fake_pct(df, "up")
    fd, nd = _breakout_fake_pct(df, "down")
    ma50 = float(cl.tail(50).mean()) if len(cl) >= 50 else None
    ma200 = float(cl.tail(200).mean()) if len(cl) >= 200 else None
    rank60 = float((cl.tail(60) <= px).mean())
    import numpy as np
    sd = float(np.log(cl).diff().tail(90).std())
    merge = max(LEVEL_MERGE_PCT, 0.75 * sd) if sd == sd else LEVEL_MERGE_PCT
    return {"supports": _pick_levels(cands, px, "support", merge_pct=merge),
            "resistances": _pick_levels(cands, px, "resistance", merge_pct=merge),
            "range68_14d": _bootstrap_range(df),
            "fake_up_pct": fu, "fake_down_pct": fd,
            "price_at_build": px, "rank_60d": round(rank60, 3),
            "trend": ("above MA50" if ma50 and px > ma50 else "below MA50")
                     + ("/above MA200" if ma200 and px > ma200 else ("/below MA200" if ma200 else "")),
            "note": f"{nu} up / {nd} down breaks in 365d"}


def refresh(coins=None, path=None, today=None):
    """Rebuild key_levels.json (+ key_levels_report.txt). Run weekly by the
    executor (as a detached subprocess) or by hand: python key_levels.py --refresh"""
    from datetime import timedelta
    today = today or _today_utc()
    old = load_levels(path) or {}
    coins = list(dict.fromkeys((coins or []) + CORE_COINS + list(old.get("extra_coins", []))))
    out = {"as_of": today.isoformat(), "valid_until": (today + timedelta(days=HORIZON_DAYS)).isoformat(),
           "source": "auto weekly refresh (key_levels.refresh): 90/180d pivots + daily/weekly density zones "
                     "+ MA50/MA200, merged within 1.5%; 365d block-bootstrap 14d 68% range; per-coin fake-break %.",
           "extra_coins": old.get("extra_coins", []),
           "breakout_stats": old.get("breakout_stats"),
           "coins": {}}
    try:
        from big_picture import get_big_picture
        bp = get_big_picture()
        out["big_picture"] = {"label": bp.get("label"), "score": bp.get("score"),
                              "factors": bp.get("factors"),
                              "drawdown_from_ath": (bp.get("context") or {}).get("drawdown_from_ath")}
    except Exception as e:
        out["big_picture"] = {"label": None, "error": str(e)[:200]}
    try:
        import macro_events
        end = out["valid_until"]
        out["events"] = [f"{e['date']} {e['label']}" for e in macro_events.EVENT_CALENDAR
                         if today.isoformat() <= e["date"] <= end]
    except Exception:
        out["events"] = []
    try:
        import token_unlocks
        cal = token_unlocks.load_calendar()
        if cal is not None and len(cal):
            d = cal["date"].astype(str).str[:10]
            sel = cal[(d >= today.isoformat()) & (d <= out["valid_until"]) & (cal["pct_supply"] >= 2.0)]
            out["unlocks"] = [f"{str(r.date)[:10]} {r.coin} {r.pct_supply:.1f}%" for r in sel.itertuples()]
    except Exception:
        out["unlocks"] = []
    for c in coins:
        try:
            spec = build_coin(c)
        except Exception as e:
            spec = None
            print(f"  [key-levels] {c} build failed: {e}")
        if spec:
            out["coins"][c] = spec
    p = path or LEVELS_PATH
    with open(p + ".tmp", "w") as f:
        json.dump(out, f, indent=1)
    os.replace(p + ".tmp", p)
    try:
        with open(REPORT_PATH, "w", encoding="utf-8") as f:
            f.write(summary_text(out) + "\n")
    except Exception:
        pass
    return out


def summary_text(levels):
    bp = levels.get("big_picture") or {}
    lines = [f"Weekly key levels {levels['as_of']} (valid to {levels['valid_until']}) -- "
             f"big picture {bp.get('label')} ({bp.get('score')})"]
    for c, s in levels["coins"].items():
        lines.append(f"{c}: S {', '.join(fmt(x) for x in s['supports']) or '-'} | "
                     f"R {', '.join(fmt(x) for x in s['resistances']) or '-'}"
                     + (f" | 14d {fmt(s['range68_14d'][0])}-{fmt(s['range68_14d'][1])}" if s.get("range68_14d") else ""))
    if levels.get("events"):
        lines.append("Events: " + "; ".join(levels["events"]))
    if levels.get("unlocks"):
        lines.append("Unlocks >=2%: " + "; ".join(levels["unlocks"][:15]))
    return "\n".join(lines)


def maybe_spawn_weekly_refresh(levels, state, today, held_coins=()):
    """Sunday (UTC) and levels not built today, or levels expired -> launch
    `python key_levels.py --refresh` detached (no thread, no cycle blocking).
    At most one spawn per day. Returns True if spawned."""
    try:
        due = (today.weekday() == REFRESH_WEEKDAY and (levels or {}).get("as_of") != today.isoformat()) \
              or not levels or is_expired(levels, today)
        if not due or state.get("refresh_spawned") == today.isoformat():
            return False
        import subprocess, sys
        args = [sys.executable, os.path.join(_DIR, "key_levels.py"), "--refresh"]
        if held_coins:
            args += ["--coins", ",".join(sorted(held_coins))]
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        with open(os.path.join(_DIR, "key_levels_refresh.log"), "a") as logf:
            subprocess.Popen(args, cwd=_DIR, stdout=logf, stderr=logf, creationflags=flags)
        state["refresh_spawned"] = today.isoformat()
        print("  [key-levels] weekly research refresh launched in background")
        return True
    except Exception as e:
        print(f"  [key-levels] refresh spawn failed (non-fatal): {e}")
        return False


_spawn_impl = maybe_spawn_weekly_refresh   # tests reach the real one through this


def entry_check(coin, direction, entry, levels=None):
    """Shadow helper: would this entry run straight into a key level?
    LONG with a resistance within ENTRY_CAUTION_PCT above, or SHORT with a
    support within ENTRY_CAUTION_PCT below -> would_caution. Never raises."""
    try:
        levels = levels if levels is not None else load_levels()
        spec = (levels or {}).get("coins", {}).get(coin)
        if not spec or is_expired(levels):
            return None
        res = [r for r in spec.get("resistances", []) if r > entry]
        sup = [s for s in spec.get("supports", []) if s < entry]
        r1 = min(res) if res else None
        s1 = max(sup) if sup else None
        r_dist = (r1 / entry - 1) if r1 else None
        s_dist = (1 - s1 / entry) if s1 else None
        if direction == "LONG":
            caution = r_dist is not None and r_dist <= ENTRY_CAUTION_PCT
        else:
            caution = s_dist is not None and s_dist <= ENTRY_CAUTION_PCT
        return {"r1": r1, "r1_dist": r_dist, "s1": s1, "s1_dist": s_dist, "would_caution": caution,
                "big_picture": (levels.get("big_picture") or {}).get("label"),
                "levels_as_of": levels.get("as_of")}
    except Exception:
        return None


def _public_mids():
    import requests
    r = requests.post("https://api.hyperliquid.xyz/info", json={"type": "allMids"}, timeout=10)
    return {k: float(v) for k, v in r.json().items()}


def status_table(levels=None, mids=None):
    levels = levels or load_levels()
    mids = mids or _public_mids()
    lines = [f"Key levels as of {levels['as_of']} (valid until {levels['valid_until']})"
             + ("  ** EXPIRED **" if is_expired(levels) else "")]
    lines.append(f"{'coin':6s} {'price':>10s}  {'S1':>10s} {'dist':>6s}  {'R1':>10s} {'dist':>6s}  14d 68% range")
    for coin, spec in levels["coins"].items():
        px = mids.get(coin)
        if px is None:
            continue
        sup = [s for s in spec["supports"] if s < px]
        res = [r for r in spec["resistances"] if r > px]
        s1 = sup[0] if sup else None
        r1 = res[0] if res else None
        lo, hi = spec.get("range68_14d", [None, None])
        lines.append(f"{coin:6s} {fmt(px):>10s}  {fmt(s1) if s1 else '-':>10s} "
                     f"{(f'{(px/s1-1)*100:-.1f}%' if s1 else ''):>6s}  {fmt(r1) if r1 else '-':>10s} "
                     f"{(f'{(r1/px-1)*100:.1f}%' if r1 else ''):>6s}  {fmt(lo)}-{fmt(hi)}  {spec.get('note','')}")
    return "\n".join(lines)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Key support/resistance watch-list.")
    ap.add_argument("--refresh", action="store_true", help="rebuild key_levels.json now (weekly research)")
    ap.add_argument("--coins", default="", help="extra coins to include, comma-separated")
    a = ap.parse_args()
    if a.refresh:
        lv = refresh(coins=[c for c in a.coins.split(",") if c])
        print(summary_text(lv))
    else:
        print(status_table())
