"""
Live execution for the alternative strategies (63-66, 68, 69), 2026-10-20.

Signals come from 67_alt_strategy_router.run_shadow_cycle(); this module
turns the fresh ones into real "packages" -- one logical trade that may
span several legs (pairs: two perps; carry/LST: spot + perp; vol breakout:
one perp via two resting stop entries) -- and manages them every pass.

Safety design:
  - All-or-nothing entry: legs fill one at a time by IOC; if a later leg
    fails or fills short, every leg already filled is unwound immediately.
  - Every perp leg gets a wide reduce-only stop ON THE EXCHANGE right after
    it fills (the laptop can sleep -- see the 9/21 incident). Pair/carry
    exits are enforced by the bot each pass; those stops are the backstop.
  - Leg integrity: if any leg disappears (stopped, liquidated, closed by
    hand) the remaining legs are closed -- a half package is a naked bet.
  - Vol breakout arms two plain stop entries (broker.stop_entry). Hyperliquid
    won't attach SL/TP children to a trigger parent ("Main order cannot be
    trigger order", every signal 10/20-10/22), so the SL+TP go on at the
    first manage() pass after a fill and are retried every pass (with an
    alert) until both are on. The position is unprotected for that window
    -- one manage interval normally, longer if the laptop sleeps.
  - Coin ownership: Hyperliquid nets one position per coin per account, so
    a coin held/armed here is excluded from the main book's entries and
    adoption (owned_coins()), and this module never uses a coin the main
    book holds or has orders resting on.
  - Caps, deliberately small until the shadow grades say otherwise: 0.5%
    of account equity (broker.get_equity(), same as the main book -- the
    account is unified, perp equity alone reads $0) at risk per package, <= 50% of equity gross per
    package, <= 100% gross across all packages, <= 4 packages.
  - Never moves money between spot and perp: carry/LST only open if the
    spot wallet already holds the USDC.
  - New packages only open from run_once()'s tail, so the drawdown kill
    switch / utilization ceiling (which return early) block them too;
    manage() runs on every pass, halted or not.
"""
import json
import math
import os
import time
import uuid

import importlib

import numpy as np

import alt_strategy_data as data

peer_pairs = importlib.import_module("69_peer_pairs")

SUITE_DIR = os.path.dirname(os.path.abspath(__file__))

# funding_carry / lst_arb off 2026-10-29 (user): they are the only strategies
# that buy spot. pairs (64) replaced by peer_pairs (69) the same day: 64's
# shadow grade was 13 kalman_spread signals, 0 wins, -2.11% each, vs the peer
# design's -0.40%/trade in its study. vol_breakout off too (user, 10/29):
# shadow grade 34 signals, 15% win, -1.12% each. Off signals still shadow-log via 67.
# short_squeeze ENTRIES off 2026-11-12 (user): 20 of 20 triggered shadow signals
# since 10/28 hit SL (10/10 since the 11/10 clean epoch; P < 1% at the study's
# 38.6% win rate), live 0/3 for -$5.00, and its own study never showed an edge
# (-0.03R). This only stops NEW packages -- the main bot's mid-trade squeeze-risk
# force-close (30_live_executor manage_open_positions, funding crowding pctile)
# is independent of this flag and stays on.
LIVE_ENABLED = {"vol_breakout": False, "pairs": False, "funding_carry": False, "lst_arb": False,
                "short_squeeze": False, "peer_pairs": True}
BREAKOUT_STRATEGIES = ("vol_breakout", "short_squeeze")   # resting stop entry(s) -> ARMED/FILLED lifecycle
RISK_PCT = 0.005
PACKAGE_MAX_GROSS_PCT = 0.50
TOTAL_MAX_GROSS_PCT = 1.00
MAX_PACKAGES = 4
MIN_LEG_NOTIONAL = 11.0          # Hyperliquid rejects orders under $10
LEVERAGE = 3
LEG_FILL_MIN_FRAC = 0.95
CATASTROPHIC_STOP_PCT = {"pairs": 0.08, "peer_pairs": 0.08, "funding_carry": 0.20, "lst_arb": 0.20}
PAIRS_MAX_HOLD_H = 168
CARRY_EXIT_APY, CARRY_MAX_HOLD_H = 0.05, 14 * 24
ACTIVE = ("OPEN", "ARMED", "FILLED", "BROKEN")


def _state_path(profile):
    return os.path.join(SUITE_DIR, f"{profile}_alt_positions.json")


def load_state(profile="main"):
    try:
        with open(_state_path(profile)) as f:
            return json.load(f)
    except Exception:
        return {"packages": []}


def save_state(state, profile="main"):
    path = _state_path(profile)
    with open(path + ".tmp", "w") as f:
        json.dump(state, f, indent=1, default=str)
    os.replace(path + ".tmp", path)


def owned_coins(profile="main"):
    """Perp coins held or armed by an active package -- the main book must
    not adopt, enter, or protect these."""
    return {leg["market"] for p in load_state(profile)["packages"] if p["status"] in ACTIVE
            for leg in p["legs"] if leg["kind"] == "perp"}


def _gross(p):
    legs = p["legs"][:1] if p["strategy"] == "vol_breakout" else p["legs"]   # only one OCO side can fill
    return sum(abs(leg["size"]) * leg["entry_px"] for leg in legs if leg.get("entry_px"))


# ── sizing ──────────────────────────────────────────────────────────────

def plan_package(sig, equity, spot_usdc, mids):
    """Turn a signal into leg notionals. Returns (legs, None) or (None, reason).
    legs: [{market, kind, is_buy, notional}] (+ vol-breakout trigger fields)."""
    risk = RISK_PCT * equity
    cap = PACKAGE_MAX_GROSS_PCT * equity
    s, st = sig["strategy"], sig.get("signal_type")
    if s == "vol_breakout":
        hi, lo, mid = sig["box_hi"], sig["box_lo"], sig["sl"]
        px = mids.get(sig["key"])
        if px is None or not (lo < px < hi):
            return None, "price already outside the box"
        # Each leg sized off its OWN stop distance (2026-10-28): the short's
        # (mid-lo)/lo is wider than the long's (hi-mid)/hi, so one shared
        # notional made the short leg risk ~box_width% more than RISK_PCT.
        n_long = min(risk / ((hi - mid) / hi), cap)
        n_short = min(risk / ((mid - lo) / lo), cap)
        legs = [{"market": sig["key"], "kind": "perp", "is_buy": True, "notional": n_long, "trigger": hi,
                 "sl": mid, "tp": sig["tp_long"]},
                {"market": sig["key"], "kind": "perp", "is_buy": False, "notional": n_short, "trigger": lo,
                 "sl": mid, "tp": sig["tp_short"]}]
    elif s == "short_squeeze":
        # One resting buy-stop at the box high; same sizing as the VBO long side.
        hi, mid = sig["box_hi"], sig["sl"]
        px = mids.get(sig["key"])
        if px is None or not (mid < px < hi):
            return None, "price already above the box high or below its stop"
        n = min(risk / ((hi - mid) / hi), cap)
        legs = [{"market": sig["key"], "kind": "perp", "is_buy": True, "notional": n, "trigger": hi,
                 "sl": mid, "tp": sig["tp_long"]}]
    elif s == "pairs":
        a, b = sig["legs"]
        if st == "relative_move":
            na = nb = min(risk / abs(sig["sl"] - sig["entry"]), cap / 2)
        else:
            beta = sig["beta"]
            na = risk / abs(sig["entry"] - sig["sl"])
            na = min(na, cap / (1 + beta))
            nb = na * beta
        legs = [{"market": a["market"], "kind": "perp", "is_buy": a["side"] == "BUY", "notional": na},
                {"market": b["market"], "kind": "perp", "is_buy": b["side"] == "BUY", "notional": nb}]
    elif s == "peer_pairs":
        # P&L per $1 of A (with $beta of B) = the spread move, so risk / stop_dist
        # is A's notional -- same scheme as pairs/kalman_spread.
        a, b = sig["legs"]
        beta = sig["beta"]
        if not sig.get("stop_dist") or sig["stop_dist"] <= 0:
            return None, "no stop distance"
        na = min(risk / sig["stop_dist"], cap / (1 + beta))
        legs = [{"market": a["market"], "kind": "perp", "is_buy": a["side"] == "BUY", "notional": na},
                {"market": b["market"], "kind": "perp", "is_buy": b["side"] == "BUY", "notional": na * beta}]
    elif s in ("funding_carry", "lst_arb"):
        if s == "lst_arb" and not sig.get("tradeable"):
            return None, f"spot book too thin (${sig.get('spot_day_vlm', 0):,.0f}/day)"
        n = min(cap / 2, 0.95 * spot_usdc)
        spot, perp = sig["legs"]
        legs = [{"market": spot["market"], "kind": "spot", "is_buy": True, "notional": n},
                {"market": perp["market"], "kind": "perp", "is_buy": False, "notional": n}]
        if n < MIN_LEG_NOTIONAL:
            return None, f"needs spot USDC (have ${spot_usdc:,.2f}; never auto-transferred)"
    else:
        return None, f"unknown strategy {s}"
    if min(leg["notional"] for leg in legs) < MIN_LEG_NOTIONAL:
        return None, "leg below the $10 exchange minimum at this risk budget"
    return legs, None


# ── order helpers ───────────────────────────────────────────────────────

def _size(broker, leg, px):
    sz = leg["notional"] / px
    if leg["kind"] == "spot":
        dec = broker.info.asset_to_sz_decimals[broker.info.coin_to_asset[leg["market"]]]
        return math.floor(sz * 10 ** dec) / 10 ** dec
    return broker.round_size(leg["market"], sz)


def _protect(broker, sig_strategy, leg):
    """Wide reduce-only exchange stop on a perp leg (the bot-asleep backstop)."""
    pct = CATASTROPHIC_STOP_PCT.get(sig_strategy)
    if leg["kind"] != "perp" or pct is None:
        return None
    trig = leg["entry_px"] * (1 - pct if leg["is_buy"] else 1 + pct)
    resp = broker.stop_loss(leg["market"], not leg["is_buy"], leg["size"], trig)
    try:
        st = resp["response"]["data"]["statuses"][0]
    except Exception:
        st = None
    # A rejection must raise so the caller alerts (2026-11-06 audit: it used
    # to return None silently, leaving the leg with no backstop and no alert).
    if not isinstance(st, dict) or "error" in st:
        raise RuntimeError(f"backstop stop rejected: {st if isinstance(st, dict) else resp}")
    return (st.get("resting") or {}).get("oid")


def _close_leg(broker, leg, mids):
    """Flatten one leg. Raises if it can't be confirmed. A perp leg closes
    the whole coin position -- the coin is owned by this package, and a
    backstop stop may already have trimmed it below leg['size']."""
    if leg["kind"] == "perp":
        broker.market_close(leg["market"])
    else:
        info = broker.register_spot_market(leg["market"])
        held = broker.get_spot_balances().get(info["base"], 0.0)
        dec = info["base_sz_decimals"]
        sz = math.floor(min(held, leg["size"]) * 10 ** dec) / 10 ** dec
        if sz > 0:
            broker.ioc_order(leg["market"], False, sz, mids[leg["market"]])


def _cancel_coin_orders(broker, coin):
    for o in broker.get_frontend_open_orders():
        if o.get("coin") == coin:
            try:
                broker.cancel_order(coin, int(o["oid"]))
            except Exception:
                pass


def open_legs(broker, strategy, legs, mids, alert=print):
    """All-or-nothing IOC entry. Returns filled legs or None (unwound)."""
    done = []
    for leg in legs:
        px = mids[leg["market"]]
        if leg["kind"] == "spot":
            broker.register_spot_market(leg["market"])
        else:
            broker.set_leverage(leg["market"], min(LEVERAGE, int(broker.get_max_leverage(leg["market"]))))
        sz = _size(broker, leg, px)
        try:
            filled, avg = broker.ioc_order(leg["market"], leg["is_buy"], sz, px)
        except Exception as e:
            filled, avg, err = 0.0, None, e
        else:
            err = None
        if filled > 0:
            done.append({"market": leg["market"], "kind": leg["kind"], "is_buy": leg["is_buy"],
                         "size": filled, "entry_px": avg})
        if filled < sz * LEG_FILL_MIN_FRAC:
            for d in done:
                try:
                    _close_leg(broker, d, mids)
                except Exception as e2:
                    alert(f"[alt-book] {strategy}: UNWIND FAILED on {d['market']} ({e2}) -- position may be "
                          f"open without its hedge, close it manually")
            print(f"  [alt] {strategy}: leg {leg['market']} filled {filled}/{sz} ({err}) -- unwound")
            return None
    for d in done:
        try:
            d["stop_oid"] = _protect(broker, strategy, d)
        except Exception as e:
            alert(f"[alt-book] {strategy}: backstop stop failed on {d['market']}: {e} (bot exits still active)")
    return done


# ── opening ─────────────────────────────────────────────────────────────

def open_from_signals(broker, signals, live, busy_coins, profile="main", alert=print):
    state = load_state(profile)
    active = [p for p in state["packages"] if p["status"] in ACTIVE]
    if not signals:
        return []
    equity = broker.get_equity()   # unified account: spot USDC is the collateral (perp equity reads $0)
    mids = broker.get_live_mids()
    spot_usdc = None
    opened = []
    taken = set(busy_coins) | owned_coins(profile)
    for sig in signals:
        s = sig["strategy"]
        tag = f"{s}/{sig.get('signal_type') or '-'} {sig['key']} {sig['direction']}"
        if not LIVE_ENABLED.get(s):
            continue
        if len(active) >= MAX_PACKAGES:
            print(f"  [alt] {tag}: skipped -- {MAX_PACKAGES} packages already open")
            continue
        perp_coins = {leg["market"] for leg in sig.get("legs", []) if not str(leg["market"]).startswith("@")}
        if perp_coins & taken:
            print(f"  [alt] {tag}: skipped -- {sorted(perp_coins & taken)} already used by another book")
            continue
        if s in ("funding_carry", "lst_arb") and spot_usdc is None:
            spot_usdc = broker.get_spot_balances().get("USDC", 0.0)
        legs, why = plan_package(sig, equity, spot_usdc or 0.0, mids)
        if legs is None:
            print(f"  [alt] {tag}: skipped -- {why}")
            continue
        gross_new = sum(leg["notional"] for leg in legs) / (2 if s == "vol_breakout" else 1)
        if sum(_gross(p) for p in active) + gross_new > TOTAL_MAX_GROSS_PCT * equity:
            print(f"  [alt] {tag}: skipped -- total alt gross cap ({TOTAL_MAX_GROSS_PCT:.0%} of equity)")
            continue
        if not live:
            print(f"  [alt][DRY RUN] {tag}: would open " +
                  ", ".join(f"{'BUY' if l['is_buy'] else 'SELL'} {l['market']} ${l['notional']:.2f}" for l in legs))
            continue
        pkg = {"id": uuid.uuid4().hex[:10], "strategy": s, "signal_type": sig.get("signal_type"),
               "key": sig["key"], "direction": sig["direction"], "opened_at": time.time(),
               "params": {k: v for k, v in sig.items() if k != "legs"}}
        if s in BREAKOUT_STRATEGIES:
            pkg["legs"], pkg["status"] = _arm_breakout(broker, legs, mids, alert, s), "ARMED"
            if not pkg["legs"]:
                continue
        else:
            filled = open_legs(broker, s, legs, mids, alert)
            if not filled:
                continue
            pkg["legs"], pkg["status"] = filled, "OPEN"
        state["packages"].append(pkg)
        active.append(pkg)
        taken |= perp_coins
        save_state(state, profile)
        alert(f"[alt-book] OPENED {tag}: " + ", ".join(f"{'BUY' if l['is_buy'] else 'SELL'} {l['market']}"
                                                 for l in pkg["legs"]))
        opened.append(pkg)
    return opened


def _arm_breakout(broker, legs, mids, alert, strategy="vol_breakout"):
    coin = legs[0]["market"]
    broker.set_leverage(coin, min(LEVERAGE, int(broker.get_max_leverage(coin))))
    armed = []
    for leg in legs:
        sz = _size(broker, leg, leg["trigger"])
        resp = broker.stop_entry(coin, leg["is_buy"], sz, leg["trigger"])
        statuses = (resp or {}).get("response", {}).get("data", {}).get("statuses", []) \
            if isinstance(resp, dict) else []
        errs = [x["error"] for x in statuses if isinstance(x, dict) and "error" in x]
        if errs or not isinstance(resp, dict) or resp.get("status") != "ok":
            _cancel_coin_orders(broker, coin)
            alert(f"[alt-book] {strategy} {coin}: stop-entry rejected ({errs or resp}) -- nothing left armed")
            return []
        armed.append({"market": coin, "kind": "perp", "is_buy": leg["is_buy"], "size": sz,
                      "entry_px": leg["trigger"], "sl": leg["sl"], "tp": leg["tp"]})
    return armed


# ── managing ────────────────────────────────────────────────────────────

def _exit_reason(p, mids, now):
    s, prm, age = p["strategy"], p["params"], (now - p["opened_at"]) / 3600
    if s == "pairs":
        a, b = p["legs"][0], p["legs"][1]
        if a["market"] not in mids or b["market"] not in mids:
            return None
        if p.get("signal_type") == "relative_move":
            g = (math.log(mids[a["market"]] / a["entry_px"]) - math.log(mids[b["market"]] / b["entry_px"]))
            sign = -np.sign(prm["entry"])
            if -sign * g >= abs(prm["sl"] - prm["entry"]):
                return "relative move widened to its stop"
            return "5-day hold complete" if age >= prm.get("hold_h", 120) else None
        spread = math.log(mids[a["market"]]) - prm["beta"] * math.log(mids[b["market"]])
        long_ = p["direction"] == "LONG_SPREAD"
        if (spread >= prm["tp"]) if long_ else (spread <= prm["tp"]):
            return "spread back to its median (target)"
        if (spread <= prm["sl"]) if long_ else (spread >= prm["sl"]):
            return "spread hit its stop"
        return "max hold" if age >= PAIRS_MAX_HOLD_H else None
    if s == "peer_pairs":
        if age >= prm.get("hold_h", peer_pairs.HOLD_H):
            return f"{prm.get('hold_h', peer_pairs.HOLD_H)}h time stop"
        a, b = p["key"].split("/")
        try:
            z_now = peer_pairs.live_z(a, b)
        except Exception:
            return None            # data hiccup: hold; the 8% exchange stops are the backstop
        return None if np.isnan(z_now) else peer_pairs.exit_reason(p.get("signal_type"), prm["z"], z_now)
    if s == "funding_carry":
        if age >= CARRY_MAX_HOLD_H:
            return "max hold (14d)"
        try:
            apy = float(np.mean(data.funding_history(p["key"], hours=24).values)) * 24 * 365
        except Exception:
            return None
        return f"funding normalized ({apy:.1%} APY 24h)" if apy < CARRY_EXIT_APY else None
    if s == "lst_arb":
        lst_pair, perp = p["legs"][0]["market"], p["legs"][1]["market"]
        if lst_pair in mids and perp in mids and mids[lst_pair] / mids[perp] >= prm["fair_ratio"]:
            return "discount closed"
        return "max hold" if age >= prm.get("hold_h", 72) else None
    return None


def _close_package(broker, p, reason, mids, alert):
    errors = []
    for leg in p["legs"]:
        try:
            _close_leg(broker, leg, mids)
        except Exception as e:
            if "no open position" not in str(e):
                errors.append(f"{leg['market']}: {e}")
        if leg["kind"] == "perp":
            _cancel_coin_orders(broker, leg["market"])
    if errors:
        p["status"] = "BROKEN"
        p["close_error"] = "; ".join(errors)
        alert(f"[alt-book] {p['strategy']} {p['key']}: close FAILED ({p['close_error']}) -- retrying every pass")
        return
    p["status"], p["closed_at"], p["close_reason"] = "CLOSED", time.time(), reason
    p["exit_px"] = {leg["market"]: mids.get(leg["market"]) for leg in p["legs"]}
    alert(f"[alt-book] CLOSED {p['strategy']} {p['key']}: {reason}")


def _log_completed_trades(profile):
    """Append newly completed trades (main book + alt packages) to
    <profile>_trades_log.csv (alt_pnl_report.update_ledger). Never raises -- a ledger hiccup must not
    stop position management; unlogged packages are retried next pass."""
    try:
        import alt_pnl_report        # imports this module, so import lazily
        for r in alt_pnl_report.update_ledger(profile):
            print(f"  [ledger] trade logged: {r['book']} {r['strategy']} {r['key']} {r['result']} "
                  f"${r['pnl']:+.2f} ({r['exit_type']})")
    except Exception as e:
        print(f"  [alt] trade ledger update failed, retrying next pass: {e}")


def manage(broker, live, profile="main", alert=print):
    """Every pass: integrity check, strategy exits, vol-breakout OCO state,
    then log any package that has completed to the trade ledger."""
    try:
        _manage(broker, live, profile, alert)
    finally:
        _log_completed_trades(profile)


def _manage(broker, live, profile, alert):
    state = load_state(profile)
    active = [p for p in state["packages"] if p["status"] in ACTIVE]
    if not active:
        return
    positions = broker.get_open_positions()
    mids = broker.get_live_mids()
    now = time.time()
    spot = None
    for p in active:
        tag = f"{p['strategy']} {p['key']}"
        if p["strategy"] in BREAKOUT_STRATEGIES:
            _manage_breakout(broker, p, positions, mids, now, live, alert)
            continue
        reason = "retrying failed close" if p["status"] == "BROKEN" else None
        for leg in p["legs"]:
            if leg["kind"] == "perp":
                pos = positions.get(leg["market"])
                if pos is None or (pos["szi"] > 0) != leg["is_buy"]:
                    reason = reason or f"leg {leg['market']} gone (stopped/liquidated/closed by hand)"
            else:
                if spot is None:
                    spot = broker.get_spot_balances()
                base = broker.register_spot_market(leg["market"])["base"]
                if spot.get(base, 0.0) < 0.5 * leg["size"]:
                    reason = reason or f"spot leg {base} gone"
        reason = reason or _exit_reason(p, mids, now)
        if reason:
            if not live:
                print(f"  [alt][DRY RUN] {tag}: would close -- {reason}")
                continue
            _close_package(broker, p, reason, mids, alert)
    save_state(state, profile)


def _resting_oid(resp):
    try:
        st = resp["response"]["data"]["statuses"][0]
        return (st.get("resting") or {}).get("oid")
    except Exception:
        return None


def _protect_breakout(broker, p, pos, alert):
    """Reduce-only SL + TP for a filled breakout, sized to the actual
    position. Each order is placed once (its oid is kept); p['protected']
    flips True only when both rest. Never raises."""
    coin, name = p["key"], p["strategy"]
    leg = next((l for l in p["legs"] if l["is_buy"] == (p["fill_side"] == "LONG")), None)
    if leg is None:
        return
    closing_is_buy = not leg["is_buy"]
    sz = abs(pos["szi"])
    for key, place, px in (("sl_oid", broker.stop_loss, leg["sl"]), ("tp_oid", broker.take_profit, leg["tp"])):
        if p.get(key):
            continue
        try:
            p[key] = _resting_oid(place(coin, closing_is_buy, sz, px))
        except Exception as e:
            p[key] = None
            print(f"  [alt] {name} {coin}: {key[:2].upper()} placement raised: {e}")
    p["protected"] = bool(p.get("sl_oid") and p.get("tp_oid"))
    if not p["protected"]:
        missing = [k[:2].upper() for k in ("sl_oid", "tp_oid") if not p.get(k)]
        alert(f"[alt-book] {name} {coin}: {p['fill_side']} position has NO {'/'.join(missing)} on the "
              f"exchange yet -- retrying every pass")


def _manage_breakout(broker, p, positions, mids, now, live, alert):
    coin, name = p["key"], p["strategy"]
    pos = positions.get(coin)
    prm = p["params"]
    if p["status"] == "ARMED":
        if pos is not None:
            p["status"], p["filled_at"] = "FILLED", now
            p["fill_side"] = "LONG" if pos["szi"] > 0 else "SHORT"
            if live:   # drop the untriggered opposite stop entry
                for o in broker.get_frontend_open_orders():
                    if o.get("coin") == coin and not o.get("reduceOnly") \
                            and (o.get("side") == "A") == (p["fill_side"] == "LONG"):
                        try:
                            broker.cancel_order(coin, int(o["oid"]))
                        except Exception:
                            pass
            alert(f"[alt-book] {name} {coin}: {p['fill_side']} breakout filled")
            if live:
                _protect_breakout(broker, p, pos, alert)
        elif (now - p["opened_at"]) / 3600 >= prm.get("entry_valid_h", 24):
            if live:
                _cancel_coin_orders(broker, coin)
            p["status"], p["closed_at"], p["close_reason"] = "CLOSED", now, "never triggered"
        return
    if p["status"] == "FILLED":
        if pos is None:
            if live:
                _cancel_coin_orders(broker, coin)
            p["status"], p["closed_at"], p["close_reason"] = "CLOSED", now, "SL/TP hit"
            alert(f"[alt-book] {name} {coin}: closed by its SL/TP")
            return
        if live and not p.get("protected"):
            _protect_breakout(broker, p, pos, alert)   # retried every pass until both are on
        if (now - p["filled_at"]) / 3600 >= prm.get("hold_h", 48):
            if not live:
                print(f"  [alt][DRY RUN] {name} {coin}: would time-stop")
                return
            try:
                broker.market_close(coin)
                _cancel_coin_orders(broker, coin)
                p["status"], p["closed_at"], p["close_reason"] = "CLOSED", now, f"{prm.get('hold_h', 48)}h time stop"
                alert(f"[alt-book] {name} {coin}: {prm.get('hold_h', 48)}h time stop")
            except Exception as e:
                alert(f"[alt-book] {name} {coin}: time-stop close failed ({e}), retrying")
