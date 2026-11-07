"""
Manual-trade guard (2026-11-03, user request): "if I manually add a SL/TP,
leave the trade as is, or until 50% loss -- only for manual trades."

A MANUAL trade is an open position this bot did not open: either no open
tracked row in the log at all, or a tracked row with origin == "adopted".
Bot-opened positions -- including ones the user added size to by hand --
are not covered; they keep the bot's normal management, except that a
user-placed SL/TP on one replaces the bot's own (2026-11-06, user request:
"protect the manual adds, however use my TP and SL instead of the bot
one") -- see bot_positions_with_user_exits() and 30_live_executor's
defer_to_user_exits().

Two rules, both applied from 30_live_executor.run_once() every pass
(manage-only passes included):

  1. Hands-off: a manual position with at least one SL/TP the USER placed
     (any resting reduce-only or trigger order whose oid the bot never
     placed) is left exactly as is -- no bot SL/TP stacked on it, no
     re-protection if the user's stop is cancelled while a user TP remains,
     no stop auto-cover for size added later, no profit ratchet. Other
     guards already never force-close adopted positions.
  2. Max loss: a manual position whose ROE (unrealized P&L / margin used --
     the % Hyperliquid's UI shows) reaches -MANUAL_MAX_LOSS_ROE is market-
     closed. This is the ONE automated close allowed on a manual position,
     and it applies whether or not the user set an SL/TP.

A manual position with NO user SL/TP still gets the bot's protective SL/TP
via adopt_unprotected_positions(), exactly as before.

Run directly for a read-only report (never places or cancels anything):
    python manual_trade_guard.py
"""
import pandas as pd

MANUAL_MAX_LOSS_ROE = 0.50   # close a manual position at -50% ROE

_OID_COLS = ("sl_oid", "tp1_oid", "tp2_oid", "tranche2_oid")
_OPEN_STATUSES = ("PENDING", "PLACED", "SL_ONLY", "TP_FAILED")


def _as_oid(v):
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return int(f) if pd.notna(f) else None


def _open_rows(log_df):
    if log_df is None or log_df.empty:
        return pd.DataFrame(columns=["coin"])
    closed = (log_df["closed"].fillna(False).astype(bool) if "closed" in log_df.columns
              else pd.Series(False, index=log_df.index))
    mask = (log_df["mode"] == "LIVE") & log_df["status"].isin(_OPEN_STATUSES) & ~closed
    return log_df[mask].sort_values("timestamp")


def bot_order_oids(log_df, extra_oids=()):
    """Every order id this bot placed, from the log (any row, open or closed)
    plus `extra_oids` (e.g. stop-coverage auto-cover patches). An adopted
    row with no sl1 recorded the USER's own stop in sl_oid
    (adopt_unprotected_positions()' adopt-existing path), so that one is
    not counted as the bot's."""
    oids = {int(o) for o in extra_oids}
    if log_df is None or log_df.empty:
        return oids
    for _, row in log_df.iterrows():
        user_stop_row = row.get("origin") == "adopted" and pd.isna(pd.to_numeric(row.get("sl1"), errors="coerce"))
        for col in _OID_COLS:
            if col == "sl_oid" and user_stop_row:
                continue
            oid = _as_oid(row.get(col))
            if oid is not None:
                oids.add(oid)
    return oids


def manual_positions(log_df, open_positions, exclude_coins=()):
    """{coin: log index of its open adopted row, or None if untracked} for
    every open position the bot did not open. `exclude_coins` are owned by
    another component (Scout, alt-strategy packages, a sibling profile)."""
    latest = {}
    for idx, row in _open_rows(log_df).iterrows():
        latest[row["coin"]] = idx
    out = {}
    for coin in open_positions:
        if coin in exclude_coins:
            continue
        idx = latest.get(coin)
        if idx is None:
            out[coin] = None
        elif log_df.loc[idx].get("origin") == "adopted":
            out[coin] = idx
    return out


def user_exit_orders(coin, frontend_orders, bot_oids):
    """Resting SL/TP orders on `coin` the user placed: reduce-only or trigger
    orders (stops, TPs, reduce-only limits) not in `bot_oids`. Plain limit
    entries/adds don't count."""
    out = []
    for o in frontend_orders or []:
        if o.get("coin") != coin or not (o.get("reduceOnly") or o.get("isTrigger")):
            continue
        # Position TP/SL set from the UI's position panel rests with sz 0 ("close
        # the whole position") -- 2026-11-06, BTC: every such user stop/TP was
        # skipped here, so the bot never saw them and stacked its own.
        if float(o.get("sz", 0) or 0) <= 0 and not o.get("isPositionTpsl"):
            continue
        oid = _as_oid(o.get("oid"))
        if oid is None or oid not in bot_oids:
            out.append(o)
    return out


def bot_positions_with_user_exits(log_df, open_positions, frontend_orders, exclude_coins=(),
                                  extra_bot_oids=()):
    """{coin: [user SL/TP orders]} for BOT-opened positions the user put their
    own SL/TP on. The bot keeps protecting them, but at the user's levels."""
    bot_oids = bot_order_oids(log_df, extra_bot_oids)
    manual = manual_positions(log_df, open_positions, exclude_coins)
    out = {}
    for coin in open_positions:
        if coin in manual or coin in exclude_coins:
            continue
        orders = user_exit_orders(coin, frontend_orders, bot_oids)
        if orders:
            out[coin] = orders
    return out


def hands_off_coins(log_df, open_positions, frontend_orders, exclude_coins=(), extra_bot_oids=()):
    """Manual positions with a user-placed SL/TP -> the bot leaves them as is."""
    bot_oids = bot_order_oids(log_df, extra_bot_oids)
    return {coin for coin in manual_positions(log_df, open_positions, exclude_coins)
            if user_exit_orders(coin, frontend_orders, bot_oids)}


def roe(pos):
    margin = pos.get("margin_used") or 0.0
    return (pos.get("unrealized_pnl", 0.0) / margin) if margin > 0 else None


def enforce_max_loss(broker, log_df, open_positions, frontend_orders, manual, live, alert,
                     finalize, max_loss_roe=MANUAL_MAX_LOSS_ROE):
    """Market-close every manual position at or past -max_loss_roe ROE, then
    cancel its reduce-only/trigger orders (now dead; plain limit adds are
    left for the user and called out in the alert). `finalize(log_df, idx,
    coin, reason)` books the close on the position's log row. Returns
    (log_df, [closed coins]). Never raises."""
    closed = []
    for coin, idx in manual.items():
        pos = open_positions.get(coin)
        r = roe(pos) if pos else None
        if r is None or r > -max_loss_roe:
            continue
        reason = (f"manual-trade max loss: ROE {r:.1%} <= -{max_loss_roe:.0%} "
                  f"(pnl ${pos.get('unrealized_pnl', 0):.2f})")
        if not live:
            print(f"  [DRY RUN] {coin}: {reason} -- would market-close now, no order sent.")
            continue
        try:
            broker.market_close(coin)
        except Exception as e:
            print(f"  !! {coin}: {reason} but CLOSE FAILED: {e} -- still open, retrying next cycle.")
            alert(f"URGENT: {coin} manual position hit the -{max_loss_roe:.0%} ROE max loss but the "
                  f"close FAILED: {e} -- still open, retrying next cycle.")
            continue
        leftover = []
        for o in frontend_orders or []:
            if o.get("coin") != coin or o.get("oid") is None:
                continue
            if o.get("reduceOnly") or o.get("isTrigger"):
                try:
                    broker.cancel_order(coin, int(o["oid"]))
                except Exception:
                    pass   # already gone/triggered -- harmless
            else:
                leftover.append(o)
        if idx is not None:
            log_df = finalize(log_df, idx, coin, reason)
        note = (f" {len(leftover)} non-reduce-only limit order(s) on {coin} left resting -- "
                f"cancel them if you don't want to re-enter." if leftover else "")
        print(f"  !! {coin}: {reason} -- position closed.{note}")
        alert(f"{coin}: manual position closed at the -{max_loss_roe:.0%} ROE max loss "
              f"(ROE {r:.1%}, pnl ${pos.get('unrealized_pnl', 0):.2f}).{note}")
        closed.append(coin)
    return log_df, closed


def _report():
    import importlib
    from hyperliquid_broker import HyperliquidBroker
    ex = importlib.import_module("30_live_executor")
    broker = HyperliquidBroker(profile="main")
    log_df = ex._load_log()
    positions = broker.get_open_positions()
    orders = broker.get_frontend_open_orders()
    exclude = ex._load_scout_owned_coins("main") | ex.alt_executor.owned_coins("main")
    manual = manual_positions(log_df, positions, exclude)
    bot_oids = bot_order_oids(log_df, ex._stop_coverage_patch_oids())
    if not manual:
        print("No manual positions open.")
        return
    for coin in sorted(manual):
        pos = positions[coin]
        user = user_exit_orders(coin, orders, bot_oids)
        r = roe(pos)
        mode = "HANDS-OFF (your SL/TP)" if user else "bot-protected (no SL/TP of yours)"
        levels = ", ".join(f"{o.get('orderType')} @ {o.get('triggerPx') or o.get('limitPx')}" for o in user)
        print(f"{coin:>10} {pos['side']:<5} ROE {r:+.1%} (closes at -{MANUAL_MAX_LOSS_ROE:.0%})  "
              f"{mode}{'  [' + levels + ']' if levels else ''}" if r is not None else
              f"{coin:>10} {pos['side']:<5} ROE n/a  {mode}")


if __name__ == "__main__":
    _report()
