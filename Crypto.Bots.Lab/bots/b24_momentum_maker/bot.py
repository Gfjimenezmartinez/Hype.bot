"""b24 -- b7's momentum signals with MAKER-FIRST execution (edge #2, docs/EDGE_RESEARCH_PLAN.md).

The A/B test of execution: same universe, same signals, stops, targets and sizing as b7 --
imported from b7's own file, so the two can't drift apart -- only HOW it gets filled
differs. Running next to b7 measures what execution is worth, net of adverse selection.

  Entry   instead of taking at mid+2bp with a 4.5bp taker fee, rest a limit OFFSET_BP
          better than the signal's mid. It fills only if a later 1m bar trades strictly
          THROUGH the limit (a touch may leave us in the queue): fill at the limit, 1.5bp
          maker fee. Not filled within WAIT_MIN -> chase as taker at the then-current mid.
          Chosen before launch from research/edge/execution_study.py (2026-11-27, 281 lab
          signals): 5bp / 15min saved +6.9bp per trade with an 83% fill rate; the 10bp
          offset scored slightly higher but fills less, so the sturdier setting is used.
  Exit    targets rest as maker limits (fill only on a trade-through); stops and time
          stops stay taker -- exactly as a real exchange would treat them.
Pending orders live in state, so a restart doesn't lose them.
"""
import importlib.util
import os

import pandas as pd

_B7 = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "b7_momentum", "bot.py")
_spec = importlib.util.spec_from_file_location("b7_for_b24", _B7)
b7 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(b7)

OFFSET_BP, WAIT_MIN = 5.0, 15
CONFIG = dict(b7.CONFIG, offset_bp=OFFSET_BP, wait_min=WAIT_MIN)


def limit_price(px, side, offset_bp):
    return px * (1 - side * offset_bp / 1e4)


def trade_through(bars, side, limit):
    """First bar (opening after placement) whose range goes strictly through the limit."""
    hit = bars["l"] < limit if side > 0 else bars["h"] > limit
    return bars.index[hit.values][0] if hit.any() else None


class _DeferCtx:
    """b7's ctx with emit() replaced: the signal becomes a pending limit order."""

    def __init__(self, ctx):
        self._ctx = ctx

    def __getattr__(self, k):
        return getattr(self._ctx, k)

    def emit(self, coin, side, px, stop, risk_pct, target=None, time_stop_h=None, tag="", meta=None,
             main=True, shadow=None, **_):
        pend = self._ctx.state.setdefault("pending", [])
        if any(o["coin"] == coin for o in pend):
            return None, None
        pend.append({"coin": coin, "side": side, "px": px, "stop": stop, "risk_pct": risk_pct, "target": target,
                     "time_stop_h": time_stop_h, "tag": tag, "meta": meta or {}, "main": bool(main),
                     "limit": limit_price(px, side, self._ctx.cfg["offset_bp"]),
                     "placed": self._ctx.now.isoformat()})
        self._ctx.log.info("LIMIT %s %s @ %.6g (mid %.6g, -%gbp), wait %d min", "LONG" if side > 0 else "SHORT",
                           coin, pend[-1]["limit"], px, self._ctx.cfg["offset_bp"], self._ctx.cfg["wait_min"])
        return None, None


def on_cycle(ctx):
    b7.on_cycle(_DeferCtx(ctx))


def _fill(ctx, o, fill_px, fee_rate, how):
    meta = dict(o["meta"], exec=how, limit=round(o["limit"], 10), signal_mid=o["px"], maker_target=True)
    # the shift between the signal mid and the fill moves the stop/target with it, so a
    # maker fill gets the same stop DISTANCE as b7 would have had
    shift = fill_px - o["px"]
    stop = o["stop"] + shift if o["stop"] else None
    tgt = o["target"] + shift if o["target"] else None
    main_ok = o["main"] and len(ctx.book.positions) < ctx.cfg["max_open"] and not ctx.book.holds(o["coin"])
    m, s = ctx.emit(o["coin"], o["side"], fill_px, stop, o["risk_pct"], target=tgt, time_stop_h=o["time_stop_h"],
                    tag=o["tag"], meta=meta, main=main_ok, fill_px=fill_px if fee_rate else None, fee_rate=fee_rate)
    ctx.log.info("FILL %s %s %s @ %.6g main=%s shadow=%s", how, "LONG" if o["side"] > 0 else "SHORT", o["coin"],
                 fill_px, bool(m), bool(s))


def manage(ctx):
    from core.paper import PERP_MAKER
    b7.manage(ctx)                                    # same profit lock as b7
    pend = ctx.state.get("pending", [])
    keep = []
    for o in pend:
        placed = pd.Timestamp(o["placed"])
        try:
            bars = ctx.hl.candles_since(o["coin"], "1m", int(placed.value // 1_000_000))
        except Exception:
            keep.append(o)                            # data hiccup: try again next check
            continue
        bars = bars[bars.index >= placed.ceil("min")]                 # bars opening AFTER placement
        done = bars[bars.index + pd.Timedelta(minutes=1) <= pd.Timestamp(ctx.now)]   # closed bars only
        window = done[done.index < placed.ceil("min") + pd.Timedelta(minutes=ctx.cfg["wait_min"])]
        if trade_through(window, o["side"], o["limit"]) is not None:
            _fill(ctx, o, o["limit"], PERP_MAKER, "maker")
        elif pd.Timestamp(ctx.now) - placed >= pd.Timedelta(minutes=ctx.cfg["wait_min"]):
            px = ctx.hl.mids(ttl_s=5).get(o["coin"])
            if px:
                _fill(ctx, o, px, None, "chase")      # taker at mid + slippage, like b7
        else:
            keep.append(o)
    ctx.state["pending"] = keep
