"""Anti-bots (added 2026-11-29): run a parent bot's own code with every trade MIRRORED.

The parent's on_cycle runs unchanged, but its ctx.emit is replaced:
  side    flipped (LONG <-> SHORT)
  stop    the parent's TARGET (where the parent would have won, the anti-bot loses);
          if the parent has no target, the same distance as the parent's stop, other side
  target  the parent's STOP
  time    the parent's time stop, unchanged; tag prefixed "anti_"
Sizing is the lab's usual 1% risk at the anti-bot's own stop. The parent's manage() (stop
moves) is NOT run: those rules are written for the parent's direction.
A mirrored trade pays the same fees and slippage, so it only wins if the parent's losses
come from a wrong signal rather than from costs.
"""
import importlib.util
import os

BOTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "bots")


def load_parent(name):
    spec = importlib.util.spec_from_file_location(f"{name}_for_anti", os.path.join(BOTS, name, "bot.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def mirror(side, px, stop, target):
    """(side, stop, target) of the mirrored trade."""
    new_stop = target if target is not None else px + side * abs(px - stop)
    return -side, new_stop, stop


class Mirrored:
    """The bot context with emit() mirrored; everything else passes through."""

    def __init__(self, ctx):
        self._ctx = ctx

    def __getattr__(self, name):
        return getattr(self._ctx, name)

    def emit(self, coin, side, px, stop, risk_pct, target=None, tag="", meta=None, **kw):
        s, st, tg = mirror(side, px, stop, target)
        meta = dict(meta or {}, parent_side=side, parent_stop=stop, parent_target=target)
        return self._ctx.emit(coin, s, px, st, risk_pct, target=tg, tag="anti_" + (tag or ""), meta=meta, **kw)


def make(parent_name):
    """(CONFIG, on_cycle) for an anti-bot of `parent_name`."""
    parent = load_parent(parent_name)

    def on_cycle(ctx):
        parent.on_cycle(Mirrored(ctx))
    return dict(parent.CONFIG), on_cycle, parent
