"""b74 -- b44 (Donchian trend + one add-on to winners), but NO NEW ENTRIES IN A BEAR MARKET
(forward test, 2026-11-29).

Everything is b44's own code -- entry, stop, channel exit, add-on, size -- imported from its
file, so the two cannot drift apart. Only change: on a day when BTC's last daily close is more
than 10% below its close 30 days earlier, new entries are skipped. Open positions keep being
managed exactly as in b44 (channel exit, stop ratchet, and the day-10 add-on to a winner).

Why (research/firm_map/firm_map.py and research/bear/bear_study.py, 2026-11-29):
  * The alpha book earns +7.5%/yr (t 0.46) on bear days vs +28% in chop; the Donchian family
    loses there (b1 -29%/yr, b44 -29%/yr on bear days).
  * b44's replayed shadow trades by entry regime (Binance 2022-26): bear-day entries -0.078R
    (155 trades) vs +0.214R (896) otherwise; bear entries negative in 4 of 5 years (2022 -0.12,
    2023 -0.15, 2024 -0.34, 2025 -0.05) but POSITIVE in 2026 (+0.27, 23 trades). b1 the same;
    Hyperliquid replay: b1 bear entries -0.23R (only 6).
  * Dedicated bear rules (rally fade, breakdown short, crowded-short squeeze) had no BTC-hedged
    alpha (q 0.56 for all three) -- so the fix is to stand aside, not to add a bear bot.
  Caveat: this gate was found by LOOKING at the data, not fixed beforehand; it is a forward test.
Compare against b44 (and b1): same signals, minus the bear-day entries.
"""
import importlib.util
import os

_B44 = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "b44_donchian_pyramid", "bot.py")
_spec = importlib.util.spec_from_file_location("b44_for_b74", _B44)
b44 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(b44)

CONFIG = dict(b44.CONFIG, bear_lookback_d=30, bear_threshold=-0.10)
signal, exit_level, maybe_add, n_parents = b44.signal, b44.exit_level, b44.maybe_add, b44.n_parents


def is_bear(btc_daily, cfg):
    """BTC's last closed daily close vs the close bear_lookback_d days earlier."""
    c = btc_daily["c"]
    n = cfg["bear_lookback_d"]
    if len(c) < n + 1:
        return False
    return bool(c.iloc[-1] / c.iloc[-1 - n] - 1 < cfg["bear_threshold"])


class _NoNewEntries:
    """The bot context with emit() switched off: b44's code runs unchanged, but cannot open."""

    def __init__(self, ctx):
        self._ctx = ctx

    def __getattr__(self, name):
        return getattr(self._ctx, name)

    def emit(self, coin, side, *a, **k):
        self._ctx.log.info("BEAR: skipped %s %s entry (BTC > %.0f%% below its close %d days ago)",
                           "LONG" if side > 0 else "SHORT", coin, -100 * self._ctx.cfg["bear_threshold"],
                           self._ctx.cfg["bear_lookback_d"])
        return None, None


def on_cycle(ctx):
    btc = ctx.candles("BTC", "1d", ctx.cfg["bear_lookback_d"] + 5)
    bear = is_bear(btc, ctx.cfg) if len(btc) else False
    ctx.state["bear"] = bear
    b44.on_cycle(_NoNewEntries(ctx) if bear else ctx)
