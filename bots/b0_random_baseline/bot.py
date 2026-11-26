"""b0 -- Random-entry control (the null hypothesis).

Every 4h, with probability 50%, open one position on a random coin from the
majors list in a random direction. Stop 1.5 x ATR(14) on 4h bars, target 2R,
48h time stop, 1% equity risk, at most 3 open.

Why it exists: it has no edge by construction, so its expected result is
"minus costs". A strategy bot only shows skill if it beats THIS bot under the
same fees, slippage, funding and exit mechanics -- not merely if it is green
over a few weeks of a rising market. The RNG is seeded from the bar time, so
every decision is reproducible.
"""
import random

CONFIG = {"start_equity": 10_000, "cycle": "4h", "cycle_offset_s": 90,
          "universe": ["BTC", "ETH", "SOL", "XRP", "BNB", "DOGE", "ADA", "AVAX", "LINK", "LTC", "BCH", "SUI",
                       "HYPE", "TRX", "DOT", "NEAR", "AAVE", "UNI"],
          "p_trade": 0.5, "max_open": 3, "risk_pct": 0.01, "atr_mult": 1.5, "target_r": 2.0, "hold_h": 48,
          "seed": 20261125}


def on_cycle(ctx):
    cfg, book = ctx.cfg, ctx.book
    live = set(ctx.hl.perp_ctx())
    coins = [c for c in cfg["universe"] if c in live and not book.holds(c)]   # same draw as before shadow existed
    rng = random.Random(f"{cfg['seed']}-{ctx.state.get('_last_cycle', 0) + 1}")
    if not coins or rng.random() >= cfg["p_trade"]:
        return
    coin, side = rng.choice(sorted(coins)), rng.choice([1, -1])
    main_ok = len(book.positions) < cfg["max_open"]
    df = ctx.candles(coin, "4h", 60)
    if len(df) < 20:
        return
    a = float(ctx.ind.atr(df).iloc[-1])
    px = ctx.hl.mids().get(coin)
    if not (a > 0 and px):
        return
    stop = px - side * cfg["atr_mult"] * a
    target = px + side * cfg["target_r"] * cfg["atr_mult"] * a
    m, s = ctx.emit(coin, side, px, stop, cfg["risk_pct"], target=target, time_stop_h=cfg["hold_h"], tag="random",
                    main=main_ok)
    ctx.log.info("SIGNAL %s %s px=%.6g stop=%.6g tgt=%.6g main=%s shadow=%s", "LONG" if side > 0 else "SHORT",
                 coin, px, stop, target, bool(m), bool(s))
