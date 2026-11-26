"""b10 -- Volatility-targeted time-series momentum (Moskowitz, Ooi & Pedersen 2012,
"Time Series Momentum"; the core of most CTA / managed-futures funds).

Differs from b1 (Donchian): no entry/exit events -- every coin always has a
continuous target position sized by its own risk.

  Signal   s = mean(sign(21d ret), sign(63d ret), sign(126d ret)) in
           {-1, -1/3, +1/3, +1}: agreement across 1, 3 and 6 months.
  Size     notional_i = s * (target_vol / realised 60d vol_i) * equity / N
           target_vol 40%/yr per coin (crypto-scaled), N = coins traded.
           Each coin capped at 50% of equity; book gross capped at 2.5x.
  Trade    daily 00:20 UTC; resize only when the target moves > 30% (band)
           or flips sign. Disaster stop 25% per position.
  Universe 14 liquid majors with >= 140 days of history.

Judge on daily-equity Sharpe and drawdown (it is a portfolio), and on its
correlation with BTC: TSMOM is meant to profit in long bear markets too.
"""
import numpy as np

CONFIG = {"start_equity": 10_000, "cycle": "1d", "cycle_offset_s": 1200, "shadow": False, "score_by": "equity",
          "universe": ["BTC", "ETH", "SOL", "XRP", "BNB", "DOGE", "ADA", "AVAX", "LINK", "LTC", "BCH", "SUI",
                       "HYPE", "TRX"],
          "lookbacks": [21, 63, 126], "vol_n": 60, "target_vol": 0.40, "max_coin_pct": 0.5, "max_gross": 2.5,
          "band": 0.30, "disaster_stop": 0.25}


def target_weights(closes_by_coin, cfg):
    """Pure: {coin: signed weight (fraction of equity)} from daily closes."""
    out = {}
    n = len(closes_by_coin)
    for coin, c in closes_by_coin.items():
        if len(c) < max(cfg["lookbacks"]) + 2:
            continue
        s = np.mean([np.sign(c.iloc[-1] / c.iloc[-1 - L] - 1) for L in cfg["lookbacks"]])
        vol = float(np.log(c).diff().iloc[-cfg["vol_n"]:].std() * np.sqrt(365))
        if s == 0 or not vol > 0:
            continue
        out[coin] = float(np.clip(s * cfg["target_vol"] / vol / n, -cfg["max_coin_pct"], cfg["max_coin_pct"]))
    gross = sum(abs(w) for w in out.values())
    if gross > cfg["max_gross"]:
        out = {k: v * cfg["max_gross"] / gross for k, v in out.items()}
    return out


def on_cycle(ctx):
    cfg = ctx.cfg
    live = set(ctx.hl.perp_ctx())
    closes = {}
    for coin in cfg["universe"]:
        if coin in live:
            d = ctx.hl.candles(coin, "1d", max(cfg["lookbacks"]) + 10)
            if len(d) >= max(cfg["lookbacks"]) + 2:
                closes[coin] = d["c"]
    w = target_weights(closes, cfg)
    eq = ctx.book.equity()
    ctx.log.info("targets: %s", {k: round(v, 3) for k, v in w.items()})
    ctx.portfolio.rebalance(ctx, {k: v * eq for k, v in w.items()}, band=cfg["band"],
                            stop_pct=cfg["disaster_stop"], tag="tsmom",
                            meta={k: {"weight": round(v, 4)} for k, v in w.items()})
