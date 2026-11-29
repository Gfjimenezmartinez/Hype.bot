"""b120 -- RISK PARITY across BTC, ETH, SOL and PAXG (gold) (port of the main bot's 13_portfolio_optimizer,
2026-11-29). Portfolio bot, weekly.

  Covariance  Ledoit-Wolf shrinkage of the last 180 daily log returns (sklearn), as script 13.
  Weights     equal risk contribution (each asset adds the same share of portfolio variance), long only,
              by the fixed-point iteration w_i proportional to 1 / (Sigma w)_i.
  Leverage    scaled so the portfolio's expected vol is 30%/yr, gross capped at 1.5x equity.
  Rebalance   Mondays 00:xx UTC (and on the first run); 20% band; 25% disaster stop per position.
The lab's first bot to hold gold as a diversifier (PAXG's daily correlation with BTC is ~0.4).
A long-beta book on purpose: the alpha book hedges BTC out when it allocates.
Replay (research/ports/batch2_replay.py b120, Binance daily 2022+, PAXG from 2025-09 once it has 180
days): 14.1%/yr at 31.5% vol, Sharpe 0.45, max drawdown -41%, vs equal weight 19.3% / 62.6% / 0.31 / -79%
and BTC 17.9% / 50.4% / 0.35 / -67%. Halves: Sharpe 0.83 then 0.08.
"""
import numpy as np
import pandas as pd

TAG = "risk_parity"
CONFIG = {"start_equity": 10_000, "cycle": "1d", "cycle_offset_s": 900, "shadow": False, "score_by": "equity",
          "coins": ["BTC", "ETH", "SOL", "PAXG"], "lookback_d": 180, "target_vol": 0.30, "max_gross": 1.5,
          "band": 0.20, "disaster_stop": 0.25, "rebalance_weekday": 0}


def erc_weights(cov, iters=2000):
    """Long-only equal-risk-contribution weights (sum 1)."""
    n = len(cov)
    w = np.ones(n) / n
    for _ in range(iters):
        w_new = 1.0 / np.maximum(cov @ w, 1e-12)
        w_new /= w_new.sum()
        if np.abs(w_new - w).max() < 1e-12:
            return w_new
        w = 0.5 * w + 0.5 * w_new
    return w


def weights(rets, cfg):
    """{coin: fraction of equity} from a DataFrame of daily log returns."""
    from sklearn.covariance import LedoitWolf
    x = rets.dropna().iloc[-cfg["lookback_d"]:]
    if len(x) < 60:
        return {}
    cov = LedoitWolf().fit(x.values).covariance_ * 365
    w = erc_weights(cov)
    vol = float(np.sqrt(w @ cov @ w))
    lev = min(cfg["target_vol"] / vol if vol > 0 else 0.0, cfg["max_gross"])
    return {c: float(wi * lev) for c, wi in zip(x.columns, w)}


def on_cycle(ctx):
    cfg = ctx.cfg
    if pd.Timestamp(ctx.now).weekday() != cfg["rebalance_weekday"] and ctx.state.get("last_rebalance"):
        return
    closes = {}
    for c in cfg["coins"]:
        d = ctx.candles(c, "1d", cfg["lookback_d"] + 10)
        if len(d) >= 60:
            closes[c] = d["c"]
    w = weights(np.log(pd.DataFrame(closes)).diff(), cfg)
    if not w:
        return
    eq = ctx.book.equity()
    tg = {c: v * eq for c, v in w.items()}
    ctx.portfolio.rebalance(ctx, tg, band=cfg["band"], stop_pct=cfg["disaster_stop"], tag=TAG,
                            meta={c: {"weight": round(v, 3)} for c, v in w.items()})
    ctx.state["last_rebalance"] = str(ctx.now)
    ctx.log.info("REBALANCE weights %s", {c: round(v, 3) for c, v in w.items()})
