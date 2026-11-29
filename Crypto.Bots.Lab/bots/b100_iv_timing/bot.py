"""b100 -- IMPLIED-VOL TIMING on BTC and ETH (port of the main bot's factor_study 'timing' test,
2026-11-29). The only use of the options/implied-vol math on a perps-only venue.

Weekly, at Monday's daily close (00:xx UTC Tuesday), per coin:
  spread    Deribit DVOL (30-day implied vol index, public API) minus RV30 (sqrt(365 x mean of the
            last 30 squared daily log returns))
  tercile   of the spread against its previous 365 days (causal)
  trade     top tercile (implied vol rich vs realised) -> LONG; bottom tercile -> SHORT; middle ->
            nothing. The sign was chosen on the first half of the replay and judged on the second.
  exit      7-day time stop (166h, so it is closed before the next Tuesday's decision); disaster stop 3 x ATR(14, daily); 1% risk x control.
Evidence (research/ports/iv_timing_replay.py, Binance daily + Deribit DVOL 2021+, 331 weekly
trades): +0.01% per trade after costs (t 0.02); second half +0.08% (t 0.12). No edge -- a
data-collection bot, kept because nothing else in the lab uses implied volatility.
"""
import time

import numpy as np
import pandas as pd

TAG = "iv_timing"
URL = "https://www.deribit.com/api/v2/public/get_volatility_index_data"
CONFIG = {"start_equity": 10_000, "cycle": "1d", "cycle_offset_s": 840, "coins": ["BTC", "ETH"],
          "history_d": 700, "terc_window": 365, "terc_min": 180, "hold_h": 166, "atr_mult": 3.0,
          "risk_pct": 0.01}


def dvol(currency, days=700):
    import requests
    end, out = int(time.time() * 1000), []
    start = end - days * 86400_000
    while end:
        r = requests.get(URL, params={"currency": currency, "start_timestamp": start, "end_timestamp": end,
                                      "resolution": "1D"}, timeout=30, headers={"User-Agent": "research-client"})
        r.raise_for_status()
        res = r.json()["result"]
        out += res["data"]
        end = res.get("continuation")
    s = pd.DataFrame(out).drop_duplicates(0).set_index(0)[4].sort_index() / 100
    s.index = pd.to_datetime(s.index, unit="ms").floor("D")
    return s


def tercile(close, iv, cfg):
    """+1 / -1 / 0 for the LAST closed day, from closes and DVOL on the same daily index."""
    r = np.log(close).diff()
    rv30 = np.sqrt((r ** 2).rolling(30).mean() * 365)
    sp = iv.reindex(close.index).ffill() - rv30
    lo = sp.rolling(cfg["terc_window"], min_periods=cfg["terc_min"]).quantile(1 / 3).shift(1)
    hi = sp.rolling(cfg["terc_window"], min_periods=cfg["terc_min"]).quantile(2 / 3).shift(1)
    x, l, h = sp.iloc[-1], lo.iloc[-1], hi.iloc[-1]
    if not (np.isfinite(x) and np.isfinite(l) and np.isfinite(h)):
        return 0, x
    return (1 if x >= h else -1 if x <= l else 0), float(x)


def on_cycle(ctx):
    cfg, book = ctx.cfg, ctx.book
    prices = ctx.hl.mids()
    for coin in cfg["coins"]:
        d = ctx.candles(coin, "1d", cfg["history_d"])
        if d.empty or d.index[-1].weekday() != 0 or book.holds(coin):      # Monday's close only
            continue
        try:
            iv = dvol(coin, cfg["history_d"])
        except Exception as e:
            ctx.log.warning("DVOL %s unavailable (%s); no trade", coin, e)
            continue
        side, spread = tercile(d["c"], iv, cfg)
        px = prices.get(coin)
        if not side or not px:
            ctx.log.info("%s IV-RV spread %.3f: middle tercile, no trade", coin, spread)
            continue
        tr = pd.concat([d["h"] - d["l"], (d["h"] - d["c"].shift()).abs(), (d["l"] - d["c"].shift()).abs()], axis=1).max(axis=1)
        atr = float(tr.rolling(14).mean().iloc[-1])
        ctx.emit(coin, side, px, px - side * cfg["atr_mult"] * atr, cfg["risk_pct"], time_stop_h=cfg["hold_h"],
                 tag=TAG, meta={"iv_minus_rv30": round(spread, 4)})
        ctx.log.info("SIGNAL %s %s IV-RV spread %.3f", "LONG" if side > 0 else "SHORT", coin, spread)
