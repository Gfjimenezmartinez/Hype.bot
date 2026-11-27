"""b18 -- Funding-crowding fade, per coin vs its OWN history (hourly).

Idea (untested before launch -- this bot is the test): when a coin's funding
jumps far above its own recent norm, positioning has suddenly crowded to one
side; crowded positioning tends to unwind against the crowd. The parent's
squeeze guard treats extreme-negative funding as a short-squeeze risk; this
is the directional bet on it, both ways.

  Crowding  c = mean of the last 8 hourly funding prints; history = the 480
            prints before those (20 days). z = (c - mean_hist) / std_hist.
  Entry     a FRESH cross on this hour: z >= +3 with c > 0 -> SHORT (longs
            crowded and paying); z <= -3 with c < 0 -> LONG (shorts crowded).
  Exit      48h time stop. Disaster stop 3 x ATR(14, 1h) = 1R.
  Size      1% equity risk x optimal control, max 5 open, 40 most liquid perps.
Different from b12 (ranks coins by funding LEVEL and collects it, held daily):
this reacts to a sudden CHANGE vs the coin's own history and bets on price.
"""
import numpy as np

CONFIG = {"start_equity": 10_000, "cycle": "1h", "cycle_offset_s": 105,
          "top_n": 40, "min_day_vlm": 3_000_000, "recent_h": 8, "hist_h": 480, "z_entry": 3.0,
          "hold_h": 48, "atr_n": 14, "atr_mult": 3.0, "risk_pct": 0.01, "max_open": 5}


def crowding_z(rates, recent_h=8, hist_h=480):
    """Pure: (z, recent_mean) from hourly funding rates (oldest first), or None."""
    rates = np.asarray(rates, float)
    if len(rates) < recent_h + hist_h // 2:
        return None
    recent, hist = rates[-recent_h:], rates[-recent_h - hist_h:-recent_h]
    sd = float(np.std(hist, ddof=1))
    if not sd > 0:
        return None
    c = float(recent.mean())
    return (c - float(hist.mean())) / sd, c


def side_for(z, c, z_entry):
    if z >= z_entry and c > 0:
        return -1
    if z <= -z_entry and c < 0:
        return 1
    return 0


def on_cycle(ctx):
    cfg, book = ctx.cfg, ctx.book
    prev = ctx.state.setdefault("prev_side", {})
    start = ctx.hl.now_ms() - (cfg["recent_h"] + cfg["hist_h"] + 2) * 3_600_000
    prices = ctx.hl.mids()
    for coin in ctx.hl.liquid_perps(cfg["min_day_vlm"], cfg["top_n"]):
        try:
            rates = [r for _, r in ctx.hl.funding_history(coin, start)]
        except Exception as e:
            ctx.log.warning("skip %s funding: %s", coin, e)
            continue
        zc = crowding_z(rates, cfg["recent_h"], cfg["hist_h"])
        if zc is None:
            continue
        z, c = zc
        side = side_for(z, c, cfg["z_entry"])
        fresh = side != 0 and prev.get(coin, 0) != side
        prev[coin] = side
        if not fresh:
            continue
        main_ok = len(book.positions) < cfg["max_open"] and not book.holds(coin)
        if not main_ok and (ctx.shadow is None or ctx.shadow.holds(coin)):
            continue
        df = ctx.candles(coin, "1h", cfg["atr_n"] + 20)
        px = prices.get(coin)
        if len(df) < cfg["atr_n"] + 2 or not px:
            continue
        a = float(ctx.ind.atr(df, cfg["atr_n"]).iloc[-1])
        if not a > 0:
            continue
        stop = px - side * cfg["atr_mult"] * a
        m, s = ctx.emit(coin, side, px, stop, cfg["risk_pct"], time_stop_h=cfg["hold_h"], tag="crowding_fade",
                        meta={"funding_z": round(z, 2), "funding_8h_apy": round(c * 24 * 365, 4)}, main=main_ok)
        ctx.log.info("SIGNAL %s %s funding z=%.1f (8h APY %.0f%%) px=%.6g stop=%.6g main=%s shadow=%s",
                     "LONG" if side > 0 else "SHORT", coin, z, c * 24 * 365 * 100, px, stop, bool(m), bool(s))
