"""Chart tools from the CryptoCartel guidebook (2018, user's Downloads/cryptobible.pdf), made exact.

All functions read CLOSED bars only (a DataFrame with o/h/l/c/v columns) and never look
ahead: a swing point needs `k` bars after it before it exists.

  guppy(df)              Guppy Multiple Moving Average (pp. 67-93): trader EMAs 3,5,8,10,12,15
                         and investor EMAs 30,35,40,45,50,60.
  countback_line(...)    Guppy Countback Line (pp. 94-95): start at the swing-high candle (long
                         exit), move left to the next candle with a LOWER low, three times
                         (equal lows count once); that low is the stop. Mirror for shorts.
  swings(df, k)          Fractal swing highs/lows (higher-highs/higher-lows, Price Action pp. 30-35).
  order_blocks(df, ...)  "Magic rectangles" (pp. 44-49): the last opposite candle before a move
                         that breaks market structure (closes beyond the last swing high/low).
"""
import numpy as np
import pandas as pd

from core.indicators import ema

TRADER = (3, 5, 8, 10, 12, 15)
INVESTOR = (30, 35, 40, 45, 50, 60)


def guppy(df):
    """DataFrame of the 12 EMAs (columns t3..t15, i30..i60) plus group summaries:
    t_min/t_max/t_mean, i_min/i_max/i_mean, spread (all 12, as a fraction of price)."""
    c = df["c"].astype(float)
    g = pd.DataFrame(index=df.index)
    for n in TRADER:
        g[f"t{n}"] = ema(c, n)
    for n in INVESTOR:
        g[f"i{n}"] = ema(c, n)
    t, i = g[[f"t{n}" for n in TRADER]], g[[f"i{n}" for n in INVESTOR]]
    g["t_min"], g["t_max"], g["t_mean"] = t.min(axis=1), t.max(axis=1), t.mean(axis=1)
    g["i_min"], g["i_max"], g["i_mean"] = i.min(axis=1), i.max(axis=1), i.mean(axis=1)
    g["spread"] = (pd.concat([t, i], axis=1).max(axis=1) - pd.concat([t, i], axis=1).min(axis=1)) / c
    g["i_spread"] = (i.max(axis=1) - i.min(axis=1)) / c
    return g


def investors_ordered(g, side, row=-1):
    """Investor EMAs fanned in trend order: 30 > 35 > ... > 60 for longs (mirror for shorts)."""
    vals = [g[f"i{n}"].iloc[row] for n in INVESTOR]
    if any(not np.isfinite(v) for v in vals):
        return False
    return all((a - b) * side > 0 for a, b in zip(vals, vals[1:]))


def countback_line(df, side, lookback=20, steps=3):
    """Countback Line stop for an open trade (book p. 94).
    Long: start at the highest-high candle of the last `lookback` bars, step left to the next
    candle whose LOW is lower than the current reference low, `steps` times; return that low.
    Short: mirror (lowest-low candle, step left to higher highs, return that high).
    None if there are not enough bars to complete the count."""
    d = df.iloc[-lookback:]
    if len(d) < steps + 1:
        return None
    if side > 0:
        start = int(np.argmax(d["h"].values))
        ref = float(d["l"].iloc[start])
        n = 0
        for j in range(start - 1, -1, -1):
            lo = float(d["l"].iloc[j])
            if lo < ref:                                   # equal lows are ignored (count once)
                ref, n = lo, n + 1
                if n == steps:
                    return ref
        return None
    start = int(np.argmin(d["l"].values))
    ref = float(d["h"].iloc[start])
    n = 0
    for j in range(start - 1, -1, -1):
        hi = float(d["h"].iloc[j])
        if hi > ref:
            ref, n = hi, n + 1
            if n == steps:
                return ref
    return None


def swings(df, k=2):
    """Confirmed fractal swings: lists of (bar position, price). A swing high at i has a high
    above the k bars before it and at least the k bars after it (mirror for lows)."""
    h, l = df["h"].values, df["l"].values
    highs, lows = [], []
    for i in range(k, len(df) - k):
        if h[i] > h[i - k:i].max() and h[i] >= h[i + 1:i + k + 1].max():
            highs.append((i, float(h[i])))
        if l[i] < l[i - k:i].min() and l[i] <= l[i + 1:i + k + 1].min():
            lows.append((i, float(l[i])))
    return highs, lows


def structure(df, k=2):
    """+1 if the last two swing highs AND the last two swing lows are rising (higher highs,
    higher lows), -1 if both are falling, else 0 (book pp. 31-32)."""
    hs, ls = swings(df, k)
    if len(hs) < 2 or len(ls) < 2:
        return 0
    if hs[-1][1] > hs[-2][1] and ls[-1][1] > ls[-2][1]:
        return 1
    if hs[-1][1] < hs[-2][1] and ls[-1][1] < ls[-2][1]:
        return -1
    return 0


def order_blocks(df, k=2, max_back=6):
    """Every order block ("magic rectangle") in df, oldest first. Each is a dict:
      side   +1 bullish (zone below, expected support) / -1 bearish
      lo/hi  the zone: the range of the last opposite-colour candle before the impulse
      ob     bar position of that candle;  bos  bar position of the break of structure
      leg_extreme  the high (bullish) / low (bearish) reached between the break and now
    Bullish: a bar CLOSES above the most recent confirmed swing high (first close above it);
    the impulse low is the lowest low between that swing high and the break; the block is
    the last down candle (c < o) at or before the impulse low, at most `max_back` bars back."""
    o, h, l, c = (df[x].values.astype(float) for x in ("o", "h", "l", "c"))
    hs, ls = swings(df, k)
    out = []
    for side, sw in ((1, hs), (-1, ls)):
        for si, (pos, level) in enumerate(sw):
            nxt = sw[si + 1][0] if si + 1 < len(sw) else len(df)
            for b in range(pos + k + 1, min(nxt + k + 1, len(df))):
                if (c[b] - level) * side > 0:              # first close beyond the swing level
                    seg = slice(pos, b + 1)
                    m = pos + int(np.argmin(l[seg]) if side > 0 else np.argmax(h[seg]))
                    ob = None
                    for j in range(m, max(-1, m - max_back - 1), -1):
                        if (c[j] - o[j]) * side < 0:        # opposite-colour candle
                            ob = j
                            break
                    if ob is not None:
                        out.append({"side": side, "lo": float(l[ob]), "hi": float(h[ob]), "ob": ob, "bos": b,
                                    "leg_extreme": float((h[b:].max() if side > 0 else l[b:].min()))})
                    break
    out.sort(key=lambda z: z["bos"])
    return out


def first_touch(df, zone, after):
    """Position of the first bar after `after` that trades into the zone (bullish: low <= hi;
    bearish: high >= lo), or None."""
    h, l = df["h"].values, df["l"].values
    for t in range(after + 1, len(df)):
        if (zone["side"] > 0 and l[t] <= zone["hi"]) or (zone["side"] < 0 and h[t] >= zone["lo"]):
            return t
    return None


def manage_open(ctx, coin, df, cfg, exit_now=None):
    """Shared exit handling for the guidebook bots, every book (main + shadow):
    `exit_now(side) -> reason or None` closes the position at the market; otherwise the stop
    trails to the Countback Line (only ever tightened -- book p. 94)."""
    px = ctx.hl.mids().get(coin)
    for bk in ctx.books():
        for p in bk.open_positions(coin=coin):
            reason = exit_now(p.side) if exit_now else None
            if reason:
                bk.close(p, ctx.now, reason, ref_px=px)
                ctx.log.info("EXIT [%s] %s %s: %s", bk.bot, p.direction, coin, reason)
                continue
            if cfg.get("trail_cbl"):
                lvl = countback_line(df, p.side, cfg.get("cbl_lookback", 20))
                if lvl is not None and (px is None or (px - lvl) * p.side > 0):
                    bk.set_stop(p, lvl)


def held(ctx, coin):
    """(main_free, shadow_free): may each book open `coin` now?"""
    book = ctx.book
    main_ok = not book.holds(coin) and len(book.positions) < ctx.cfg["max_open"]
    shadow_ok = ctx.shadow is not None and not ctx.shadow.holds(coin)
    return main_ok, shadow_ok


def clamp_stop(level, side, px, a, min_atr=1.0, max_atr=4.0):
    """A structural stop (Countback Line, zone edge, swing) kept between min_atr and max_atr
    ATRs from the entry; if the level is missing or on the wrong side, min_atr is used."""
    near, far = px - side * min_atr * a, px - side * max_atr * a
    if level is None or (px - level) * side <= 0:
        return near
    return max(min(level, near), far) if side > 0 else min(max(level, near), far)


def run_scan(ctx, interval, bars, signal_fn, exit_fn=None, coins=None, tag=""):
    """The guidebook bots' cycle: for each coin, manage open positions (exit_fn(df, side) ->
    reason or None; Countback-Line trailing if cfg['trail_cbl']), then, if a book may open it,
    signal_fn(df, cfg) -> None or {"side", "stop_level", "target" (optional), "meta"}.
    The structural stop is clamped to [min_atr, max_atr] ATR(atr_n); a target closer than
    min_target_r x risk is skipped (when the config sets one)."""
    cfg = ctx.cfg
    prices = ctx.hl.mids()
    universe = coins or ctx.hl.liquid_perps(cfg["min_day_vlm"], cfg["top_n"])
    live = set(ctx.hl.perp_ctx()) if coins else None
    for coin in universe:
        if live is not None and coin not in live:
            continue
        df = ctx.candles(coin, interval, bars)
        if len(df) < cfg.get("min_bars", 80):
            continue
        manage_open(ctx, coin, df, cfg, (lambda side, df=df: exit_fn(df, side)) if exit_fn else None)
        main_ok, shadow_ok = held(ctx, coin)
        if not (main_ok or shadow_ok):
            continue
        sig = signal_fn(df, cfg)
        px = prices.get(coin)
        if not sig or not px:
            continue
        a = float(ctx.ind.atr(df, cfg.get("atr_n", 14)).iloc[-1])
        if not a > 0:
            continue
        side = sig["side"]
        stop = clamp_stop(sig.get("stop_level"), side, px, a, cfg.get("min_atr", 1.0), cfg.get("max_atr", 4.0))
        target = sig.get("target")
        if target is None and sig.get("target_r"):           # a risk multiple (book: "2:1")
            target = px + side * sig["target_r"] * abs(px - stop)
        if target is not None:
            if (target - px) * side <= 0:
                continue
            if cfg.get("min_target_r") and abs(target - px) < cfg["min_target_r"] * abs(px - stop):
                continue
        meta = dict(sig.get("meta") or {}, atr_pct=round(a / px, 5))
        ctx.emit(coin, side, px, stop, cfg["risk_pct"], target=target, time_stop_h=cfg.get("hold_h"),
                 tag=tag, main=main_ok, shadow=shadow_ok, meta=meta)
        ctx.log.info("SIGNAL %s %s px=%.6g stop=%.6g target=%s", "LONG" if side > 0 else "SHORT", coin, px, stop,
                     f"{target:.6g}" if target else "-")
