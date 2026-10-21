"""
Script 63 -- Delta-neutral funding carry (spot long + perp short), 2026-10-20.
SHADOW ONLY: produces signals for 67_alt_strategy_router.py to log; never
places orders (a two-leg spot+perp executor does not exist yet).

When a perp's funding is persistently high, longs pay shorts every hour.
Holding the coin on SPOT and shorting the same size on the PERP cancels the
price exposure and collects that funding.

Hyperliquid-specific facts this is built around (checked live 10/20):
  - Only a handful of perps have a liquid spot twin: HYPE, BTC (UBTC),
    ETH (UETH), ZEC (UZEC), SOL (USOL), and thinly PUMP/PURR/XPL/ENA.
    Unit-bridged spot tokens carry a "U" prefix.
  - Baseline funding is ~11% APY on most perps (the interest component),
    so the 15% threshold only fires when a coin is genuinely crowded long.
  - Round trip costs ~0.31% (spot taker 0.07% x2 + perp taker 0.045% x2
    + slippage), so a signal also reports how many hours of funding it
    takes to pay that back: ~108h at 25% APY, ~180h at the 15% floor.

Risks a real executor must handle (why this is shadow-first): funding can
flip negative; the perp short can be liquidated in a pump while the spot
leg sits in the spot wallet (margin is NOT shared); spot/perp basis can
move against the entry.
"""
import numpy as np

import alt_strategy_data as data

MIN_APY = 0.15                 # annualized funding to qualify (plan's baseline threshold)
MIN_SPOT_DAY_VLM = 1_000_000   # spot leg must be tradeable
MAX_BREAKEVEN_HOURS = 168      # funding must repay round-trip costs within a week -- ~0.31%
                               # round trip needs ~16% APY for that; 72h would need ~38% (10/20)
SPOT_TAKER, PERP_TAKER, SLIPPAGE = 0.0007, 0.00045, 0.0002
ROUND_TRIP_COST = 2 * (SPOT_TAKER + PERP_TAKER + 2 * SLIPPAGE)
HOURS_PER_YEAR = 24 * 365


def spot_twins(perps, spots, min_vlm=MIN_SPOT_DAY_VLM):
    """{perp name: spot market dict} for perps with a liquid USDC spot twin."""
    out = {}
    for m in spots:
        if m["quote"] != "USDC" or m["mid"] is None or m["day_vlm"] < min_vlm:
            continue
        base = m["base"][1:] if m["base"].startswith("U") and m["base"][1:] in perps else m["base"]
        if base in perps and (base not in out or m["day_vlm"] > out[base]["day_vlm"]):
            out[base] = m
    return out


def evaluate(coin, perp, spot, funding_24h, regime_id=None):
    """Pure signal logic. funding_24h: hourly rates for the last ~24h.
    Returns a signal dict or None."""
    now = float(perp["funding"])
    avg = float(np.mean(funding_24h)) if len(funding_24h) else now
    apy_now, apy_24h = now * HOURS_PER_YEAR, avg * HOURS_PER_YEAR
    # Both the live rate and its 24h average must clear the bar -- one hot
    # hour is not a carry trade.
    if apy_now < MIN_APY or apy_24h < MIN_APY:
        return None
    if regime_id == 2:   # Crisis/High-Vol: liquidation risk on the short leg dominates
        return None
    breakeven_h = ROUND_TRIP_COST / avg if avg > 0 else float("inf")
    if breakeven_h > MAX_BREAKEVEN_HOURS:
        return None
    mark = float(perp["markPx"])
    return {"strategy": "funding_carry", "key": coin, "direction": "LONG_SPOT_SHORT_PERP",
            "legs": [{"market": spot["pair_id"], "side": "BUY", "px": spot["mid"]},
                     {"market": coin, "side": "SELL", "px": mark}],
            "entry": mark, "apy_now": apy_now, "apy_24h": apy_24h,
            "basis_pct": (mark / spot["mid"] - 1) * 100, "breakeven_h": breakeven_h,
            "spot_day_vlm": spot["day_vlm"], "regime_id": regime_id}


def scan(regime_lookup=None):
    """Live scan. regime_lookup: optional fn(coin) -> regime_id."""
    perps = data.perp_ctx()
    twins = spot_twins(perps, data.spot_markets())
    signals = []
    for coin, spot in twins.items():
        if float(perps[coin]["funding"]) * HOURS_PER_YEAR < MIN_APY:
            continue   # skip the history fetch for the common, not-elevated case
        hist = data.funding_history(coin, hours=24)
        regime = regime_lookup(coin) if regime_lookup else None
        sig = evaluate(coin, perps[coin], spot, hist.values, regime)
        if sig:
            signals.append(sig)
    return signals


if __name__ == "__main__":
    for s in scan():
        print(s)
