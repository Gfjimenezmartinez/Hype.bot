"""
Script 66 -- Liquid-staking-token (LST) discount arb, 2026-10-20.
SHADOW ONLY: produces signals for 67_alt_strategy_router.py to log; never
places orders.

Hyperliquid spot lists staked-HYPE tokens (kHYPE, stHYPE, dHYPE). Each
should trade at HYPE x its staking exchange rate, which only drifts UP
slowly as rewards accrue. A sudden DISCOUNT (panic selling, liquidations,
a thin book getting hit) is the dislocation: buy the LST on spot, short the
same HYPE value on the perp, and wait for the ratio to return to its norm.

Fair value: the exchange rate isn't on the info API, so it's approximated
by the ratio's own rolling 7-day median (slow accrual makes that a good
proxy over days). Signal when the deviation from it is at or below the 5th
percentile of the last 30 days. Only the discount side is traded -- a
premium would mean shorting the LST, which spot can't do.

Liquidity is the binding constraint (10/20: kHYPE/USDC ~$12k/day, the
others ~$0) -- every signal carries its spot volume and a `tradeable` flag
so the grade can be read with that in mind.
"""
import numpy as np

import alt_strategy_data as data

LST_TOKENS = ("KHYPE", "STHYPE", "DHYPE")
FAIR_BARS, DIST_BARS, DISCOUNT_Q = 168, 720, 0.05
TRADEABLE_MIN_DAY_VLM = 250_000
HOLD_H = 72


def evaluate(token, ratio, day_vlm):
    """Pure logic. ratio: np.array of LST/HYPE closes on aligned 1h bars."""
    if len(ratio) < DIST_BARS + FAIR_BARS:
        return None
    fair = np.array([np.median(ratio[i - FAIR_BARS:i]) for i in range(FAIR_BARS, len(ratio) + 1)])
    dev = ratio[FAIR_BARS - 1:] / fair - 1          # dev[k] uses the median through bar k-1..k
    hist, cur = dev[-DIST_BARS - 1:-1], dev[-1]
    q = float(np.quantile(hist, DISCOUNT_Q))
    if cur > q or cur >= 0:
        return None
    return {"strategy": "lst_arb", "key": token, "direction": "LONG_LST_SHORT_HYPE",
            "legs": [{"market": token, "side": "BUY"}, {"market": "HYPE", "side": "SELL"}],
            "entry": float(ratio[-1]), "fair_ratio": float(fair[-1]), "discount_pct": float(cur * 100),
            "q05_pct": q * 100, "spot_day_vlm": day_vlm, "tradeable": day_vlm >= TRADEABLE_MIN_DAY_VLM,
            "hold_h": HOLD_H}


def scan():
    spots = data.spot_markets()
    hype = next((m for m in spots if m["base"] == "HYPE" and m["quote"] == "USDC"), None)
    if hype is None:
        return []
    hc = data.candles(hype["pair_id"], "1h", 1000)
    signals = []
    for m in spots:
        if m["base"] not in LST_TOKENS or m["quote"] != "USDC" or m["mid"] is None:
            continue
        lc = data.candles(m["pair_id"], "1h", 1000)
        if lc.empty:
            continue
        both = lc[["c"]].join(hc[["c"]], lsuffix="_lst", rsuffix="_hype", how="inner").dropna()
        sig = evaluate(m["base"], (both.c_lst / both.c_hype).values, m["day_vlm"])
        if sig:
            sig["legs"][0]["market"] = m["pair_id"]
            sig["bar_time"] = str(both.index[-1])
            signals.append(sig)
    return signals


if __name__ == "__main__":
    for s in scan():
        print(s)
