"""
Script 68 -- Short squeeze (crowded shorts + range breakout), 2026-10-27.
LIVE through 67_alt_strategy_router -> alt_executor (user request: "build
live, we won't know till it is built, and perfect the technique using data").

Read this before trusting it: short_squeeze_study.py ran exactly these rules
on 34 perps x 1h, 2026-04-04 -> 10-27, and found NO edge -- crowded-funding
breakouts -0.019R (95% CI -0.20..+0.18, n=381) vs plain breakouts +0.000R,
halves flipped sign. It trades at the alt book's small caps (0.5% equity at
risk) so live data can confirm or overturn that; grade it with
alt_strategy_report.py before giving it more size.

Rules (same as the study, so live and backtest grade the same thing):
  - Crowded: 24h mean hourly funding < 0 AND in the top 15% most-negative
    across UNIVERSE right now (the live squeeze guard's 0.85 percentile).
  - Box: the last 24 closed 1h bars. Arm a buy-stop at the box high (the
    study entered the bar after a close above it -- a resting stop is the
    live equivalent that can't be missed while the laptop sleeps).
  - SL = box midpoint, TP = 2R, 48h time stop, entry valid ENTRY_VALID_H.
  - Skips coins under the main book's $3M/day liquidity floor.

2026-10-28 (BCH): BCH ran +10% (275 -> 304, 10/26-10/28) and was never
flagged. Checked whether crowding was hidden: HL funding = (premium +
clamp(0.01% - premium, +-0.05%)) / 8 pins at the 0.00125%/h baseline for
premiums between -0.04% and +0.06% (BCH: 62% of hours), so funding IS a
censored gauge. But ranking on the raw premium didn't help: BCH's -0.036%
was near the universe median (-0.030%, 62nd pct -- most HL perps sit a bit
under oracle), OKX funding was positive too, and the premium-ranked study
(short_squeeze_study.py --crowding premium) was -0.018R, n=541, vs +0.019R
plain breakouts. BCH was an ordinary 24h breakout (+1.92R in the study's
baseline group), not a crowded-short squeeze. So the gate stays on funding;
premium is logged on every signal for later grading.

"Perfect the technique": every signal carries the features we may later
want to gate on -- funding now/24h/72h, its percentile, open-interest
change over 1h/4h/24h (from oi_snapshot_log.csv, the 10/27 logger; None
until it has history), box width, distance to trigger, day volume. The
router logs them; alt_strategy_report.py grades each signal, so the next
version is chosen from these columns instead of guessed.
"""
import os

import numpy as np
import pandas as pd

import alt_strategy_data as data

SUITE_DIR = os.path.dirname(os.path.abspath(__file__))
OI_LOG_PATH = os.path.join(SUITE_DIR, "oi_snapshot_log.csv")
UNIVERSE = ['AAVE', 'ADA', 'APT', 'ATOM', 'AVAX', 'BNB', 'BTC', 'CRV', 'DOGE', 'DOT', 'ETH', 'FIL',
            'INJ', 'JUP', 'LINK', 'NEAR', 'ONDO', 'SOL', 'SUI', 'TRX', 'UNI', 'WLD', 'XPL', 'XRP',
            'HYPE', 'ZEC', 'FARTCOIN', 'PUMP', 'ENA', 'TAO', 'kPEPE', 'GRASS', 'PENGU', 'BCH']
CROWDED_PCTILE = 0.85
CROWDING_SOURCE = "funding"   # "premium" tested no better 10/28 (see note above)
BOX_BARS, TP_R, ENTRY_VALID_H, HOLD_H = 24, 2.0, 6, 48
MIN_DAY_VLM = 3_000_000


def crowding(f24):
    """{coin: 24h mean funding} -> {coin: percentile}, 1.0 = most negative.
    Same ranking as the study: (-f24).rank(pct=True)."""
    s = pd.Series(f24, dtype=float).dropna()
    return (-s).rank(pct=True).to_dict() if len(s) else {}


def oi_changes(coin, oi_log=None):
    """Fractional OI change over 1h/4h/24h from the snapshot log (None where
    the log doesn't reach back that far)."""
    out = {"oi_chg_1h": None, "oi_chg_4h": None, "oi_chg_24h": None}
    try:
        df = oi_log if oi_log is not None else _read_oi_log()
        s = df[df.coin == coin].set_index("timestamp").open_interest.astype(float).sort_index()
        if s.empty or s.iloc[-1] <= 0:
            return out
        now_t, now_oi = s.index[-1], s.iloc[-1]
        for h in (1, 4, 24):
            past = s[s.index <= now_t - pd.Timedelta(hours=h)]
            if len(past) and past.iloc[-1] > 0 and (now_t - past.index[-1]) <= pd.Timedelta(hours=h + 1):
                out[f"oi_chg_{h}h"] = float(now_oi / past.iloc[-1] - 1)
    except Exception:
        pass
    return out


def _read_oi_log():
    df = pd.read_csv(OI_LOG_PATH, usecols=["timestamp", "coin", "open_interest"])
    df["timestamp"] = pd.to_datetime(df.timestamp)
    return df


def evaluate(coin, df, c24, pctile, ctx=None, oi=None, f72=None, f24=None, p24=None):
    """Pure logic. df: closed 1h bars (h/l/c). c24: the 24h mean of whichever
    series CROWDING_SOURCE ranks (funding or premium); pctile its cross-
    sectional rank. f24/p24 are logged features. Returns a signal or None."""
    if c24 is None or not (c24 < 0) or pctile < CROWDED_PCTILE or len(df) < BOX_BARS:
        return None
    ctx = ctx or {}
    vlm = float(ctx.get("dayNtlVlm") or 0.0)
    if vlm < MIN_DAY_VLM:
        return None
    box = df.iloc[-BOX_BARS:]
    hi, lo = float(box.h.max()), float(box.l.min())
    last = float(df.c.iloc[-1])
    if hi <= lo or last >= hi:
        return None
    mid = (hi + lo) / 2
    return {"strategy": "short_squeeze", "key": coin, "direction": "LONG",
            "legs": [{"market": coin, "side": "BUY_STOP", "px": hi}],
            "entry": last, "box_hi": hi, "box_lo": lo, "sl": mid, "tp_long": hi + TP_R * (hi - mid),
            "box_width_pct": (hi / lo - 1) * 100, "dist_to_trigger_pct": (hi / last - 1) * 100,
            "crowding_source": CROWDING_SOURCE, "crowd_24h": float(c24),
            "funding_24h": None if f24 is None else float(f24),
            "premium_24h": None if p24 is None else float(p24),
            "funding_72h": None if f72 is None else float(f72),
            "funding_now": float(ctx["funding"]) if ctx.get("funding") is not None else None,
            "crowd_pctile": float(pctile), "day_ntl_vlm": vlm,
            "open_interest": float(ctx["openInterest"]) if ctx.get("openInterest") is not None else None,
            **(oi or {}),
            "entry_valid_h": ENTRY_VALID_H, "hold_h": HOLD_H, "bar_time": str(df.index[-1])}


def scan(universe=UNIVERSE):
    f24, f72, p24 = {}, {}, {}
    for coin in universe:
        try:
            f = data.funding_history(coin, hours=72)
            if len(f) >= 24:
                f24[coin] = float(np.mean(f.values[-24:]))
                f72[coin] = float(np.mean(f.values))
            p = data.funding_history(coin, hours=72, field="premium")
            if len(p) >= 24:
                p24[coin] = float(np.mean(p.values[-24:]))
        except Exception:
            continue
    c24 = p24 if CROWDING_SOURCE == "premium" else f24
    pct = crowding(c24)
    crowded = [c for c in c24 if c24[c] < 0 and pct.get(c, 0) >= CROWDED_PCTILE]
    if not crowded:
        return []
    try:
        ctxs = data.perp_ctx()
    except Exception:
        ctxs = {}
    try:
        oi_log = _read_oi_log()
    except Exception:
        oi_log = None
    signals = []
    for coin in crowded:
        try:
            df = data.candles(coin, "1h", BOX_BARS + 2)
        except Exception:
            continue
        sig = evaluate(coin, df, c24[coin], pct[coin], ctx=ctxs.get(coin),
                       oi=oi_changes(coin, oi_log) if oi_log is not None else None,
                       f72=f72.get(coin), f24=f24.get(coin), p24=p24.get(coin))
        if sig:
            signals.append(sig)
    return signals


if __name__ == "__main__":
    for s in scan():
        print(s)
