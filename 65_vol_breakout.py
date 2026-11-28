"""
Script 65 -- Volatility breakout (VBO), 2026-10-20.
SHADOW ONLY: produces signals for 67_alt_strategy_router.py to log; never
places orders.

GARCH(1,1) (arch) fitted to the last 1000 hourly returns. When the
one-step-ahead vol forecast is at or below the 10th percentile of the
model's own conditional vol over the last 30 days AND price sits in a
compressed daily density zone (daily_structure.get_density_zones(), the
coiled-range flag from the 8/18 incident work) -- the "Vol Squeeze"
regime, both measures agreeing -- arm a two-sided breakout: buy stop at the 24h high, sell stop at the 24h
low (first to trigger wins), SL at the range midpoint, TP at 2R, 48h
time-stop. barrier_hit_probability() (17_trade_planner) is reported for
the TP-vs-SL geometry.

Read this before trusting it: the 10/20 backtest of exactly these rules
(vol_breakout_study.py, 24 assets x 200 days) found compressed setups did
WORSE than the same trade at normal times -- GARCH-compressed -0.09R vs
-0.07R baseline, EWMA-compressed -0.21R (CI below zero), 66% stop-outs.
Also, barrier_hit_probability() with its deliberate mu=0 reduces to pure
geometry, a/(a+b) = 1/3 at 2R, for every setup -- it cannot rank them.
Logged anyway at the user's request so live shadow data can confirm or
overturn the backtest.
"""
import importlib

import numpy as np

import alt_strategy_data as data

UNIVERSE = ['AAVE', 'ADA', 'APT', 'ATOM', 'AVAX', 'BNB', 'BTC', 'CRV', 'DOGE', 'DOT', 'ETH', 'FIL',
            'INJ', 'JUP', 'LINK', 'NEAR', 'ONDO', 'SOL', 'SUI', 'TRX', 'UNI', 'WLD', 'XPL', 'XRP']
FIT_BARS, PCTILE_BARS, SQUEEZE_PCTILE = 1000, 720, 0.10
BOX_BARS, TP_R, ENTRY_VALID_H, HOLD_H = 24, 2.0, 24, 48


def garch_squeeze(log_returns):
    """Returns (forecast_vol, pctile_vs_own_30d) from a GARCH(1,1) fit."""
    from arch import arch_model
    r = log_returns[-FIT_BARS:] * 100
    res = arch_model(r, vol="GARCH", p=1, q=1, mean="Zero", rescale=False).fit(disp="off")
    # BUG FIXED 2026-11-27: a non-converged fit (SLSQP code 8 seen live) was
    # used as-is -- its conditional-vol path is arbitrary, so the percentile
    # could read as a false "squeeze". Raise so scan() skips the coin this hour.
    if res.convergence_flag != 0:
        raise ValueError(f"GARCH fit did not converge (flag {res.convergence_flag})")
    fc =float(np.sqrt(res.forecast(horizon=1, reindex=False).variance.values[-1, 0]))
    hist = np.asarray(res.conditional_volatility)[-PCTILE_BARS:]
    return fc / 100, float((hist < fc).mean())


def evaluate(coin, df, forecast_vol, pctile, density=None):
    """Pure logic. df: closed 1h bars with h/l/c columns. density: the
    daily_structure.get_density_zones() result -- when given, price must
    also sit in a compressed (coiled) daily density zone; an empty/failed
    lookup counts as not compressed (no new entry on missing data)."""
    if pctile > SQUEEZE_PCTILE or len(df) < BOX_BARS:
        return None
    if density is not None and not density.get("compressed"):
        return None
    box = df.iloc[-BOX_BARS:]
    hi, lo = float(box.h.max()), float(box.l.min())
    if hi <= lo:
        return None
    mid = (hi + lo) / 2
    r17 = importlib.import_module("17_trade_planner")
    p_long = r17.barrier_hit_probability(hi, mid, hi + TP_R * (hi - mid), "LONG", forecast_vol)
    p_short = r17.barrier_hit_probability(lo, mid, lo - TP_R * (mid - lo), "SHORT", forecast_vol)
    return {"strategy": "vol_breakout", "key": coin, "direction": "OCO",
            "legs": [{"market": coin, "side": "BUY_STOP", "px": hi}, {"market": coin, "side": "SELL_STOP", "px": lo}],
            "entry": float(df.c.iloc[-1]), "box_hi": hi, "box_lo": lo, "sl": mid,
            "tp_long": hi + TP_R * (hi - mid), "tp_short": lo - TP_R * (mid - lo),
            "box_width_pct": (hi / lo - 1) * 100, "garch_vol_1h": forecast_vol, "vol_pctile": pctile,
            "p_tp_long": p_long, "p_tp_short": p_short,
            "density_fraction_of_max": (density or {}).get("price_zone_fraction_of_max"),
            "entry_valid_h": ENTRY_VALID_H, "hold_h": HOLD_H, "bar_time": str(df.index[-1])}


def scan(universe=UNIVERSE):
    signals = []
    for coin in universe:
        try:
            df = data.candles(coin, "1h", FIT_BARS + 1)
            lr = np.diff(np.log(df.c.values))
            if len(lr) < PCTILE_BARS:
                continue
            fc, pct = garch_squeeze(lr)
        except Exception:
            continue
        if pct > SQUEEZE_PCTILE:
            continue   # skip the daily density fetch for the common, not-squeezed case
        try:
            import daily_structure
            density = daily_structure.get_density_zones(coin, price=float(df.c.iloc[-1]))
        except Exception:
            density = {}
        sig = evaluate(coin, df, fc, pct, density=density)
        if sig:
            signals.append(sig)
    return signals


if __name__ == "__main__":
    for s in scan():
        print(s)
