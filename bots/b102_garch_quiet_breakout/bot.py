"""b102 -- b73's quiet-range breakout with a GARCH(1,1) definition of "quiet" (twin of b73; port of
the main bot's 65_vol_breakout / 9_volatility_models, 2026-11-29).

Everything is b73's own code (4h bars, 30-bar range breakout, range-side stop 1-15%, stop to entry
at +1R, 120h time stop, quietest first, 40 perps), imported from its file. Only the quiet test
differs: b73 ranks the coin's 30-bar REALISED vol against its own last 1,080 bars; b102 fits
GARCH(1,1) (arch, Student-t errors) to the last 1,000 4h log returns and calls the coin quiet when
the one-step-ahead vol FORECAST is at or below the 10th percentile of the model's own conditional
vol over the last 180 bars (30 days) -- the main bot's 65_vol_breakout rule on 4h bars.
Evidence: research/ports/garch_quiet_replay.py. Compare against b73.
"""
import importlib.util
import os

import numpy as np

_B73 = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "b73_quiet_breakout", "bot.py")
_spec = importlib.util.spec_from_file_location("b73_for_b102", _B73)
b73 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(b73)

TAG = "garch_quiet_breakout"
CONFIG = dict(b73.CONFIG, garch_n=1000, garch_window=180, garch_pct=0.10)


def garch_rank(close, n=1000, window=180):
    """Percentile of the next-bar GARCH vol forecast within the last `window` conditional vols."""
    from arch import arch_model
    r = 100 * np.diff(np.log(np.asarray(close, float)))[-n:]
    if len(r) < 300:
        return None
    try:
        res = arch_model(r, mean="Zero", vol="GARCH", p=1, q=1, dist="t").fit(disp="off", show_warning=False)
    except Exception:
        return None
    cond = np.asarray(res.conditional_volatility)[-window:]
    f = float(np.sqrt(res.forecast(horizon=1, reindex=False).variance.values[-1, 0]))
    return float((cond < f).mean())


def plan(df, cfg):
    """b73's plan with the GARCH quiet test, evaluated on the bars BEFORE the breakout bar."""
    side, hi, lo = b73.breakout(df, cfg["n_range"])
    if side == 0:
        return None
    rank = garch_rank(df["c"].values[:-1], cfg["garch_n"], cfg["garch_window"])
    if rank is None:
        return None
    c = float(df["c"].iloc[-1])
    level = lo if side > 0 else hi
    sp = float(np.clip(abs(c / level - 1), *cfg["stop_band"]))
    return {"side": side, "stop_pct": sp, "rank": rank, "quiet": rank <= cfg["garch_pct"]}


b73.plan = plan                                          # this private copy of b73 uses the GARCH test
b73.TAG = TAG
manage = b73.manage


def on_cycle(ctx):
    b73.on_cycle(ctx)
