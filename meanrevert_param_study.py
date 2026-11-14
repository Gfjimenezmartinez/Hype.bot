"""
Meanrevert parameter study (2026-11-13, user request: "backtest meanrevert on
historical data, run several simulations with different parameters to see
what we should change").

Two stages so the expensive part runs once:

  python meanrevert_param_study.py features   # ~1h, 8 procs, resumable
  python meanrevert_param_study.py sweep      # seconds per config

features: for every coin in data_loader.SYMBOLS and every UTC day with
>= MIN_HIST daily bars behind it, replays generate_plan()'s DIRECTION inputs
on the trailing <=365 daily bars exactly as the live planner computes them:
detect_regime (HMM, ticker=None), estimate_volatility (GARCH cv),
forecast_return (Kalman+MRAC, ticker=None), the shared 60d return-distribution
fit (quantile_extreme_signal / quantile_levels), detect_trend. Daily bars are
resampled from Hyperliquid 4h candles (5000 bars ~ 2.3y), so the 4h EMA50
trend filter and the trade path come from the same data.

sweep: decision at each daily close, entry at the next 4h open. Path on 4h
bars, stop checked before targets inside a bar (conservative), new peaks only
move the ratchet from the NEXT bar. Half exits at TP1, half at TP2; tranche 2
adds the other half at the q10/q90 level with stop/targets re-anchored to the
average price (same total risk, as live). Fees+slippage per fill.

NOT modelled (keep in mind when reading results): per-ticker strategy
overrides (62), walk-forward forecast model selection, ML/Bayes/LLM size
scaling (they never flip the side), the counter-breakout veto, news /
squeeze force-closes, signal-invalidation exits, portfolio caps. Results are
in R (1R = the planned stop loss on the full size), one trade per coin at a
time.
"""
import os
import sys
import glob
import time
import json
import itertools
import importlib
import warnings
from multiprocessing import Pool

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
SUITE_DIR = os.path.dirname(os.path.abspath(__file__))
FEAT_DIR = os.path.join(SUITE_DIR, "cache", "mr_study")
RESULTS_PATH = os.path.join(SUITE_DIR, "meanrevert_param_study_results.csv")
TRADES_PATH = os.path.join(SUITE_DIR, "meanrevert_param_study_trades.csv")

MIN_HIST = 180          # daily bars before the first decision
WINDOW = 365            # trailing daily bars fed to the planner (fetch_ohlcv LOOKBACK_DAYS)
QLEVELS = (0.02, 0.03, 0.05, 0.10, 0.15, 0.25, 0.75, 0.85, 0.90, 0.95, 0.97, 0.98)
FEE_PER_SIDE = 0.00045 + 0.0002     # taker + slippage (16_backtesting COMMISSION/SLIPPAGE)
STOP_SLIP = 0.002                   # extra slippage on stop fills (0.15-0.40% seen live)
OOS_START = "2026-05-01"            # in-sample before, out-of-sample after


# ---------------------------------------------------------------- data
def load_4h(coin):
    import data_loader as dl
    sym = dl.SYMBOLS.get(coin) or f"{coin}/USDC:USDC"
    df = dl.fetch_intraday(sym, interval="4h", limit=5000)
    if df is None or df.empty:
        return None
    df = df[["open", "high", "low", "close", "volume"]].copy()
    # drop the in-progress bar
    now = pd.Timestamp.utcnow().tz_localize(None)
    df = df[df.index + pd.Timedelta(hours=4) <= now]
    return df


def daily_from_4h(h4):
    d = h4.resample("1D").agg({"open": "first", "high": "max", "low": "min",
                               "close": "last", "volume": "sum"}).dropna()
    d["log_return"] = np.log(d["close"]).diff()
    d["simple_return"] = d["close"].pct_change()
    return d.dropna()


# ---------------------------------------------------------------- stage 1
def _features_for_coin(coin):
    out_path = os.path.join(FEAT_DIR, f"{coin}.pkl")
    if os.path.exists(out_path):
        return coin, "cached"
    import builtins, io, contextlib
    tp = importlib.import_module("17_trade_planner")
    rd = importlib.import_module("15_regime_detection")
    bars_path = os.path.join(FEAT_DIR, f"{coin}_4h.pkl")
    if not os.path.exists(bars_path):
        return coin, "no 4h bars (run prefetch first)"
    h4 = pd.read_pickle(bars_path)
    if len(h4) < (MIN_HIST + 5) * 6:
        return coin, "too little history"
    d = daily_from_4h(h4)
    rows = []
    for i in range(MIN_HIST, len(d)):
        df = d.iloc[max(0, i + 1 - WINDOW): i + 1]
        r = df["log_return"]
        price = float(df["close"].iloc[-1])
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                regime_id, _, _ = rd.detect_regime(df)
                vol = tp.estimate_volatility(r)
                fc_total, _, fc_src = tp.forecast_return(r, horizon=5, df=df, ticker=None)
                dist, params = tp._fit_return_distribution(r.iloc[-60:].values)
                trend, strength = tp.detect_trend(df["close"].iloc[:-1])
        except Exception as e:
            continue
        row = {"date": df.index[-1], "close": price, "regime": int(regime_id),
               "cv": vol["current_vol"], "sigma": float(r.std()),
               "fc_total": float(fc_total), "fc_src": fc_src,
               "last_return": float(r.iloc[-1]), "trend": trend, "trend_strength": float(strength)}
        if dist is not None:
            for q in QLEVELS:
                row[f"qr{q}"] = float(dist.ppf(q, *params))
        rows.append(row)
    f = pd.DataFrame(rows)
    f.to_pickle(out_path)
    return coin, f"{len(f)} days"


def prefetch(coins):
    """Sequential 4h download (parallel fetches get rate-limited and come back empty)."""
    for coin in coins:
        path = os.path.join(FEAT_DIR, f"{coin}_4h.pkl")
        if os.path.exists(path):
            continue
        for attempt in range(4):
            h4 = load_4h(coin)
            if h4 is not None and len(h4):
                h4.to_pickle(path)
                print(f"  4h {coin}: {len(h4)} bars from {h4.index[0].date()}", flush=True)
                break
            time.sleep(5 * (attempt + 1))
        else:
            print(f"  4h {coin}: fetch failed", flush=True)
        time.sleep(1.0)


def run_features(coins=None, procs=8):
    import data_loader as dl
    os.makedirs(FEAT_DIR, exist_ok=True)
    coins = coins or list(dl.SYMBOLS)
    prefetch(coins)
    t0 = time.time()
    with Pool(procs) as pool:
        for coin, msg in pool.imap_unordered(_features_for_coin, coins):
            print(f"[{time.time() - t0:7.0f}s] {coin}: {msg}", flush=True)


# ---------------------------------------------------------------- stage 2
BASE = dict(
    q_extreme=0.90,        # quantile_extreme_pct
    fc_thr=0.005,          # fc_total_threshold (mean-revert regime forecast branch)
    use_fc_branch=True,    # mean-revert regime: allow the forecast fallback branch
    use_trend_regime=True, # regime 0 (trending) branch -- also logged as meanrevert live
    sl_mult=1.5,           # atr_mult_sl1
    tp1_base=1.5, tp1_conv=1.5,
    tp2_base=3.0, tp2_conv=3.0,
    max_stop=0.10,         # MEANREVERT_MAX_STOP_PCT veto
    min_conv=0.15,         # MEANREVERT_PRE_ALLOCATOR_MIN_CONVICTION
    hit_floor=0.30,        # HIT_PROBABILITY_FLOOR
    ratchet_trig=0.025, ratchet_lock=0.80,   # main preset; None = off
    stale_days=4.0,        # MAX_ADVERSE_HOLD_DAYS; None = off
    max_hold_days=None,    # hard time stop regardless of P&L
    trend4h=True,          # MEANREVERT_TREND_FILTER (4h EMA50)
    tranche=True, tranche_q=0.90,
)


def load_features():
    feats, bars = {}, {}
    for p in glob.glob(os.path.join(FEAT_DIR, "*.pkl")):
        name = os.path.basename(p)[:-4]
        if name.endswith("_4h"):
            continue
        f = pd.read_pickle(p)
        b = os.path.join(FEAT_DIR, f"{name}_4h.pkl")
        if f.empty or not os.path.exists(b):
            continue
        h4 = pd.read_pickle(b)
        c4 = h4["close"]
        ema = c4.ewm(span=50, adjust=False).mean()
        h4["trend4h"] = np.where(c4 > ema, 1, -1)
        feats[name], bars[name] = f, h4
    return feats, bars


def _price_q(row, q, price):
    v = row.get(f"qr{q}")
    return None if v is None or pd.isna(v) else price * np.exp(v)


def make_plan(row, P, tp_mod):
    """Direction + levels, mirroring generate_plan()'s regime 0/1 branches."""
    regime, trend, fc = row["regime"], row["trend"], row["fc_total"]
    price = row["close"]
    direction, conv, branch = None, 0.0, None
    if regime == 1:
        lo = row.get(f"qr{round(1 - P['q_extreme'], 2)}")
        hi = row.get(f"qr{P['q_extreme']}")
        lr = row["last_return"]
        if lo is not None and not pd.isna(lo) and lr < lo and trend != "BEARISH":
            direction, conv, branch = "LONG", min(0.4 + abs(lr - lo) * 10, 1.0), "quantile"
        elif hi is not None and not pd.isna(hi) and lr > hi and trend != "BULLISH":
            direction, conv, branch = "SHORT", min(0.4 + abs(lr - hi) * 10, 1.0), "quantile"
        elif P["use_fc_branch"] and fc > P["fc_thr"] and trend in ("BULLISH", "NEUTRAL"):
            direction, conv, branch = "LONG", min(0.2 + abs(fc) * 3, 0.85), "forecast"
        elif P["use_fc_branch"] and fc < -P["fc_thr"] and trend in ("BEARISH", "NEUTRAL"):
            direction, conv, branch = "SHORT", min(0.2 + abs(fc) * 3, 0.85), "forecast"
    elif regime == 0 and P["use_trend_regime"]:
        s = row["trend_strength"]
        if trend == "BULLISH" and fc > 0:
            direction, conv, branch = "LONG", min(0.3 + s * 5 + abs(fc) * 4, 1.0), "trend"
        elif trend == "BEARISH" and fc < 0:
            direction, conv, branch = "SHORT", min(0.3 + s * 5 + abs(fc) * 4, 1.0), "trend"
    if direction is None or conv < P["min_conv"]:
        return None
    cv = row["cv"]
    m1 = P["tp1_base"] + conv * P["tp1_conv"]
    m2 = P["tp2_base"] + conv * P["tp2_conv"]
    sgn = 1 if direction == "LONG" else -1
    sl = price * (1 - sgn * P["sl_mult"] * cv)
    tp1 = price * (1 + sgn * m1 * cv)
    tp2 = price * (1 + sgn * m2 * cv)
    q = {k: _price_q(row, k, price) for k in (0.05, 0.10, 0.25, 0.75, 0.90, 0.95)}
    if direction == "LONG":
        tp2 = min(q[0.90] or price * 1.10, tp2)
        if q[0.75]: tp1 = max(tp1, q[0.75])
        if q[0.95] and q[0.95] > tp1: tp2 = min(tp2, q[0.95])
    else:
        tp2 = max(q[0.10] or price * 0.90, tp2)
        if q[0.25]: tp1 = min(tp1, q[0.25])
        if q[0.05] and q[0.05] < tp1: tp2 = max(tp2, q[0.05])
    if abs(tp2 - price) < abs(tp1 - price):
        tp1, tp2 = tp2, tp1
    if abs(sl - price) / price > P["max_stop"]:
        return None
    if (tp1 - price) * sgn <= 0:
        return None
    hp = tp_mod.barrier_hit_probability(price, sl, tp1, direction, sigma=row["sigma"])
    hp = hp.get("p_tp_first", hp.get("p_tp")) if isinstance(hp, dict) else hp
    if hp is not None and P["hit_floor"] and hp < P["hit_floor"]:
        return None
    t2 = None
    if P["tranche"]:
        t2 = _price_q(row, round(1 - P["tranche_q"], 2) if direction == "LONG" else P["tranche_q"], price)
        if t2 is None or (t2 - price) * sgn >= 0 or (t2 - sl) * sgn <= 0.25 * abs(price - sl):
            t2 = price + 0.5 * (sl - price)
    return dict(direction=direction, sgn=sgn, conv=conv, branch=branch, ref=price,
                sl=sl, tp1=tp1, tp2=tp2, t2=t2)


def simulate(plan, bars, P):
    """Walk 4h bars from the entry bar. Returns (R, exit_reason, hold_h, exit_ts)."""
    sgn = plan["sgn"]
    o = bars["open"].values; h = bars["high"].values; l = bars["low"].values; c = bars["close"].values
    e = o[0]
    # re-anchor levels to the actual fill (plan was priced off the daily close)
    shift = e - plan["ref"]
    sl0, tp1, tp2 = plan["sl"] + shift, plan["tp1"] + shift, plan["tp2"] + shift
    dist = abs(e - sl0)
    if dist <= 0:
        return None
    S = 1.0 / dist                      # full size so a full-size stop = 1R
    legs = [(e, S / 2 if plan["t2"] is not None else S)]
    t2 = plan["t2"] + shift if plan["t2"] is not None else None
    stop, avg = sl0, e
    open_sz = legs[0][1]
    realized = -FEE_PER_SIDE * e * open_sz
    tp1_done = False
    peak = e
    n = len(o)
    for k in range(n):
        hk, lk = h[k], l[k]
        adverse = lk if sgn > 0 else hk
        favor = hk if sgn > 0 else lk
        # tranche 2 add (limit at t2) -- before the stop check, as a resting order would
        if t2 is not None and (adverse - t2) * sgn <= 0:
            add = S / 2
            avg = (avg * open_sz + t2 * add) / (open_sz + add)
            open_sz += add
            realized -= FEE_PER_SIDE * t2 * add
            stop = avg + (sl0 - e)
            tp1, tp2 = avg + (plan["tp1"] + shift - e), avg + (plan["tp2"] + shift - e)
            t2 = None
        if (adverse - stop) * sgn <= 0:
            px = stop - sgn * stop * STOP_SLIP
            px = min(px, o[k]) if sgn > 0 and o[k] < stop else (max(px, o[k]) if sgn < 0 and o[k] > stop else px)
            realized += sgn * (px - avg) * open_sz - FEE_PER_SIDE * px * open_sz
            reason = "ratchet" if (stop - avg) * sgn > 0 else ("stop_t2" if open_sz > S * 0.75 else "stop")
            return realized, reason, (k + 1) * 4, bars.index[k]
        if not tp1_done and (favor - tp1) * sgn >= 0:
            q = open_sz / 2
            realized += sgn * (tp1 - avg) * q - FEE_PER_SIDE * tp1 * q
            open_sz -= q; tp1_done = True
            t2 = None
        if tp1_done and (favor - tp2) * sgn >= 0:
            realized += sgn * (tp2 - avg) * open_sz - FEE_PER_SIDE * tp2 * open_sz
            return realized, "tp2", (k + 1) * 4, bars.index[k]
        hours = (k + 1) * 4
        mtm = sgn * (c[k] - avg)
        if P["stale_days"] and hours >= P["stale_days"] * 24 and mtm <= 0:
            realized += mtm * open_sz - FEE_PER_SIDE * c[k] * open_sz
            return realized, "stale", hours, bars.index[k]
        if P["max_hold_days"] and hours >= P["max_hold_days"] * 24:
            realized += mtm * open_sz - FEE_PER_SIDE * c[k] * open_sz
            return realized, "time", hours, bars.index[k]
        # ratchet uses this bar's extreme from the next bar on. Live gates the
        # trigger on the CURRENT price vs the (average) entry and locks a
        # fraction of the tracked peak -- here "current" = this bar's extreme.
        peak = max(peak, favor) if sgn > 0 else min(peak, favor)
        if P["ratchet_trig"] and (favor - avg) * sgn / avg >= P["ratchet_trig"]:
            lock = avg + P["ratchet_lock"] * (peak - avg)
            if (lock - stop) * sgn > 0:
                stop = lock
                t2 = None   # in profit: the averaging-down add is no longer wanted
    return None   # still open at the end of data


def run_config(P, feats, bars, tp_mod, keep_trades=False):
    trades = []
    for coin, f in feats.items():
        b = bars[coin]
        busy_until = pd.Timestamp.min
        idx = b.index
        for _, row in f.iterrows():
            d = row["date"]
            start = d + pd.Timedelta(days=1)          # next UTC day's first 4h bar
            if start <= busy_until:
                continue
            plan = make_plan(row, P, tp_mod)
            if plan is None:
                continue
            i0 = idx.searchsorted(start)
            if i0 >= len(idx):
                continue
            path = b.iloc[i0:]
            if P["trend4h"] and i0 > 0:
                side = b["trend4h"].iloc[i0 - 1]
                if side != plan["sgn"]:
                    continue
            res = simulate(plan, path, P)
            if res is None:
                continue
            R, reason, hold, exit_ts = res
            busy_until = exit_ts
            trades.append(dict(coin=coin, date=d, direction=plan["direction"], branch=plan["branch"],
                               conv=plan["conv"], R=R, exit=reason, hold_h=hold))
    t = pd.DataFrame(trades)
    return t


def summarize(t):
    if t.empty:
        return dict(n=0)
    t = t.sort_values("date")
    eq = t.R.cumsum()
    dd = float((eq - eq.cummax()).min())
    wins, losses = t.R[t.R > 0].sum(), -t.R[t.R < 0].sum()
    ins, oos = t[t.date < OOS_START], t[t.date >= OOS_START]
    # bootstrap 90% CI on mean R
    rng = np.random.default_rng(0)
    bs = rng.choice(t.R.values, (2000, len(t))).mean(1)
    return dict(n=len(t), win=round((t.R > 0).mean() * 100, 1), avgR=round(t.R.mean(), 3),
                ci_lo=round(np.percentile(bs, 5), 3), ci_hi=round(np.percentile(bs, 95), 3),
                sumR=round(t.R.sum(), 1), pf=round(wins / losses, 2) if losses else np.inf,
                maxddR=round(dd, 1), n_is=len(ins), avgR_is=round(ins.R.mean(), 3) if len(ins) else np.nan,
                n_oos=len(oos), avgR_oos=round(oos.R.mean(), 3) if len(oos) else np.nan,
                hold_h=round(t.hold_h.median(), 0))


def variants():
    """One-at-a-time changes from BASE, then a few combinations."""
    V = [("BASE (live today)", {})]
    for k, vals in [
        ("q_extreme", [0.85, 0.95, 0.97]),
        ("fc_thr", [0.0025, 0.01, 0.02, 0.03]),
        ("use_fc_branch", [False]),
        ("use_trend_regime", [False]),
        ("sl_mult", [1.0, 1.25, 2.0, 2.5, 3.0]),
        ("tp1_base", [0.75, 1.0, 2.0, 2.5]),
        ("tp2_base", [2.0, 4.0, 5.0]),
        ("min_conv", [0.25, 0.35, 0.5]),
        ("hit_floor", [0.0, 0.40, 0.50]),
        ("stale_days", [None, 1.0, 2.0, 3.0, 7.0]),
        ("max_hold_days", [2.0, 5.0, 10.0]),
        ("trend4h", [False]),
        ("tranche", [False]),
        ("tranche_q", [0.75, 0.95]),
        ("max_stop", [0.05, 0.07]),
    ]:
        for v in vals:
            V.append((f"{k}={v}", {k: v}))
    for trig, lock in [(None, None), (0.01, 0.5), (0.015, 0.6), (0.02, 0.8), (0.035, 0.8),
                       (0.05, 0.8), (0.025, 0.5), (0.025, 0.65), (0.025, 0.9)]:
        V.append((f"ratchet={trig}/{lock}", {"ratchet_trig": trig, "ratchet_lock": lock}))
    return V


def run_sweep(extra=None):
    tp_mod = importlib.import_module("17_trade_planner")
    feats, bars = load_features()
    n_days = sum(len(f) for f in feats.values())
    print(f"{len(feats)} coins, {n_days} coin-days, "
          f"{min(f.date.min() for f in feats.values()).date()} -> {max(f.date.max() for f in feats.values()).date()}")
    rows, base_trades = [], None
    for name, ch in (extra or variants()):
        P = {**BASE, **ch}
        t = run_config(P, feats, bars, tp_mod)
        if name.startswith("BASE"):
            base_trades = t
        s = summarize(t)
        rows.append({"variant": name, **s})
        print(f"{name:32s} " + " ".join(f"{k}={v}" for k, v in s.items()), flush=True)
    res = pd.DataFrame(rows)
    res.to_csv(RESULTS_PATH, index=False)
    if base_trades is not None and not base_trades.empty:
        base_trades.to_csv(TRADES_PATH, index=False)
    return res


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "sweep"
    if cmd == "features":
        run_features(sys.argv[2:] or None)
    elif cmd == "sweep":
        run_sweep()
    else:
        print(__doc__)
