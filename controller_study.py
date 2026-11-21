"""
Controller study (2026-11-04): should Script 21's LQR/RSLQR/H-inf controller
get a bigger role? Read-only research -- daily parquet cache + (Test C only)
the public Hyperliquid info API. Never places or cancels anything.

Live today the controller only trims leverage: 17_trade_planner.calc_leverage
multiplies by 0.7 + 0.3*tanh(200*|pull|), where pull = -K @ [0, fc10, logvol]
-- position state hard-coded to 0 (open loop), sign of pull ignored.

Test A  CLOSED LOOP. Each controller manages a real daily position
        (state = [actual position, Kalman trend, log vol]), gains re-solved
        every 10 days from data up to that day only, 0.06%/unit-turnover cost
        (taker 0.045% + slippage), funding ignored. Baselines: flat, buy &
        hold, NAIVE (trade straight to clip(beta*trend) every day -- same
        signal, no cost-aware smoothing), and a NULL (LQR on the trend series
        circularly shifted vs returns, 100 shifts) for "is there signal".
Test B  SIGNAL IC. Spearman IC of the live-equivalent pull (and of the raw
        Kalman trend) vs next-day and next-3-day return, per coin.
Test C  BOT-TRADE REPLAY. Real bot-only round trips since 9/16 re-sized under:
        current (0.7..1.0 on |pull|), flat 1.0, two-sided (0.5..1.5 on
        |pull|), agree (0.5..1.5 on pull x trade direction). Counterfactual
        P&L = net * rule / current -- an UPPER bound on the effect, since
        leverage only matters when it is the binding cap in calc_position_size.

Usage: python controller_study.py [--min-bars 1200] [--skip-trades]
"""
import argparse
import glob
import os
import warnings
from importlib import import_module as _im

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

warnings.filterwarnings("ignore")
SUITE_DIR = os.path.dirname(os.path.abspath(__file__))
_r20 = _im("20_adaptive_forecast")
_r21 = _im("21_optimal_control")
_r26 = _im("26_walkforward_validation")

COST = 0.0006
REFIT = 10
MIN_TRAIN = 365
MAX_POS = 1.5
METHODS = ("lqr", "rslqr", "hinf")
N_NULL = 100


def load_daily(min_bars):
    best = {}
    for f in glob.glob(os.path.join(SUITE_DIR, ".cache", "*_USDC_USDC_*.parquet")):
        if f.endswith("_funding.parquet"):
            continue
        coin = os.path.basename(f).split("_USDC")[0]
        try:
            df = pd.read_parquet(f)
        except Exception:
            continue
        if len(df) < 2 or df.index[1] - df.index[0] != pd.Timedelta("1D"):
            continue
        if coin not in best or len(df) > len(best[coin]):
            best[coin] = df
    out = {}
    for coin, df in best.items():
        df = df[~df.index.duplicated()].sort_index()
        df = df[df["close"] > 0].copy()
        df["log_return"] = np.log(df["close"]).diff()
        if len(df) >= min_bars:
            out[coin] = df
    return out


def features(df):
    """Causal per-day series aligned to price index k (uses data through close k)."""
    fc = _r20.adaptive_forecast(df, horizon=1)
    trend = fc["x_hat"][:, 1]
    r = df["log_return"].to_numpy()
    vol_ewma = np.full(len(df), np.nan)
    vol_ewma[1:] = _r20.ewma_vol(r[1:])
    vol_ewma[0] = vol_ewma[1]
    rs = pd.Series(r)
    fc10 = rs.rolling(10).mean().to_numpy()
    vol20 = rs.rolling(20).std().to_numpy()
    return trend, np.log(np.maximum(vol_ewma, 1e-6)), fc10, np.log(np.maximum(vol20, 1e-6)), r


def block_controllers(trend, logvol, k):
    a_fc = _r21.fit_ar1(trend[:k + 1])
    a_vol = _r21.fit_ar1(logvol[:k + 1])
    beta = _r21.calibrate_beta_track(trend[:k + 1])
    A, B, _ = _r21.build_portfolio_ss(alpha_fc=a_fc, alpha_vol=a_vol)
    # Same Q/R and solvers as PositionController.__init__, minus its margin
    # diagnostics (~2.6 s per construction -- hours over a walk-forward).
    Q = np.zeros((3, 3))
    Q[0, 0], Q[0, 1], Q[1, 0], Q[1, 1], Q[2, 2] = 1.0, -beta, -beta, beta ** 2, 0.01
    R = np.array([[5.0]])
    ctrls = {}
    for m in METHODS:
        try:
            if m == "lqr":
                K = _r21.solve_lqr(A, B, Q, R)[0]
            elif m == "rslqr":
                K = _r21.solve_rslqr(A, B, Q, R, rho=0.5)[0]
            else:
                K, _, ok = _r21.solve_hinf(A, B, Q, R, gamma=2.0)
                if not ok:
                    raise ValueError("hinf unsolved")
            ctrls[m] = type("Ctrl", (), {"K": K})
        except Exception:
            ctrls[m] = None
    return ctrls, beta


def run_coin(trend, logvol, fc10, logvol20, r, rng):
    n = len(r)
    simple = np.expm1(np.nan_to_num(r))
    names = (*METHODS, "naive", "buy_hold")
    ret = {m: np.full(n, np.nan) for m in names}
    pos = {m: 0.0 for m in names}
    turnover = {m: 0.0 for m in names}
    avg_pos = {m: [] for m in names}
    shifts = rng.integers(60, n - MIN_TRAIN - 60, N_NULL) if n - MIN_TRAIN > 180 else []
    null_ret = np.full((len(shifts), n), np.nan)
    null_pos = np.zeros(len(shifts))
    pull_live = np.full(n, np.nan)

    for b0 in range(MIN_TRAIN, n - 1, REFIT):
        ctrls, beta = block_controllers(trend, logvol, b0)
        for k in range(b0, min(b0 + REFIT, n - 1)):
            if ctrls["lqr"] is not None and np.isfinite(fc10[k]) and np.isfinite(logvol20[k]):
                pull_live[k] = _r21.lqr_position(np.array([0.0, fc10[k], logvol20[k]]), ctrls["lqr"].K, 2.0)
            targets = {"naive": float(np.clip(beta * trend[k], -MAX_POS, MAX_POS)), "buy_hold": 1.0}
            for m in names:
                if m in METHODS:
                    if ctrls[m] is None:
                        continue
                    u = _r21.lqr_position(np.array([pos[m], trend[k], logvol[k]]), ctrls[m].K, MAX_POS)
                    new = float(np.clip(pos[m] + u, -MAX_POS, MAX_POS))
                else:
                    new = targets[m]
                cost = abs(new - pos[m]) * COST
                turnover[m] += abs(new - pos[m])
                pos[m] = new
                ret[m][k + 1] = new * simple[k + 1] - cost
                avg_pos[m].append(new)
            # null: same LQR, signal circularly shifted so it can't line up with returns
            if ctrls["lqr"] is not None:
                for i, s in enumerate(shifts):
                    j = MIN_TRAIN + (k - MIN_TRAIN + s) % (n - 1 - MIN_TRAIN)
                    u = _r21.lqr_position(np.array([null_pos[i], trend[j], logvol[j]]), ctrls["lqr"].K, MAX_POS)
                    new = float(np.clip(null_pos[i] + u, -MAX_POS, MAX_POS))
                    null_ret[i, k + 1] = new * simple[k + 1] - abs(new - null_pos[i]) * COST
                    null_pos[i] = new
    stats = {m: {"turnover_per_day": turnover[m] / max(len(avg_pos[m]), 1),
                 "avg_pos": float(np.mean(avg_pos[m])) if avg_pos[m] else np.nan} for m in names}
    return ret, null_ret, pull_live, stats


def sharpe(x):
    x = x[np.isfinite(x)]
    return float(np.mean(x) / np.std(x) * np.sqrt(365)) if len(x) > 20 and np.std(x) > 0 else np.nan


def test_a_b(data):
    rng = np.random.default_rng(0)
    panel, nulls, pulls, feats, per_coin_stats = {}, [], {}, {}, {}
    for coin, df in sorted(data.items()):
        trend, logvol, fc10, logvol20, r = features(df)
        ret, null_ret, pull_live, st = run_coin(trend, logvol, fc10, logvol20, r, rng)
        idx = df.index
        panel[coin] = pd.DataFrame(ret, index=idx)
        if len(null_ret):
            nulls.append(pd.DataFrame(null_ret.T, index=idx))
        pulls[coin] = pd.Series(pull_live, index=idx)
        feats[coin] = (pd.Series(trend, index=idx), pd.Series(r, index=idx))
        per_coin_stats[coin] = st
        print(f"  {coin:<7} {len(df)} bars  lqr Sharpe {sharpe(ret['lqr']):+.2f}  naive {sharpe(ret['naive']):+.2f}"
              f"  b&h {sharpe(ret['buy_hold']):+.2f}", flush=True)

    # ---- Test A: equal-weight portfolio across coins, each strategy ----
    names = (*METHODS, "naive", "buy_hold")
    port = pd.DataFrame({m: pd.concat([panel[c][m] for c in panel], axis=1).mean(axis=1) for m in names}).dropna(how="all")
    port = port[port.notna().all(axis=1)]
    null_port = pd.concat([n.reindex(port.index) for n in nulls], axis=1, keys=range(len(nulls)))
    null_port = null_port.T.groupby(level=1).mean().T  # mean across coins for each shift id
    null_sh = np.array([sharpe(null_port[c].to_numpy()) for c in null_port.columns])

    print(f"\n=== TEST A: closed-loop daily controllers, {len(panel)} coins, "
          f"{port.index[0].date()} -> {port.index[-1].date()} ({len(port)} OOS days) ===")
    print(f"{'strategy':<10}{'Sharpe':>8}{'ann ret':>9}{'H1 Sh':>8}{'H2 Sh':>8}{'turn/d':>8}{'avg pos':>9}"
          f"{'coins Sh>0':>12}   mean daily diff vs naive, 90% CI (bps)")
    half = len(port) // 2
    for m in names:
        x = port[m].to_numpy()
        coins_pos = sum(sharpe(panel[c][m].to_numpy()) > 0 for c in panel)
        turn = np.nanmean([per_coin_stats[c][m]["turnover_per_day"] for c in panel])
        ap = np.nanmean([per_coin_stats[c][m]["avg_pos"] for c in panel])
        ci = ""
        if m != "naive":
            lo, hi, _ = _r26.moving_block_bootstrap_ci(x - port["naive"].to_numpy(), ci=0.90)
            ci = f"[{lo * 1e4:+.2f}, {hi * 1e4:+.2f}]"
        print(f"{m:<10}{sharpe(x):>+8.2f}{np.mean(x) * 365 * 100:>+8.1f}%{sharpe(x[:half]):>+8.2f}"
              f"{sharpe(x[half:]):>+8.2f}{turn:>8.3f}{ap:>+9.2f}{coins_pos:>7}/{len(panel):<4}   {ci}")
    lqr_sh = sharpe(port["lqr"].to_numpy())
    print(f"NULL (LQR on time-shifted signal, {len(null_sh)} shifts): Sharpe median {np.nanmedian(null_sh):+.2f}, "
          f"95th pct {np.nanpercentile(null_sh, 95):+.2f}; LQR beats {np.mean(lqr_sh > null_sh) * 100:.0f}% of nulls")
    for m in METHODS:
        lo, hi, _ = _r26.moving_block_bootstrap_ci(port[m].to_numpy(), ci=0.90)
        print(f"  {m:<6} mean daily return 90% CI vs zero: [{lo * 1e4:+.2f}, {hi * 1e4:+.2f}] bps")

    # ---- Test B: IC of live-equivalent pull and raw trend ----
    print("\n=== TEST B: does the signal predict returns? (Spearman IC, per coin, OOS days) ===")
    for label, getter in (("live pull (fc10, open loop)", lambda c: pulls[c]),
                          ("Kalman trend (closed-loop input)", lambda c: feats[c][0])):
        for h in (1, 3):
            ics = []
            for c in panel:
                sig = getter(c)
                r = feats[c][1]
                fwd = sum(r.shift(-i) for i in range(1, h + 1))
                d = pd.concat([sig, fwd], axis=1).iloc[MIN_TRAIN:].dropna()
                if len(d) > 100:
                    ics.append(spearmanr(d.iloc[:, 0], d.iloc[:, 1])[0])
            ics = np.array(ics)
            t = ics.mean() / (ics.std(ddof=1) / np.sqrt(len(ics)))
            print(f"  {label:<34} h={h}d  mean IC {ics.mean():+.4f}  t {t:+.2f}  IC>0 in {np.mean(ics > 0) * 100:.0f}% of {len(ics)} coins")
    allp = pd.concat(pulls.values()).dropna().abs()
    print(f"  live |pull|: median {allp.median():.5f}, 90th pct {allp.quantile(.9):.5f} -> "
          f"tanh(200|p|) median {np.tanh(200 * allp.median()):.3f}, "
          f"share of days with live multiplier > 0.95: {(0.7 + 0.3 * np.tanh(200 * allp) > 0.95).mean() * 100:.0f}%")
    return pulls


def test_c(min_bars_c=120):
    _ab = _im("layer_ablation_report")
    from er_shadow_report import _round_trips
    import json
    address = json.load(open(os.path.join(SUITE_DIR, "config.json")))["account_address"]
    # 2026-11-13: current bot only (after the wallet reset); archived logs mix in manual trades.
    from data_epochs import CLEAN_DATA_START
    log = pd.read_csv(os.path.join(SUITE_DIR, "live_orders_log.csv"), low_memory=False)
    log["ts"] = pd.to_datetime(log["timestamp"], format="mixed")
    log = log[(log["origin"] == "bot_entry") & log["status"].isin(_ab.ENTRY_STATUSES)
              & (log["ts"] >= pd.Timestamp(CLEAN_DATA_START))]
    trips = _round_trips(address, int(pd.Timestamp(CLEAN_DATA_START, tz="UTC").timestamp() * 1000))
    trips = trips[~trips["manual"] & (trips["coin"] != "ZEC")]
    d = _ab._match_entries(trips, log)
    d = d[~((d["coin"] == "GRIFFAIN") & (d["ts"].dt.strftime("%m-%d") == "10-07"))]  # UI cancel-all, not the bot
    data = load_daily(min_bars_c)
    rows = []
    cache = {}
    for _, t in d.iterrows():
        coin = t["coin"]
        if coin not in data or t["direction"] not in ("LONG", "SHORT"):
            continue
        df = data[coin]
        if coin not in cache:
            cache[coin] = features(df)
        trend, logvol, fc10, logvol20, r = cache[coin]
        k = int(np.searchsorted(df.index, t["ts"].normalize())) - 1  # last COMPLETED daily bar
        if k < 90 or k >= len(df) - 0 or not np.isfinite(fc10[k]):
            continue
        ctrls, _ = block_controllers(trend, logvol, k)
        if ctrls["lqr"] is None:
            continue
        p = _r21.lqr_position(np.array([0.0, fc10[k], logvol20[k]]), ctrls["lqr"].K, 2.0)
        rows.append({"coin": coin, "strategy": t.get("strategy"), "dir": 1 if t["direction"] == "LONG" else -1,
                     "pull": p, "net": t["net"]})
    x = pd.DataFrame(rows)
    print(f"\n=== TEST C: bot-only round trips since 9/16 re-sized ({len(x)} of {len(d)} matched to daily data) ===")
    if x.empty:
        return
    cur = 0.7 + 0.3 * np.tanh(200 * x["pull"].abs())
    rules = {"flat (no controller)": np.ones(len(x)),
             "two-sided |pull| 0.5-1.5": 0.5 + np.tanh(200 * x["pull"].abs()),
             "agree w/ direction 0.5-1.5": 1 + 0.5 * np.tanh(200 * x["pull"] * x["dir"])}
    rng = np.random.default_rng(0)
    net = x["net"].to_numpy()
    print(f"  real net P&L {net.sum():+.2f} over {len(x)} trips; pull agrees with trade direction on "
          f"{(np.sign(x['pull']) == x['dir']).mean() * 100:.0f}%")
    agree = np.sign(x["pull"]) == x["dir"]
    print(f"  mean net when pull agrees {net[agree].mean():+.3f} (n={agree.sum()}), disagrees "
          f"{net[~agree].mean():+.3f} (n={(~agree).sum()})")
    for name, rule in rules.items():
        cf = net * rule / cur.to_numpy()
        diff = cf - net
        boots = [diff[rng.integers(0, len(diff), len(diff))].sum() for _ in range(5000)]
        lo, hi = np.percentile(boots, [5, 95])
        print(f"  {name:<28} P&L {cf.sum():+8.2f}   vs current {diff.sum():+7.2f}   90% CI [{lo:+.2f}, {hi:+.2f}]")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-bars", type=int, default=1200)
    ap.add_argument("--skip-trades", action="store_true")
    args = ap.parse_args()
    data = load_daily(args.min_bars)
    print(f"{len(data)} coins with >= {args.min_bars} daily bars")
    test_a_b(data)
    if not args.skip_trades:
        test_c()


if __name__ == "__main__":
    main()
