"""
================================================================
research_digest.py -- periodic multi-script research bundle
================================================================
2026-11-20, user request: every 3 days / 1 week / 1 month, run all of our
research scripts over a fixed asset list and gather everything they produce
into ONE bundle that the summarizer bot reads to write the overall quant
summary.

Read-only. Nothing here places, cancels or sizes an order.

SAFETY -- why everything runs in a sandbox copy:
  Several research scripts write files the LIVE bot reads (17 -> predictions_log,
  26 -> cache/walkforward_best_model.json, 62 -> cache/strategy_selection.json,
  57 -> cache/regime_method_selection.json, key_levels -> key_levels.json ...).
  A run restricted to 7 coins must not overwrite those while 30_live_executor
  is running. So the repo's *.py + data/caches are mirrored into
  ~/crypto_research_sandbox (C:/Users/<you>, outside OneDrive) and every script
  runs THERE, one subprocess each. Secrets (.env, config*.json,
  alerts_config.json) and process locks are never copied. Excluded outright:
  executors / broker / funds scripts (30, 50, 53, 59, alt_executor, transfer_funds,
  close_small_positions, dead_mans_switch ...).

Output (repo/research_digests/<horizon>_<YYYYmmdd_HHMM>/):
  digest.md            <- feed THIS to the summarizer bot (LLM-ready, size-capped)
  digest.json          structured version (snapshot, job status, file index)
  market_snapshot.csv  per-asset price / returns / vol / funding / OI table
  logs/<job>.txt       full stdout+stderr of every script
  tables/*.csv         CSVs the scripts produced, filtered to the assets
  live_context/*.csv   bot logs (trades since CLEAN_DATA_START, key-level
                       breaks, shadow logs ...) filtered to assets + window
  figures/*.png        every matplotlib figure the scripts drew
  research_digests/latest_<horizon>.md is a copy of the newest digest.md.

Usage:
  python research_digest.py --horizon 1w                 # default 7 assets, core tier
  python research_digest.py --horizon 3d --tier quick    # fast subset
  python research_digest.py --horizon 1m                 # full tier: + 16_backtesting (per asset)
  python research_digest.py --horizon 1m --tier extra    # + whole-universe scans (NOT limited
                                                         #   to the assets; opt-in only)
  python research_digest.py --assets BTC ETH --only 2 9 forecast_ladder
  python research_digest.py --list

Scheduling (Windows Task Scheduler, via run_research_digest.cmd which cd's to
the repo and appends output to research_digests\\scheduler_<horizon>.log):
  schtasks /Create /TN "QuantDigest_3d" /SC DAILY /MO 3 /ST 06:00 /TR "<repo>\\run_research_digest.cmd 3d"
  schtasks /Create /TN "QuantDigest_1w" /SC WEEKLY /D SUN /ST 06:30 /TR "<repo>\\run_research_digest.cmd 1w"
  schtasks /Create /TN "QuantDigest_1m" /SC MONTHLY /D 1 /ST 07:00 /TR "<repo>\\run_research_digest.cmd 1m"
  (then Set-ScheduledTask with -StartWhenAvailable -WakeToRun so a sleeping PC
  still runs them). Overlapping runs are serialized by a lock file.
================================================================
"""

import argparse
import concurrent.futures as cf
import datetime as _dt
import json
import os
import re
import shutil
import subprocess
import sys
import time
import traceback

REPO_DIR = os.path.dirname(os.path.abspath(__file__))
DIGEST_ROOT = os.path.join(REPO_DIR, "research_digests")
# NOT under %LOCALAPPDATA%: the Microsoft Store Python silently redirects AppData
# writes into its private Packages/.../LocalCache folder, invisible to other tools.
SANDBOX_DIR = os.path.join(os.path.expanduser("~"), "crypto_research_sandbox")

DEFAULT_ASSETS = ["BTC", "ETH", "SOL", "XRP", "HYPE", "ZEC", "PAXG"]
HORIZON_DAYS = {"3d": 3, "1w": 7, "1m": 30}

# ── what goes into / stays out of the sandbox ───────────────────────────────
SYNC_DIRS = ["cache", ".cache"]
SYNC_EXT = (".py", ".csv", ".json", ".pkl", ".parquet")
NEVER_COPY = re.compile(r"^(\.env.*|config.*\.json|alerts_config\.json|\.process_lock.*|.*\.bak)$",
                        re.IGNORECASE)

# ── job registry ────────────────────────────────────────────────────────────
# kind: "suite" = reads data_loader.SYMBOLS (overridden to the assets)
#       "study" = own asset list, patched/argv'd to the assets
#       "universe" = scans the whole liquid universe; output filtered afterwards
# tiers: quick < core < full
def J(jid, module, desc, tier="core", kind="suite", argv=None, patch=None, timeout=None,
      split=False):
    # split=True: one subprocess PER ASSET (run in parallel) for slow per-ticker scripts
    return dict(id=str(jid), module=module, desc=desc, tier=tier, kind=kind,
                argv=argv or [], patch=patch, timeout=timeout, split=split)

JOBS = [
    # Distribution / tail risk / vol
    J(1,  "1_density_distribution_analysis", "Density distribution & portfolio optimisation", "quick"),
    J(2,  "2_extreme_value_analysis",        "Extreme value theory (block maxima + POT)", "quick"),
    J(3,  "3_montecarlo_options_pricing",    "Monte Carlo options pricing"),
    J(9,  "9_volatility_models",             "GARCH-family volatility models", "quick"),
    J(12, "12_advanced_options",             "Advanced options (CRR, exotics, IV surface)"),
    J(13, "13_portfolio_optimizer",          "Portfolio optimisation (Markowitz + risk parity)"),
    J(14, "14_quantile_trading",             "Quantile trading (regime-gated)", "quick"),
    J(15, "15_regime_detection",             "Market regime detection (HMM)", "quick"),
    # ~20 min PER TICKER (7 strategies, TradePlanner ones re-run the planner per bar):
    # monthly only, with a long timeout
    J(16, "16_backtesting",                  "Backtesting engine (strategies per ticker)", "full",
      timeout=2 * 3600, split=True),
    J(18, "18_copula_risk",                  "Copula correlation risk"),
    J(20, "20_adaptive_forecast",            "Adaptive forecast (observer + MRAC)", "quick"),
    J(21, "21_optimal_control",              "Optimal position control (LQR/H-inf)"),
    J(23, "23_ml_alpha_model",               "ML alpha model (ridge/lasso)"),
    J(24, "24_classification_signals",       "Classification signals (perceptron/SVM/MLP)"),
    J(25, "25_ml_forecast_signal",           "ML forecast signal (confidence-gated logit)"),
    J(26, "26_walkforward_validation",       "Walk-forward forecast validation", "quick"),
    J(28, "28_pairs_trading",                "Cointegration / pairs trading"),
    # Bayesian / estimation / detection
    J(31, "31_bayesian_fundamentals",        "Bayesian fundamentals (NIG, Bayes factors)"),
    J(32, "32_bayesian_regression_classification", "Laplace Bayesian regression/classification"),
    J(33, "33_variational_and_ep",           "Variational Bayes GMM + EP"),
    J(34, "34_mcmc_bayesian_garch",          "Bayesian GARCH (MCMC)", timeout=1800),
    J(35, "35_importance_rejection_sampling","Importance / rejection sampling"),
    J(36, "36_mixture_models_regime",        "EM GMM vs HMM regimes"),
    J(37, "37_gaussian_processes",           "Gaussian process regression/classification"),
    # tunes 25's conf threshold against 16's Sharpe on BTC/ETH: >30 min -> monthly only
    J(38, "38_bayesian_optimization_tuning", "Bayesian optimisation threshold tuning", "full",
      timeout=2 * 3600),
    J(39, "39_estimator_performance_crlb",   "Estimator performance / CRLB"),
    J(40, "40_mle_linear_models",            "MLE linear models, Fisher vs bootstrap"),
    J(41, "41_noninformative_priors_asymptotics", "Jeffreys prior, Bernstein-von Mises"),
    J(42, "42_kalman_smoother",              "Kalman RTS smoother"),
    J(43, "43_bayesian_detection_chernoff",  "Bayesian detection + Chernoff bound"),
    J(44, "44_multiple_hypothesis_testing",  "Multiple hypothesis testing (BH-FDR)"),
    J(45, "45_neyman_pearson_detection",     "Neyman-Pearson detection + GLRT"),
    # Transitions / cascades / spectral
    J(46, "46_critical_transition_indicators", "Critical transition early-warning signals"),
    J(47, "47_lppl_bubble_model",            "LPPL bubble/crash model"),
    J(51, "51_hawkes_cascade_model",         "Hawkes cascade/breakout model",
      patch={"NAMED_TICKERS": "$ASSETS"}),
    J(55, "55_jump_aware_hedge_ratio",       "Jump-aware hedge ratio"),
    # 56/57/62 run the real generate_plan() walk-forward: 7-14 min PER TICKER -> one job per asset
    J(56, "56_regime_method_comparison",     "Regime method comparison", argv=["--tickers", "$ASSETS"],
      timeout=3600, split=True),
    J(57, "57_regime_method_selector",       "Regime method selector", argv=["--tickers", "$ASSETS"],
      timeout=3600, split=True),
    J(58, "58_spectral_analysis",            "Spectral analysis (returns)", argv=["--tickers", "$ASSETS"]),
    J(61, "61_online_uncertainty_rbf",       "Online uncertainty (RBF)"),
    J(62, "62_strategy_selector",            "Per-ticker strategy selector (validated)",
      argv=["--tickers", "$ASSETS", "--no-png"], timeout=3600, split=True),
    # Synthesis (after the models above, same as run.py's REPORT_TAIL)
    J(17, "17_trade_planner",                "Trade planner (synthesis of the suite)", "quick"),
    J(29, "29_live_accuracy_check",          "Live accuracy check (paper + prediction log)"),
    # Standalone forecast / level studies
    J("forecast_ladder", "forecast_ladder",  "Range forecasts 15m -> 1 month", "quick", "study",
      patch={"quantile_ladder.traded_coins": "$COINS_DICT"}),
    J("quantile_ladder", "quantile_ladder",  "Quantile price ladder 1h -> 1y + S/R", "quick", "study",
      argv=["--coins", "$ASSETS"]),
    J("traded_assets_forecast", "traded_assets_forecast",
      "Neutral-model price ranges 1d -> 1y + directional read", "quick", "study",
      patch={"traded_assets": "$ASSETS_FN"}),
    J("key_levels", "key_levels",            "Key support/resistance levels (rebuilt)", "quick", "study",
      argv=["--refresh", "--coins", "$ASSETS_CSV"]),
    J("big_picture", "big_picture",          "Market-wide BULL/NEUTRAL/BEAR bias", "quick", "study"),
    # gold/PAXG as the long-history proxy: elections by party outcome, CPI/PPI, FOMC
    J("gold_macro_study", "gold_macro_study", "Gold macro & political event study (elections, CPI/PPI, FOMC)",
      "core", "study", timeout=1800),
    # Universe-wide screeners / studies (whole liquid universe; output filtered)
    J(27, "27_momentum_screener",            "Momentum breakout / exhaustion screener", "extra", "universe"),
    J("weekly_rsi_study", "weekly_rsi_study", "Weekly RSI study", "extra", "universe", timeout=2400),
    J("vol_bands_study", "vol_bands_study",  "Volatility bands study", "extra", "universe", timeout=2400),
    J("squeeze_compression_study", "squeeze_compression_study", "Squeeze compression study",
      "extra", "universe", timeout=2400),
]
SYNTHESIS_LAST = ["17", "29"]           # run after everything else
# run BEFORE everything else: forecast_ladder copies its 1d/1w/1m rows from
# traded_assets_forecast.csv, and quantile_ladder reads key_levels.json.
PREREQS = ["traded_assets_forecast", "key_levels"]
TIER_RANK = {"quick": 0, "core": 1, "full": 2, "extra": 3}   # extra = whole-universe scans, opt-in

# Bot logs pulled in as context (not produced by this run): (file, time column)
LIVE_CONTEXT = [
    ("main_trades_log.csv", "opened_utc"),
    ("key_levels_log.csv", "timestamp"),
    ("shadow_alt_strategies_log.csv", "timestamp"),
    ("shadow_key_levels_log.csv", "timestamp"),
    ("shadow_weekly_rsi_log.csv", "timestamp"),
    ("shadow_efficiency_ratio_log.csv", "timestamp"),
    ("shadow_quantile_tranche_log.csv", "timestamp"),
    ("shadow_trade_context_log.csv", "timestamp"),
    ("book_pressure_log.csv", "timestamp"),
    ("orderbook_imbalance_weighted_log.csv", "timestamp"),
    ("token_unlock_calendar.csv", None),          # filtered to FUTURE dates instead
]
ASSET_COLS = ["asset", "ticker", "coin", "key", "symbol", "pair"]


# ============================================================
# sandbox
# ============================================================
def _want(name):
    return name.lower().endswith(SYNC_EXT) and not NEVER_COPY.match(name)


def _copy_if_changed(src, dst):
    try:
        s = os.stat(src)
        if os.path.exists(dst):
            d = os.stat(dst)
            if d.st_size == s.st_size and abs(d.st_mtime - s.st_mtime) < 1:
                return 0
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copy2(src, dst)
        return 1
    except (PermissionError, OSError) as e:       # file mid-write by the live bot
        print(f"  [sync] skip {os.path.basename(src)}: {e}")
        return 0


def sync_sandbox():
    t0, n = time.time(), 0
    os.makedirs(SANDBOX_DIR, exist_ok=True)
    for name in os.listdir(REPO_DIR):
        p = os.path.join(REPO_DIR, name)
        if os.path.isfile(p) and _want(name):
            n += _copy_if_changed(p, os.path.join(SANDBOX_DIR, name))
    for d in SYNC_DIRS:
        src_root = os.path.join(REPO_DIR, d)
        for root, _, files in os.walk(src_root):
            rel = os.path.relpath(root, REPO_DIR)
            for f in files:
                if NEVER_COPY.match(f):
                    continue
                n += _copy_if_changed(os.path.join(root, f), os.path.join(SANDBOX_DIR, rel, f))
    # leftover secrets from an older sync, just in case
    for name in os.listdir(SANDBOX_DIR):
        if NEVER_COPY.match(name) and os.path.isfile(os.path.join(SANDBOX_DIR, name)):
            os.remove(os.path.join(SANDBOX_DIR, name))
    os.makedirs(os.path.join(SANDBOX_DIR, "reports"), exist_ok=True)
    print(f"[digest] sandbox synced: {n} file(s) updated in {time.time()-t0:.1f}s -> {SANDBOX_DIR}")


# ============================================================
# child process: runs ONE job inside the sandbox
# ============================================================
def _expand(v, assets):
    if v == "$ASSETS":
        return list(assets)
    if v == "$ASSETS_CSV":
        return ",".join(assets)
    if v == "$COINS_DICT":
        return lambda: {a: 0 for a in assets}
    if v == "$ASSETS_FN":
        return lambda: list(assets)
    return v


def child_main(spec_path):
    with open(spec_path, encoding="utf-8") as f:
        spec = json.load(f)
    assets, out_dir = spec["assets"], spec["out_dir"]
    sys.path.insert(0, os.getcwd())
    import warnings
    warnings.filterwarnings("ignore")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.show = lambda *a, **k: None

    import data_loader as dl
    missing = [a for a in assets if a not in dl.COMMON_SYMBOLS and a not in dl.SYMBOLS]
    if missing:
        print(f"[child] WARNING not on Hyperliquid symbol lists: {missing}")
    lookup = {**dl.COMMON_SYMBOLS, **dl.SYMBOLS}
    dl.SYMBOLS = {a: lookup.get(a, f"{a}/USDC:USDC") for a in assets}

    job = spec["job"]
    result = {"figures": []}
    try:
        if job["module"] == "_warm":
            dl.load_all_assets(symbols=dl.SYMBOLS, verbose=True)
        elif job["module"] == "_snapshot":
            dl._QUIET = True
            snap = market_snapshot(dl, assets, spec["window_days"])
            with open(os.path.join(out_dir, "_snapshot.json"), "w", encoding="utf-8") as f:
                json.dump(snap, f, indent=1, default=str)
        else:
            dl._QUIET = True
            import importlib
            argv = []
            for a in job["argv"]:
                x = _expand(a, assets)
                argv += x if isinstance(x, list) else [x]
            # patches on OTHER modules must exist before the job module imports them
            for key, val in (job.get("patch") or {}).items():
                if "." in key:
                    m, attr = key.rsplit(".", 1)
                    setattr(importlib.import_module(m), attr, _expand(val, assets))
            mod = importlib.import_module(job["module"])
            for key, val in (job.get("patch") or {}).items():
                if "." not in key:
                    setattr(mod, key, _expand(val, assets))
            sys.argv = [job["module"] + ".py"] + argv
            if hasattr(mod, "main"):
                mod.main()
            else:
                # CLI lives only under `if __name__ == "__main__"` (e.g. key_levels):
                # execute the file as a script. Dotted patches above still apply,
                # since the other modules it imports are already in sys.modules.
                import runpy
                runpy.run_path(os.path.join(os.getcwd(), job["module"] + ".py"), run_name="__main__")
    except SystemExit as e:
        if e.code not in (0, None):
            raise
    finally:
        fig_dir = os.path.join(out_dir, "figures")
        os.makedirs(fig_dir, exist_ok=True)
        for i, num in enumerate(plt.get_fignums(), 1):
            p = os.path.join(fig_dir, f"{job['id']}_{i:02d}.png")
            try:
                plt.figure(num).savefig(p, dpi=70, bbox_inches="tight")
                result["figures"].append(os.path.basename(p))
            except Exception as e:
                print(f"[child] figure {i} not saved: {e}")
        plt.close("all")
        with open(spec_path + ".result.json", "w", encoding="utf-8") as f:
            json.dump(result, f)


# ============================================================
# market snapshot (computed in the child, from sandbox data)
# ============================================================
def market_snapshot(dl, assets, window):
    import numpy as np
    import pandas as pd
    rows = []
    btc = dl.fetch_ohlcv(dl.SYMBOLS.get("BTC", "BTC/USDC:USDC"), 1000)
    btc_r = btc["log_return"] if btc is not None else None
    oi = None
    oi_path = os.path.join(os.getcwd(), "oi_snapshot_log.csv")
    if os.path.exists(oi_path):
        oi = pd.read_csv(oi_path, usecols=["timestamp", "coin", "open_interest", "funding",
                                            "mark_px", "day_ntl_vlm"])
        oi = oi[oi.coin.isin(assets)]
        oi["timestamp"] = pd.to_datetime(oi["timestamp"], errors="coerce")
    for a in assets:
        r = {"asset": a}
        try:
            df = dl.fetch_ohlcv(dl.SYMBOLS[a], 1000)
            if df is None or len(df) < 40:
                r["error"] = "no daily data"
                rows.append(r)
                continue
            c, lr = df["close"], df["log_return"]
            px = float(c.iloc[-1])
            r.update(price=px, as_of=str(df.index[-1].date()), history_days=len(df))
            for d in (1, window, 7, 30, 90, 365):
                if len(c) > d:
                    r[f"ret_{d}d_pct"] = round((px / c.iloc[-1 - d] - 1) * 100, 2)
            # window return ranked against every past window of the same length
            if len(c) > window + 60:
                wr = np.log(c).diff(window).dropna()
                r[f"ret_{window}d_percentile"] = round(float((wr < wr.iloc[-1]).mean() * 100), 1)
            r[f"rvol_{window}d_ann_pct"] = round(float(lr.iloc[-window:].std() * np.sqrt(365) * 100), 1) if window >= 3 else None
            r["rvol_30d_ann_pct"] = round(float(lr.iloc[-30:].std() * np.sqrt(365) * 100), 1)
            r["rvol_90d_ann_pct"] = round(float(lr.iloc[-90:].std() * np.sqrt(365) * 100), 1)
            hi90, lo90 = float(df["high"].iloc[-90:].max()), float(df["low"].iloc[-90:].min())
            hi365, lo365 = float(df["high"].iloc[-365:].max()), float(df["low"].iloc[-365:].min())
            r["dd_from_90d_high_pct"] = round((px / hi90 - 1) * 100, 2)
            r["above_90d_low_pct"] = round((px / lo90 - 1) * 100, 2)
            r["pos_in_365d_range_pct"] = round((px - lo365) / (hi365 - lo365) * 100, 1) if hi365 > lo365 else None
            for n in (20, 50, 200):
                if len(c) >= n:
                    r[f"vs_sma{n}_pct"] = round((px / c.iloc[-n:].mean() - 1) * 100, 2)
            tr = pd.concat([df["high"] - df["low"], (df["high"] - c.shift()).abs(),
                            (df["low"] - c.shift()).abs()], axis=1).max(axis=1)
            r["atr14_pct"] = round(float(tr.iloc[-14:].mean() / px * 100), 2)
            v = df["volume"] * c
            r[f"dollar_vol_{window}d_vs_90d"] = round(float(v.iloc[-window:].mean() / v.iloc[-90:].mean()), 2)
            if btc_r is not None and a != "BTC":
                j = pd.concat([lr, btc_r], axis=1, join="inner").iloc[-90:]
                if len(j) > 30:
                    r["corr_btc_90d"] = round(float(j.corr().iloc[0, 1]), 2)
                    r["beta_btc_90d"] = round(float(j.cov().iloc[0, 1] / j.iloc[:, 1].var()), 2)
            if oi is not None:
                o = oi[oi.coin == a].dropna(subset=["timestamp"]).sort_values("timestamp")
                if len(o):
                    last = o.iloc[-1]
                    since = o[o.timestamp >= last.timestamp - pd.Timedelta(days=window)]
                    r["oi_usd"] = round(float(last.open_interest * last.mark_px))
                    if len(since) > 1:
                        first = since.iloc[0]
                        r[f"oi_change_{window}d_pct"] = round((last.open_interest / first.open_interest - 1) * 100, 2) \
                            if first.open_interest else None
                        # hourly funding rate -> annualised
                        r[f"funding_avg_{window}d_ann_pct"] = round(float(since.funding.mean() * 24 * 365 * 100), 2)
                    r["funding_now_ann_pct"] = round(float(last.funding * 24 * 365 * 100), 2)
                    r["oi_log_covers_days"] = round((last.timestamp - o.timestamp.iloc[0]).total_seconds() / 86400, 1)
        except Exception as e:
            r["error"] = f"{type(e).__name__}: {e}"[:200]
        rows.append(r)
    return rows


# ============================================================
# parent: orchestration
# ============================================================
def run_job(job, assets, out_dir, window, default_timeout):
    spec_dir = os.path.join(out_dir, "_specs")
    os.makedirs(spec_dir, exist_ok=True)
    spec_path = os.path.join(spec_dir, f"{job['id']}.json")
    with open(spec_path, "w", encoding="utf-8") as f:
        json.dump(dict(job=job, assets=job.get("assets") or assets, out_dir=out_dir,
                       window_days=window), f)
    log_path = os.path.join(out_dir, "logs", f"{job['id']}.txt")
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    # 1 BLAS/OpenMP thread per script: N parallel scripts x 8 numpy threads each
    # oversubscribes the CPU and is slower overall than N single-threaded ones
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUTF8="1", MPLBACKEND="Agg",
               PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
               OPENBLAS_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1", LOKY_MAX_CPU_COUNT="1")
    # below-normal priority: the live bot (30_live_executor) always gets the CPU first
    flags = getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0)
    timeout = job.get("timeout") or default_timeout
    t0 = time.time()
    status = "ok"
    with open(log_path, "w", encoding="utf-8", errors="replace") as log:
        try:
            p = subprocess.run([sys.executable, "-u", os.path.join(SANDBOX_DIR, "research_digest.py"),
                                "--_child", spec_path],
                               cwd=SANDBOX_DIR, env=env, stdout=log, stderr=subprocess.STDOUT,
                               stdin=subprocess.DEVNULL, timeout=timeout, creationflags=flags)
            if p.returncode != 0:
                status = f"error (exit {p.returncode})"
        except subprocess.TimeoutExpired:
            status = f"timeout ({timeout}s)"
            log.write(f"\n[digest] KILLED after {timeout}s timeout\n")
    figs = []
    try:
        with open(spec_path + ".result.json", encoding="utf-8") as f:
            figs = json.load(f).get("figures", [])
    except Exception:
        pass
    return dict(id=job["id"], module=job["module"], desc=job["desc"], kind=job["kind"],
                status=status, seconds=round(time.time() - t0, 1), figures=figs,
                log=os.path.relpath(log_path, out_dir))


def scope_check(results, assets, out_dir):
    """Flag any Hyperliquid coin OTHER than the assets that shows up in a script's
    output -- proof the run stayed on the asset list (big_picture's market-breadth
    basket is the one known, intended exception)."""
    names = set()
    for p in (os.path.join(SANDBOX_DIR, ".cache", "last_universe.json"),
              os.path.join(SANDBOX_DIR, "cache", "last_universe.json")):
        try:
            with open(p, encoding="utf-8") as f:
                names |= {k.upper() for k in json.load(f)["symbols"]}
        except Exception:
            pass
    # words that are also coin tickers but appear in normal output
    names -= {a.upper() for a in assets} | {"ALL", "ME", "IO", "S", "W", "ZK", "OM", "TST", "MAX",
                                             "MOVE", "BIG", "USUAL", "STRK", "TURBO", "NOT", "ANIME"}
    names = {n for n in names if len(n) >= 3}
    for r in results:
        try:
            with open(os.path.join(out_dir, r["log"]), encoding="utf-8", errors="replace") as f:
                words = set(re.findall(r"[A-Za-z0-9]{3,12}", f.read()))
            hits = sorted(n for n in names if n in words)
        except Exception:
            hits = []
        r["other_coins"] = hits
    return names


def _asset_mask(df, assets):
    import pandas as pd
    aset = {a.upper() for a in assets}
    for col in ASSET_COLS:
        if col in df.columns:
            s = df[col].astype(str).str.upper()
            toks = s.str.replace(r"[/:\-]", " ", regex=True).str.split()
            return toks.apply(lambda t: bool(aset & set(t)) if isinstance(t, list) else False)
    return pd.Series(True, index=df.index)      # no asset column -> keep all (market-wide)


def collect_tables(run_start, assets, out_dir, max_rows=400):
    """CSVs the scripts wrote in the sandbox during this run, filtered to the assets."""
    import pandas as pd
    tdir = os.path.join(out_dir, "tables")
    os.makedirs(tdir, exist_ok=True)
    found = []
    for root in (SANDBOX_DIR, os.path.join(SANDBOX_DIR, "reports")):
        for name in sorted(os.listdir(root)):
            p = os.path.join(root, name)
            if not (name.endswith(".csv") and os.path.isfile(p) and os.path.getmtime(p) >= run_start):
                continue
            try:
                df = pd.read_csv(p, low_memory=False)
            except Exception as e:
                found.append(dict(file=name, error=str(e)[:120]))
                continue
            sub = df[_asset_mask(df, assets)]
            if len(sub) > max_rows:
                sub = sub.tail(max_rows)
            sub.to_csv(os.path.join(tdir, name), index=False)
            found.append(dict(file=name, rows_total=len(df), rows_kept=len(sub)))
    # small JSON state the scripts rebuilt this run (key_levels.json, big_picture_state.json)
    for name in JSON_OUTPUTS:
        p = os.path.join(SANDBOX_DIR, name)
        if not (os.path.isfile(p) and os.path.getmtime(p) >= run_start):
            continue
        try:
            with open(p, encoding="utf-8") as f:
                d = json.load(f)
            if isinstance(d.get("coins"), dict):
                keep = {a.upper() for a in assets}
                d["coins"] = {k: v for k, v in d["coins"].items() if k.upper() in keep}
            with open(os.path.join(tdir, name), "w", encoding="utf-8") as f:
                json.dump(d, f, indent=1, default=str)
            found.append(dict(file=name, json=True))
        except Exception as e:
            found.append(dict(file=name, error=str(e)[:120]))
    return found


JSON_OUTPUTS = ["key_levels.json", "big_picture_state.json"]
LIVE_CONSOLE_LOG = os.path.join(REPO_DIR, "bot_logs", "main_live.log")
CYCLE_MARKER = re.compile(r"SCRIPT 30 \S{1,3} LIVE ORDER EXECUTION")  # dash byte varies by console encoding


def live_console_excerpt(out_dir, budget=8000, tail_bytes=3_000_000):
    """Latest full cycle of the running live bot's console log (read-only, tail only --
    the file is ~300 MB). Also keeps the last few track-record lines."""
    if not os.path.exists(LIVE_CONSOLE_LOG):
        return None
    with open(LIVE_CONSOLE_LOG, "rb") as f:
        f.seek(max(0, os.path.getsize(LIVE_CONSOLE_LOG) - tail_bytes))
        raw = f.read()
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        text = raw.decode("cp1252", errors="replace")
    text = _ANSI.sub("", text)
    starts = [m.start() for m in CYCLE_MARKER.finditer(text)]
    # the newest cycle may still be printing -> use the last COMPLETE one plus the current one
    block = text[starts[-2]:] if len(starts) >= 2 else text[-budget:]
    lines = [ln for ln in block.splitlines() if ln.strip()]
    block = "\n".join(lines)
    if len(block) > budget:
        block = block[:budget // 2] + "\n... [trimmed] ...\n" + block[-budget // 2:]
    with open(os.path.join(out_dir, "live_context", "live_console_tail.txt"), "w", encoding="utf-8") as f:
        f.write(text[-200_000:])
    mtime = _dt.datetime.fromtimestamp(os.path.getmtime(LIVE_CONSOLE_LOG), _dt.timezone.utc)
    return dict(updated_utc=mtime.isoformat(timespec="seconds"), text=block)


def collect_live_context(assets, window, out_dir):
    import pandas as pd
    cdir = os.path.join(out_dir, "live_context")
    os.makedirs(cdir, exist_ok=True)
    try:
        sys.path.insert(0, REPO_DIR)
        from data_epochs import CLEAN_DATA_START
    except Exception:
        CLEAN_DATA_START = None
    now = pd.Timestamp.utcnow().tz_localize(None)
    since_window = now - pd.Timedelta(days=window)
    out = []
    for name, tcol in LIVE_CONTEXT:
        p = os.path.join(SANDBOX_DIR, name)
        if not os.path.exists(p):
            continue
        try:
            df = pd.read_csv(p, low_memory=False)
            df = df[_asset_mask(df, assets)]
            if name == "main_trades_log.csv":
                # trade ledger: whole current data epoch, not just the window
                # (older wallets' logs contain manual trades -- see data_epochs)
                ts = pd.to_datetime(df[tcol], errors="coerce")
                if CLEAN_DATA_START:
                    df = df[ts >= pd.Timestamp(CLEAN_DATA_START)]
                scope = f"since CLEAN_DATA_START {CLEAN_DATA_START}"
            elif tcol is None:
                d = pd.to_datetime(df.get("date"), errors="coerce")
                df = df[(d >= now.normalize()) & (d <= now + pd.Timedelta(days=90))]
                scope = "next 90 days"
            else:
                ts = pd.to_datetime(df[tcol], errors="coerce", utc=True,
                                    format="mixed").dt.tz_localize(None)
                df = df[ts >= since_window]
                scope = f"last {window}d"
            df.to_csv(os.path.join(cdir, name), index=False)
            out.append(dict(file=name, rows=len(df), scope=scope))
        except Exception as e:
            out.append(dict(file=name, error=str(e)[:120]))
    return out


# ── digest.md ───────────────────────────────────────────────────────────────
_ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
_NOISE = re.compile(r"(\r|^\s*\d+%\|.*\||it/s\]|s/it\]|Warning: |FutureWarning|DeprecationWarning|"
                    r"warnings\.warn|^\s*$)")


def excerpt(path, budget):
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            lines = [_ANSI.sub("", ln.rstrip()) for ln in f]
    except FileNotFoundError:
        return "(no log)"
    lines = [ln for ln in lines if not _NOISE.search(ln)]
    text = "\n".join(lines)
    if len(text) <= budget:
        return text
    head, tail = text[: budget // 4], text[-(budget * 3 // 4):]
    cut = len(text) - len(head) - len(tail)
    return f"{head}\n... [{cut:,} chars trimmed -- full output in the log file] ...\n{tail}"


def md_table(rows, cols=None, max_rows=60):
    if not rows:
        return "(none)\n"
    cols = cols or list(dict.fromkeys(k for r in rows for k in r))
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in rows[:max_rows]:
        out.append("| " + " | ".join("" if r.get(c) is None else str(r.get(c)) for c in cols) + " |")
    if len(rows) > max_rows:
        out.append(f"\n({len(rows) - max_rows} more rows in the CSV)")
    return "\n".join(out) + "\n"


def csv_as_md(path, max_rows=40, max_cols=18):
    import pandas as pd
    try:
        df = pd.read_csv(path, low_memory=False)
    except Exception as e:
        return f"(unreadable: {e})\n"
    if df.empty:
        return "(no rows for these assets)\n"
    note = ""
    if df.shape[1] > max_cols:
        note = f"(first {max_cols} of {df.shape[1]} columns shown)\n"
        df = df.iloc[:, :max_cols]
    if len(df) > max_rows:
        note += f"(last {max_rows} of {len(df)} rows shown)\n"
        df = df.tail(max_rows)
    df = df.round(4)
    return note + md_table(df.astype(object).where(df.notna(), None).to_dict("records"), list(df.columns), max_rows)


PEER_FINDINGS_DIR = os.path.join(DIGEST_ROOT, "peer_findings")


def load_peer_findings(max_chars=12000):
    """Other research sessions drop .md/.txt findings into research_digests/peer_findings/;
    each one goes into the digest under its own heading."""
    os.makedirs(PEER_FINDINGS_DIR, exist_ok=True)
    out = []
    for name in sorted(os.listdir(PEER_FINDINGS_DIR)):
        if name.lower().endswith((".md", ".txt")):
            with open(os.path.join(PEER_FINDINGS_DIR, name), encoding="utf-8", errors="replace") as f:
                txt = f.read()
            out.append((name, txt[:max_chars] + ("\n... [trimmed]" if len(txt) > max_chars else "")))
    return out


def previous_snapshot(horizon):
    p = os.path.join(DIGEST_ROOT, f"latest_{horizon}.json")
    try:
        with open(p, encoding="utf-8") as f:
            d = json.load(f)
        return d.get("generated_utc"), {r["asset"]: r for r in d.get("snapshot", [])}
    except Exception:
        return None, {}


def write_digest(out_dir, meta, snapshot, results, tables, context, per_script_chars):
    prev_ts, prev = previous_snapshot(meta["horizon"])
    w = meta["window_days"]
    L = []
    L.append(f"# Quant research digest -- {meta['horizon']} ({meta['generated_utc'][:16]} UTC)\n")
    L.append(f"- Assets: {', '.join(meta['assets'])}")
    L.append(f"- Window: last {w} days | tier: {meta['tier']} | scripts run: {len(results)} "
             f"({sum(r['status'] == 'ok' for r in results)} ok)")
    L.append(f"- Data: Hyperliquid perps (daily + intraday), bot logs; trade ledger only since "
             f"the current data epoch (CLEAN_DATA_START).")
    L.append(f"- Bundle folder: `{out_dir}`\n")
    L.append("## Notes for the summarizer\n")
    L.append("- Every section below is raw script output. Range/volatility/tail models are the "
             "repo's validated outputs; this repo's own scoring finds directional forecasts "
             "(Kalman, GP, Bayes regression, EWMA) hit the sign about 50% of the time. Weigh "
             "direction calls accordingly and say so.")
    L.append("- Scripts marked error/timeout produced partial or no output -- do not infer from them.")
    L.append("- 'universe' scripts scanned the whole liquid universe; their tables are filtered to the assets.")
    L.append("- Blank support columns in support_resistance_levels (density_S*, pivot_S*) mean price is "
             "BELOW every density zone / pivot low in the lookback, i.e. no support level exists under "
             "price there. It is not missing data. Blank resistance columns mean the same above price.")
    L.append("- When two regime models disagree (e.g. 15 HMM vs 36 GMM), report both; neither is authoritative.")
    L.append("- 51 Hawkes: a branching ratio >= 1 is an unstable (non-stationary) fit; ignore its intensity.\n")

    L.append("## 1. Market snapshot\n")
    cols = ["asset", "price", "as_of", "ret_1d_pct", f"ret_{w}d_pct", "ret_30d_pct", "ret_90d_pct",
            "ret_365d_pct", f"ret_{w}d_percentile", f"rvol_{w}d_ann_pct", "rvol_30d_ann_pct",
            "rvol_90d_ann_pct", "atr14_pct", "dd_from_90d_high_pct", "pos_in_365d_range_pct",
            "vs_sma50_pct", "vs_sma200_pct", "corr_btc_90d", "beta_btc_90d",
            f"dollar_vol_{w}d_vs_90d", "oi_usd", f"oi_change_{w}d_pct", "funding_now_ann_pct",
            f"funding_avg_{w}d_ann_pct"]
    cols = list(dict.fromkeys(cols))
    cols = [c for c in cols if any(c in r for r in snapshot)]
    L.append(md_table(snapshot, cols))
    errs = [f"{r['asset']}: {r['error']}" for r in snapshot if r.get("error")]
    if errs:
        L.append("Snapshot errors: " + "; ".join(errs) + "\n")
    if prev:
        L.append(f"Price change since the previous {meta['horizon']} digest ({str(prev_ts)[:16]} UTC):\n")
        ch = []
        for r in snapshot:
            p0 = (prev.get(r["asset"]) or {}).get("price")
            if p0 and r.get("price"):
                ch.append(dict(asset=r["asset"], prev_price=p0, price=r["price"],
                               change_pct=round((r["price"] / p0 - 1) * 100, 2)))
        L.append(md_table(ch))

    L.append("## 2. Script run status\n")
    L.append(md_table([dict(id=r["id"], script=r["desc"], kind=r["kind"], status=r["status"],
                            seconds=r["seconds"], figures=len(r["figures"]),
                            other_coins_in_output=", ".join(r.get("other_coins") or []) or "none")
                       for r in results]))

    L.append("## 3. Tables produced this run (filtered to the assets)\n")
    for t in tables:
        if t.get("error"):
            L.append(f"### {t['file']}\n(unreadable: {t['error']})\n")
            continue
        if t.get("json"):
            with open(os.path.join(out_dir, "tables", t["file"]), encoding="utf-8") as f:
                body = f.read()
            L.append(f"### {t['file']}\n")
            if t["file"] == "key_levels.json":
                L.append("Empty `supports` = price is below every level in the lookback "
                         "(no support under price), not missing data.\n")
            L.append("```json\n" + body[:15000] + "\n```\n")
            continue
        L.append(f"### {t['file']}  ({t['rows_kept']} of {t['rows_total']} rows)\n")
        L.append(csv_as_md(os.path.join(out_dir, "tables", t["file"])))

    L.append("## 4. Live bot context\n")
    for c in context:
        if c.get("error"):
            L.append(f"### {c['file']}\n(unreadable: {c['error']})\n")
            continue
        L.append(f"### {c['file']}  ({c['rows']} rows, {c['scope']})\n")
        L.append(csv_as_md(os.path.join(out_dir, "live_context", c["file"]), max_rows=30))

    console = meta.get("live_console")
    if console:
        L.append(f"### Live bot console (bot_logs/main_live.log, last write {console['updated_utc'][:16]} UTC)\n")
        L.append("Latest cycles of the running 30_live_executor: account equity, open positions, "
                 "track record, signals. All coins, not just the digest assets.\n")
        L.append("```text\n" + console["text"] + "\n```\n")

    extra = meta.get("peer_findings") or []
    if extra:
        L.append("## 4b. Findings from other research sessions\n")
        for name, text in extra:
            L.append(f"### {name}\n")
            L.append(text + "\n")

    L.append("## 5. Script outputs\n")
    for r in results:
        L.append(f"### [{r['id']}] {r['desc']} -- {r['status']}, {r['seconds']}s\n")
        L.append("```text\n" + excerpt(os.path.join(out_dir, r["log"]), per_script_chars) + "\n```\n")

    md = "\n".join(L)
    with open(os.path.join(out_dir, "digest.md"), "w", encoding="utf-8") as f:
        f.write(md)
    return md


def select_jobs(tier, only, assets=None):
    if only:
        want = {str(x) for x in only}
        jobs = [j for j in JOBS if j["id"] in want or j["module"] in want]
        unknown = want - {j["id"] for j in jobs} - {j["module"] for j in jobs}
        if unknown:
            print(f"[digest] unknown job id(s): {sorted(unknown)}  (see --list)")
    else:
        jobs = [j for j in JOBS if TIER_RANK[j["tier"]] <= TIER_RANK[tier]]
    expanded = []
    for j in jobs:
        if j.get("split") and assets:
            for x in assets:
                expanded.append(dict(j, id=f"{j['id']}_{x}", desc=f"{j['desc']} [{x}]",
                                     assets=[x], group=j["id"]))
        else:
            expanded.append(j)
    jobs = expanded
    pre = [j for j in jobs if j["id"] in PREREQS]
    tail = [j for j in jobs if j["id"] in SYNTHESIS_LAST]
    body = [j for j in jobs if j not in pre and j not in tail]
    body.sort(key=lambda j: not j.get("split"))       # slowest (split) jobs start first
    return pre, body, tail


def _acquire_run_lock(max_wait_s=8 * 3600):
    """Exclusive OS-level lock on a file next to the sandbox. Released
    automatically by the OS if this process dies, so it can never go stale."""
    path = SANDBOX_DIR + ".lock"
    fh = open(path, "a+")
    if os.name == "nt":
        import msvcrt
        t0 = time.time()
        while True:
            try:
                fh.seek(0)
                msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
                return fh
            except OSError:
                if time.time() - t0 > max_wait_s:
                    sys.exit("[digest] another digest run still holds the lock after "
                             f"{max_wait_s // 3600}h -- giving up")
                if t0 + 1 > time.time():
                    print("[digest] another digest run is in progress -- waiting for it to finish")
                time.sleep(60)
    else:
        import fcntl
        fcntl.flock(fh, fcntl.LOCK_EX)
        return fh


def main():
    ap = argparse.ArgumentParser(description="Periodic quant research digest (read-only).")
    ap.add_argument("--horizon", choices=list(HORIZON_DAYS), default="1w")
    ap.add_argument("--assets", nargs="+", default=DEFAULT_ASSETS)
    ap.add_argument("--tier", choices=list(TIER_RANK), default=None,
                    help="quick | core | full (default: core; full for --horizon 1m)")
    ap.add_argument("--only", nargs="+", default=None, metavar="ID", help="run just these job ids")
    ap.add_argument("--jobs", type=int, default=4,
                    help="scripts run in parallel (default 4: ~0.5 GB RAM each, run at "
                         "below-normal priority with 1 math thread each)")
    ap.add_argument("--timeout", type=int, default=1200, help="per-script timeout, seconds")
    ap.add_argument("--per-script-chars", type=int, default=6000,
                    help="max characters of each script's output inside digest.md")
    ap.add_argument("--no-sync", action="store_true", help="reuse the sandbox as-is")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--_child", default=None, help=argparse.SUPPRESS)
    a = ap.parse_args()

    if a._child:
        return child_main(a._child)
    if a.list:
        for j in JOBS:
            print(f"  {j['id']:>26}  [{j['tier']:<5} {j['kind']:<8}] {j['desc']}")
        return

    # one digest at a time: the scheduled 3d / 1w / 1m runs can land on the same
    # day and would otherwise trample each other's shared sandbox
    _lock_fh = _acquire_run_lock()  # noqa: F841 -- held (open) until the process exits

    assets = [x.upper() for x in a.assets]
    tier = a.tier or ("full" if a.horizon == "1m" else "core")
    window = HORIZON_DAYS[a.horizon]
    gen = _dt.datetime.now(_dt.timezone.utc)
    out_dir = os.path.join(DIGEST_ROOT, f"{a.horizon}_{gen.strftime('%Y%m%d_%H%M')}")
    os.makedirs(out_dir, exist_ok=True)
    print(f"[digest] horizon={a.horizon} window={window}d tier={tier} assets={assets}\n"
          f"[digest] output -> {out_dir}")

    if not a.no_sync:
        sync_sandbox()
    else:
        shutil.copy2(os.path.abspath(__file__), os.path.join(SANDBOX_DIR, "research_digest.py"))
    run_start = time.time() - 2

    warm = run_job(dict(id="_warm", module="_warm", desc="Pre-fetch daily data", kind="setup",
                        argv=[], patch=None, timeout=900), assets, out_dir, window, a.timeout)
    print(f"  [{warm['status']:>8}] {warm['seconds']:>6.1f}s  data warm-up")
    snap_res = run_job(dict(id="_snapshot", module="_snapshot", desc="Market snapshot", kind="setup",
                            argv=[], patch=None, timeout=900), assets, out_dir, window, a.timeout)
    print(f"  [{snap_res['status']:>8}] {snap_res['seconds']:>6.1f}s  market snapshot")
    try:
        with open(os.path.join(out_dir, "_snapshot.json"), encoding="utf-8") as f:
            snapshot = json.load(f)
    except Exception:
        snapshot = [dict(asset=x, error="snapshot failed -- see logs/_snapshot.txt") for x in assets]

    pre, body, tail = select_jobs(tier, a.only, assets)
    order = {j["id"]: i for i, j in enumerate(pre + body + tail)}
    results = []

    def _report(r):
        print(f"  [{r['status']:>8}] {r['seconds']:>6.1f}s  {r['id']:<24} {r['desc']}", flush=True)
        results.append(r)

    for stage in (pre, body):
        with cf.ThreadPoolExecutor(max_workers=max(1, a.jobs)) as pool:
            futs = [pool.submit(run_job, j, assets, out_dir, window, a.timeout) for j in stage]
            for f in cf.as_completed(futs):
                _report(f.result())
    for j in tail:                                   # synthesis scripts last, sequential
        _report(run_job(j, assets, out_dir, window, a.timeout))
    results.sort(key=lambda r: order.get(r["id"], 999))

    scope_check(results, assets, out_dir)
    tables = collect_tables(run_start, assets, out_dir)
    context = collect_live_context(assets, window, out_dir)

    import pandas as pd
    pd.DataFrame(snapshot).to_csv(os.path.join(out_dir, "market_snapshot.csv"), index=False)
    try:
        console = live_console_excerpt(out_dir)
    except Exception as e:
        console = dict(updated_utc="?", text=f"(could not read live console log: {e})")
    meta = dict(horizon=a.horizon, window_days=window, tier=tier, assets=assets,
                generated_utc=gen.isoformat(timespec="seconds"), sandbox=SANDBOX_DIR,
                live_console=console, peer_findings=load_peer_findings())
    md = write_digest(out_dir, meta, snapshot, results, tables, context, a.per_script_chars)
    bundle = dict(**meta, snapshot=snapshot, jobs=results, tables=tables, live_context=context,
                  setup=[warm, snap_res])
    with open(os.path.join(out_dir, "digest.json"), "w", encoding="utf-8") as f:
        json.dump(bundle, f, indent=1, default=str)
    shutil.copy2(os.path.join(out_dir, "digest.md"), os.path.join(DIGEST_ROOT, f"latest_{a.horizon}.md"))
    shutil.copy2(os.path.join(out_dir, "digest.json"), os.path.join(DIGEST_ROOT, f"latest_{a.horizon}.json"))
    shutil.rmtree(os.path.join(out_dir, "_specs"), ignore_errors=True)

    ok = sum(r["status"] == "ok" for r in results)
    print(f"\n[digest] {ok}/{len(results)} scripts ok | digest.md {len(md):,} chars "
          f"(~{len(md)//4:,} tokens)\n[digest] {os.path.join(out_dir, 'digest.md')}")
    bad = [r for r in results if r["status"] != "ok"]
    for r in bad:
        print(f"   {r['status']}: {r['id']} -> {os.path.join(out_dir, r['log'])}")
    leaks = [f"{r['id']}: {', '.join(r['other_coins'])}" for r in results if r.get("other_coins")]
    print("[digest] scope check: " + ("only the assets appear in every script's output" if not leaks
          else "other coins seen in -> " + " | ".join(leaks)))


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        sys.exit(1)
