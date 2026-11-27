"""Walk-forward replay of the MAIN BOT's ML (Crypto.Quant.AI.Bot.Auto/25_ml_forecast_signal.get_ml_signal)
on daily bars, to decide whether the live bot is better with the ML conviction layer ON or OFF.

Pure candle backtest (no logged signals are replayed). For every coin and every evaluation day t the
parent's own get_ml_signal() is called on the bars CLOSED through t only (no look-ahead), and the call is
graded against the next day's return. The parent folder is imported read-only: data comes from the lab's
candle cache (~/.cryptobotslab/candles) and this script's cwd is its own out/ folder, so nothing is written
into the parent repo.

Usage:  python walkforward.py --probe            (time one call)
        python walkforward.py --days 180 --workers 5
Output: out/calls.csv  (one row per coin-day)
"""
import argparse
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")      # one BLAS thread per worker -- the lab bots share this CPU
import sys
import time
import warnings

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
LAB = os.path.dirname(os.path.dirname(HERE))
PARENT = os.path.join(os.path.dirname(LAB), "Crypto.Quant.AI.Bot.Auto")
OUT = os.path.join(HERE, "out")
os.makedirs(OUT, exist_ok=True)


def parent_format(c):
    """Lab candles (o,h,l,c,v) -> the frame data_loader.fetch_intraday() returns."""
    df = c.rename(columns={"o": "open", "h": "high", "l": "low", "c": "close", "v": "volume"}).copy()
    df.index.name = "timestamp"
    df = df[df["close"] > 0]
    df["log_return"] = np.log(df["close"]).diff()
    df["simple_return"] = df["close"].pct_change()
    df["vwap"] = (df["close"] * df["volume"]).cumsum() / df["volume"].cumsum()
    return df.dropna(subset=["log_return"])


def load_universe():
    sys.path.insert(0, LAB)
    from core import hl
    sys.path.insert(0, PARENT)
    import data_loader as dl
    coins = sorted(set(dl.SYMBOLS) | set(dl.COMMON_SYMBOLS))
    frames = {}
    for coin in coins:
        try:
            c = hl.candles(coin, "1d", 2000)
        except Exception as e:
            print("skip", coin, e)
            continue
        if len(c) >= 300:
            frames[coin] = parent_format(c)
    return frames


def _init_worker():
    warnings.filterwarnings("ignore")
    os.chdir(OUT)
    sys.path.insert(0, PARENT)
    import matplotlib
    matplotlib.use("Agg")


def run_coin(args):
    coin, df, days = args
    _init_worker()
    import importlib
    m = importlib.import_module("25_ml_forecast_signal")
    rows = []
    n = len(df)
    for i in range(n - days - 1, n - 1):          # last day graded needs bar i+1
        sub = df.iloc[: i + 1]
        t0 = time.time()
        try:
            r = m.get_ml_signal(sub)
        except Exception as e:
            rows.append({"coin": coin, "date": df.index[i], "error": f"{type(e).__name__}: {e}"})
            continue
        nxt = df["close"].iloc[i + 1] / df["close"].iloc[i] - 1
        nxt3 = df["close"].iloc[min(i + 3, n - 1)] / df["close"].iloc[i] - 1
        rows.append({"coin": coin, "date": df.index[i], "signal": r["signal"], "proba_up": r["proba_up"],
                     "confidence": r["confidence"], "conf_threshold": r["conf_threshold"],
                     "perm_p": r["perm_p_value"], "perm_sig": r["perm_significant"], "model": r["model_used"],
                     "test_acc": r["recent_test_acc"], "max_psi": r["max_psi"],
                     "max_psi_feature": r["max_psi_feature"], "ret_1d": nxt, "ret_3d": nxt3,
                     "secs": round(time.time() - t0, 2)})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", action="store_true")
    ap.add_argument("--days", type=int, default=180)
    ap.add_argument("--workers", type=int, default=5)
    a = ap.parse_args()
    frames = load_universe()
    print(f"{len(frames)} coins with >=300 daily bars", flush=True)
    if a.probe:
        rows = run_coin(("BTC", frames["BTC"], 3))
        print(pd.DataFrame(rows)[["date", "signal", "proba_up", "perm_p", "model", "secs"]])
        return
    from multiprocessing import Pool
    jobs = [(c, df, a.days) for c, df in frames.items()]
    out, t0 = [], time.time()
    with Pool(a.workers) as pool:
        for k, rows in enumerate(pool.imap_unordered(run_coin, jobs), 1):
            out.extend(rows)
            pd.DataFrame(out).to_csv(os.path.join(OUT, "calls.csv"), index=False)
            print(f"{k}/{len(jobs)} {rows[0]['coin'] if rows else '?'} done, {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
