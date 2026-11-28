"""Replay every replayable lab bot over the downloaded history, then write the ranked report.

  python research/replay/run_replay.py                 # all bots (engine.SKIP excluded)
  python research/replay/run_replay.py b7_momentum b5_xsec_zfade
  python research/replay/run_replay.py --days 30       # only the last 30 days (quick check)

Output: ~/.cryptobotslab/replay/runs/<stamp>/<bot>/... (same files as a live bot) and
research/replay/out/report_<stamp>.md. No API calls: history comes from fetch_history.py.
"""
import argparse
import json
import os
import sys
import time
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))
LAB = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, LAB)
sys.path.insert(0, HERE)

RUNS = os.path.join(os.path.expanduser("~"), ".cryptobotslab", "replay", "runs")


def _one(args):
    name, out, start_ms, hist_root = args
    os.environ["OMP_NUM_THREADS"] = "1"
    import engine
    t0 = time.time()
    try:
        r = engine.run_bot(name, out, start_ms=start_ms, hist=engine.History(hist_root))
    except Exception as e:
        import traceback
        r = {"bot": name, "errors": [f"FAILED: {type(e).__name__}: {e}", traceback.format_exc()]}
    r["seconds"] = round(time.time() - t0, 1)
    print(f"{name}: {r.get('cycles')} cycles in {r['seconds']}s, {len(r.get('errors', []))} errors", flush=True)
    return r


def main():
    import engine
    ap = argparse.ArgumentParser()
    ap.add_argument("bots", nargs="*")
    ap.add_argument("--days", type=float, default=None)
    ap.add_argument("--precompute-control", action="store_true",
                    help="precompute controller pulls for every coin-day (worth it only for small universes; "
                         "otherwise each bot computes them lazily, on the coin-days it signals, as live does)")
    ap.add_argument("--hist", default=engine.HIST, help="history dir (fetch_history.py or fetch_binance.py)")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    a = ap.parse_args()
    names = a.bots or sorted(d for d in os.listdir(os.path.join(LAB, "bots"))
                             if os.path.exists(os.path.join(LAB, "bots", d, "bot.py")) and d not in engine.SKIP)
    start_ms = None
    if a.days:
        _, last = engine.History(a.hist).window("1h")
        start_ms = int(last - a.days * 86_400_000)
    cc = engine.control_cache_path(a.hist)
    if a.precompute_control and (not os.path.exists(cc) or
                                 os.path.getmtime(cc) < os.path.getmtime(os.path.join(a.hist, "universe.json"))):
        print("precomputing controller pulls (once per history download)...", flush=True)
        engine.build_control_cache(a.hist, workers=a.workers)
    stamp = time.strftime("%Y-%m-%d_%H%M")
    runs = RUNS if os.path.abspath(a.hist) == os.path.abspath(engine.HIST) else os.path.join(os.path.dirname(os.path.abspath(a.hist)), "runs")
    out = os.path.join(runs, stamp)
    os.makedirs(out, exist_ok=True)
    print(f"replaying {len(names)} bots -> {out}", flush=True)
    with Pool(a.workers, maxtasksperchild=1) as pool:
        res = pool.map(_one, [(n, out, start_ms, a.hist) for n in names], chunksize=1)
    with open(os.path.join(out, "run.json"), "w", encoding="utf-8") as f:
        json.dump({"bots": res, "skipped": engine.SKIP}, f, indent=1)
    import report
    report.main(out)


if __name__ == "__main__":
    main()
