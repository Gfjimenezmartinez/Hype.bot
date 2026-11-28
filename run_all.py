"""Run every bot in bots/ in one process (shared data cache, one rate limiter).

    python run_all.py                  # loop forever, tick every 60s
    python run_all.py --once           # one tick per bot, then exit
    python run_all.py --once --force   # also force each bot's decision cycle now
    python run_all.py --bot b1_trend_donchian --once --force

Paper trading only: nothing in this lab can place a real order.
"""
import argparse
import os
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from core import hl  # noqa: E402
from core.runner import discover  # noqa: E402


def _log_costs(path, t0, costs):
    """One row per bot per pass: seconds and API weight its tick used. A pass is one
    trip through every bot, so a slow pass delays every bot's cycle."""
    try:
        new = not os.path.exists(path)
        with open(path, "a", encoding="utf-8") as f:
            if new:
                f.write("pass_start,bot,secs,weight\n")
            stamp = time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(t0))
            for name, secs, w in costs:
                f.write(f"{stamp},{name},{secs:.1f},{w}\n")
        print(f"{time.strftime('%H:%M:%S')} pass: {time.time() - t0:.0f}s, "
              f"weight {sum(w for _, _, w in costs)}", flush=True)
    except OSError:
        pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--force", action="store_true", help="run on_cycle now even if no new bar closed")
    ap.add_argument("--bot", action="append", help="only these bots (repeatable)")
    ap.add_argument("--interval", type=int, default=60)
    a = ap.parse_args()
    bots = [b for b in discover(ROOT) if b.enabled and (not a.bot or b.name in a.bot)]
    if not bots:
        sys.exit("no bots selected")
    print(f"lab: {len(bots)} bots: {', '.join(b.name for b in bots)}", flush=True)
    hl.start_funding_snapshots()          # one funding request per hour for every coin (core/hl.py)
    cost_path = os.path.join(ROOT, "logs", "tick_cost.csv")
    while True:
        t0 = time.time()
        costs = []
        for b in bots:
            b0, w0 = time.time(), hl.stats.get("weight", 0)
            try:
                status = b.tick(force_cycle=a.force)
            except Exception as e:                    # never let one bot take the lab down
                status, b.last_error = "error", f"{type(e).__name__}: {e}"
                print(f"{time.strftime('%H:%M:%S')} {b.name}: UNCAUGHT {b.last_error}", flush=True)
            if status != "ok" or a.once:
                print(f"{time.strftime('%H:%M:%S')} {b.name}: {status} {b.last_error or ''} "
                      f"open={len(b.book.positions)}", flush=True)
            costs.append((b.name, time.time() - b0, hl.stats.get("weight", 0) - w0))
        if not a.once:                    # one-off/dry runs don't write the live lab's cost log
            _log_costs(cost_path, t0, costs)
        if a.once:
            return
        a.force = False
        time.sleep(max(1.0, a.interval - (time.time() - t0)))


if __name__ == "__main__":
    main()
