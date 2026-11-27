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

from core.runner import discover  # noqa: E402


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
    while True:
        t0 = time.time()
        for b in bots:
            try:
                status = b.tick(force_cycle=a.force)
            except Exception as e:                    # never let one bot take the lab down
                status, b.last_error = "error", f"{type(e).__name__}: {e}"
                print(f"{time.strftime('%H:%M:%S')} {b.name}: UNCAUGHT {b.last_error}", flush=True)
            if status != "ok" or a.once:
                print(f"{time.strftime('%H:%M:%S')} {b.name}: {status} {b.last_error or ''} "
                      f"open={len(b.book.positions)}", flush=True)
        if a.once:
            return
        a.force = False
        time.sleep(max(1.0, a.interval - (time.time() - t0)))


if __name__ == "__main__":
    main()
