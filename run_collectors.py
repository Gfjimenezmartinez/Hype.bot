"""Run every data collector (docs/EDGE_RESEARCH_PLAN.md) in one process, next to the lab.

  thread  census.poll_loop    clearinghouseState polling (most overdue first)
  thread  market.loop         asset contexts 1/min, predicted funding 1/5min
  thread  ws recorder         HL trades + bbo, Binance bookTicker, Coinbase ticker
  main    every 5 min census snapshot, every 24h leaderboard, heartbeat every minute

Own rate budget: 250 weight/min (the lab keeps 350; the rest of Hyperliquid's 1200/IP
is the parent bot's). Read-only, no keys, no orders. Data: ~/.cryptobotslab/collect/.
Usage: python run_collectors.py            (forever)
       python run_collectors.py --minutes 3 (smoke test)
"""
import argparse
import json
import os
import sys
import threading
import time
import traceback

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from core import hl                                   # noqa: E402
from core.paths import atomic_write                   # noqa: E402
from collectors.store import collect_root             # noqa: E402
from collectors.census import Census                  # noqa: E402
from collectors.market import Market                  # noqa: E402
from collectors.ws_recorder import Recorder           # noqa: E402

hl.WEIGHT_BUDGET_PER_MIN = 250


def guarded(name, fn, stop, errors):
    """Run fn(stop) forever; a crash is logged and the component restarts after 30s."""
    def run():
        while not stop.is_set():
            try:
                fn(stop)
            except Exception as e:
                errors[name] = errors.get(name, 0) + 1
                print(f"[{time.strftime('%H:%M:%S')}] {name} crashed: {e}\n{traceback.format_exc()}", flush=True)
                stop.wait(30)
    t = threading.Thread(target=run, name=name, daemon=True)
    t.start()
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes", type=float, default=0)
    a = ap.parse_args()
    os.makedirs(collect_root(), exist_ok=True)
    stop, errors = threading.Event(), {}
    census, market = Census(), Market()
    coins = sorted(hl.perp_ctx().keys())
    rec = Recorder(census=census, coins=coins)
    print(f"collectors: {len(coins)} perps, address book {len(census.book)}, budget "
          f"{hl.WEIGHT_BUDGET_PER_MIN}/min, data {collect_root()}", flush=True)
    guarded("ws", rec.run, stop, errors)
    guarded("market", market.loop, stop, errors)
    guarded("census_poll", census.poll_loop, stop, errors)

    started = time.time()
    last_snap = last_hb = last_lb = 0.0
    lb_state = os.path.join(collect_root(), "leaderboard_last.txt")
    if os.path.exists(lb_state):
        last_lb = float(open(lb_state).read().strip() or 0)
    polls0, t0 = census.stats["polls"], time.time()
    try:
        while not stop.is_set():
            now = time.time()
            if now - last_lb > 86400:
                try:
                    census.refresh_leaderboard()
                    last_lb = now
                    atomic_write(lb_state, str(now))
                except Exception as e:
                    errors["leaderboard"] = errors.get("leaderboard", 0) + 1
                    print(f"leaderboard failed: {e}", flush=True)
                    last_lb = now - 86400 + 1800            # retry in 30 min
            if now - last_snap >= 300 and now - started > 120:
                try:
                    agg = census.snapshot()
                    last_snap = now
                except Exception as e:
                    errors["snapshot"] = errors.get("snapshot", 0) + 1
                    print(f"snapshot failed: {e}\n{traceback.format_exc()}", flush=True)
                    last_snap = now
            if now - last_hb >= 60:
                rate = (census.stats["polls"] - polls0) / max(1e-9, (now - t0) / 3600)
                with census.lock:
                    n_book = len(census.book)
                    n_pos = sum(1 for s in census.states.values() if s[1])
                    n_smart = sum(1 for b in census.book.values() if b.get("smart"))
                hb = {"time": time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(now)), "uptime_min": round((now - started) / 60, 1),
                      "address_book": n_book, "accounts_with_positions": n_pos, "smart": n_smart,
                      "polls_per_hour": round(rate), "census": census.stats, "market": market.stats,
                      "ws": rec.stats, "rows_written": {s.name: s.written for s in
                                                        (rec.ll, rec.tb, census.pos_stream, census.coin_stream,
                                                         market.ctx_stream, market.pf_stream)},
                      "api": hl.stats, "errors": errors}
                atomic_write(os.path.join(collect_root(), "heartbeat.json"), json.dumps(hb, indent=1, default=str))
                last_hb = now
            if a.minutes and now - started > a.minutes * 60:
                break
            stop.wait(5)
    finally:
        stop.set()
        time.sleep(2)
        for s in (rec, market, census):
            s.flush()
        census.save()
        print("collectors stopped", flush=True)


if __name__ == "__main__":
    main()
