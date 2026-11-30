"""Background model fitting for the prediction-market loops.

Fits that take seconds (GP hyperparameters, HMM, GARCH, Hawkes, FHS samples) used to run
inside the venue loops: on 2026-11-29 a restart with b144-b151 stalled both loops for 2+ min
(~12 GP optimisations at 6.5 s each on a CPU busy with replays). Now a model asks
`cached(key, ttl, fn)`: it gets the last finished result at once (None the first time) and, if
that result is older than ttl, one background worker recomputes it. Strategies treat None as
"no model yet -> no trade". The loops never wait on a fit.
"""
import threading
import time
from concurrent.futures import ThreadPoolExecutor

_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="predmkt-fit")
_lock = threading.Lock()
_results = {}         # key -> (finished_at, value)
_pending = set()
stats = {"submitted": 0, "done": 0, "errors": 0}
SYNC = {"on": False}  # tests / smoke checks can force synchronous fits


def _run(key, fn):
    try:
        val = fn()
    except Exception:
        val = None
        stats["errors"] += 1
    with _lock:
        _results[key] = (time.time(), val)
        _pending.discard(key)
    stats["done"] += 1


def cached(key, ttl, fn):
    with _lock:
        hit = _results.get(key)
        stale = hit is None or time.time() - hit[0] > ttl
        if stale and key not in _pending and not SYNC["on"]:
            _pending.add(key)
            stats["submitted"] += 1
            _pool.submit(_run, key, fn)
    if SYNC["on"] and (hit is None or time.time() - hit[0] > ttl):
        _run(key, fn)
        hit = _results.get(key)
    return hit[1] if hit else None


def clear():
    with _lock:
        _results.clear()
        _pending.clear()
