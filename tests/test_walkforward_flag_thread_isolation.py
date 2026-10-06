"""
ML/walk-forward flag overrides must be per-THREAD (2026-10-05, live bug):
30_live_executor plans tickers on a ThreadPoolExecutor and used to skip a
cold ticker's sweeps by flipping 17_trade_planner's MODULE globals --
switching ML off for every concurrent ticker, and racing on save/restore
so the flags could stay False for the whole process (live log: ml_signal
empty on 10,243 of 10,249 meanrevert rows since 9/16).
"""
import importlib
import threading
from concurrent.futures import ThreadPoolExecutor

r17 = importlib.import_module("17_trade_planner")
r16 = importlib.import_module("16_backtesting")
live_executor = importlib.import_module("30_live_executor")

FLAGS = ("ML_AVAILABLE", "WALKFORWARD_MODEL_SELECTION", "CONTROLLER_WALKFORWARD_SELECTION")


def test_override_is_invisible_to_other_threads():
    inside, seen_by_other = threading.Event(), {}
    release = threading.Event()

    def skipper():
        with live_executor._skip_uncached_walkforward_selection():
            assert r17._flag("ML_AVAILABLE") is False
            inside.set()
            release.wait(5)

    t = threading.Thread(target=skipper)
    t.start()
    inside.wait(5)
    seen_by_other = {f: r17._flag(f) for f in FLAGS}
    release.set()
    t.join()
    assert seen_by_other == {f: getattr(r17, f) for f in FLAGS}
    assert all(seen_by_other.values())


def test_globals_never_stuck_after_concurrent_skips():
    before = {f: getattr(r17, f) for f in FLAGS + ("ADAPTIVE_SIGNAL_WEIGHTS",)}
    barrier = threading.Barrier(16)

    def work(i):
        barrier.wait()
        ctx = (live_executor._skip_uncached_walkforward_selection() if i % 2
               else r16.trade_planner_lookahead_guard())
        with ctx:
            return r17._flag("ML_AVAILABLE")

    with ThreadPoolExecutor(16) as pool:
        assert not any(pool.map(work, range(16)))
    after = {f: getattr(r17, f) for f in before}
    assert after == before
    assert all(r17._flag(f) == before[f] for f in before)


def test_nested_overrides_restore_outer_value():
    with r17.override_flags(ML_AVAILABLE=False):
        with r16.trade_planner_lookahead_guard():
            assert r17._flag("ADAPTIVE_SIGNAL_WEIGHTS") is False
        assert r17._flag("ML_AVAILABLE") is False                       # outer still active
        assert r17._flag("ADAPTIVE_SIGNAL_WEIGHTS") == r17.ADAPTIVE_SIGNAL_WEIGHTS
    assert r17._flag("ML_AVAILABLE") == r17.ML_AVAILABLE
