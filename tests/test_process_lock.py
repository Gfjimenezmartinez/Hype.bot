"""
Tests for _acquire_process_lock()/_release_process_lock() (2026-09-16,
real incident: two `--profile main --live --loop` 30_live_executor.py
processes ran simultaneously, undetected, for over 20 minutes -- neither
was coordinated by _acquire_entry_lock (that one only protects the moment
of a brand-new entry, not manage_open_positions()'s profit-ratchet/stale-
thesis/signal-invalidation closes), and it directly produced a real XPL
close with no reconciled reason recoverable from the log afterward. This
refuses a second --live process for the SAME profile from starting at
all, checked once at startup, verified via psutil PID-liveness + cmdline
matching (not mere file existence) so a crashed process's stale lock can
never wedge future runs closed.

No live network -- psutil.pid_exists/psutil.Process are monkeypatched
directly on the real (installed) psutil module object; since
_acquire_process_lock does `import psutil` locally, that import re-binds
to the same cached module object in sys.modules, so patching attributes
on the real module here reaches the function's own local import too.
"""
import importlib
import json
import os

import psutil
import pytest

live_executor = importlib.import_module("30_live_executor")


@pytest.fixture(autouse=True)
def _isolate(tmp_path, monkeypatch):
    monkeypatch.setattr(live_executor, "PROCESS_LOCK_PATH_TEMPLATE",
                        str(tmp_path / ".process_lock_{profile}.json"))


def _lock_path(tmp_path, profile="main"):
    return str(tmp_path / f".process_lock_{profile}.json")


class _FakeProc:
    def __init__(self, cmdline_list):
        self._cmdline = cmdline_list

    def cmdline(self):
        return self._cmdline


# ============================================================
# _acquire_process_lock -- no existing lock file
# ============================================================

def test_acquire_succeeds_when_no_lock_file_exists(tmp_path):
    assert live_executor._acquire_process_lock("main") is True
    assert os.path.exists(_lock_path(tmp_path))


def test_acquired_lock_file_contains_own_pid(tmp_path):
    live_executor._acquire_process_lock("main")
    with open(_lock_path(tmp_path)) as f:
        info = json.load(f)
    assert info["pid"] == os.getpid()


# ============================================================
# _acquire_process_lock -- existing lock file, various states
# ============================================================

def test_acquire_succeeds_when_lock_points_to_a_dead_pid(tmp_path, monkeypatch):
    with open(_lock_path(tmp_path), "w") as f:
        json.dump({"pid": 999999999}, f)
    monkeypatch.setattr(psutil, "pid_exists", lambda pid: False)
    assert live_executor._acquire_process_lock("main") is True


def test_acquire_succeeds_when_live_pid_but_different_script(tmp_path, monkeypatch):
    with open(_lock_path(tmp_path), "w") as f:
        json.dump({"pid": 12345}, f)
    monkeypatch.setattr(psutil, "pid_exists", lambda pid: True)
    monkeypatch.setattr(psutil, "Process", lambda pid: _FakeProc(
        ["python.exe", "some_other_script.py", "--profile", "main"]))
    assert live_executor._acquire_process_lock("main") is True


def test_acquire_succeeds_when_live_pid_same_script_different_profile(tmp_path, monkeypatch):
    with open(_lock_path(tmp_path), "w") as f:
        json.dump({"pid": 12345}, f)
    monkeypatch.setattr(psutil, "pid_exists", lambda pid: True)
    monkeypatch.setattr(psutil, "Process", lambda pid: _FakeProc(
        ["python.exe", "30_live_executor.py", "--profile", "restart", "--live"]))
    assert live_executor._acquire_process_lock("main") is True


def test_acquire_refuses_when_live_pid_same_script_same_profile(tmp_path, monkeypatch):
    with open(_lock_path(tmp_path), "w") as f:
        json.dump({"pid": 12345}, f)
    monkeypatch.setattr(psutil, "pid_exists", lambda pid: True)
    monkeypatch.setattr(psutil, "Process", lambda pid: _FakeProc(
        ["python.exe", "30_live_executor.py", "--profile", "main", "--live", "--loop"]))
    assert live_executor._acquire_process_lock("main") is False


def test_acquire_refuses_when_profile_omitted_defaults_to_main(tmp_path, monkeypatch):
    # argparse's own default is "main" when --profile isn't passed at all.
    with open(_lock_path(tmp_path), "w") as f:
        json.dump({"pid": 12345}, f)
    monkeypatch.setattr(psutil, "pid_exists", lambda pid: True)
    monkeypatch.setattr(psutil, "Process", lambda pid: _FakeProc(
        ["python.exe", "30_live_executor.py", "--live", "--loop"]))
    assert live_executor._acquire_process_lock("main") is False


def test_acquire_succeeds_when_process_vanishes_between_checks(tmp_path, monkeypatch):
    with open(_lock_path(tmp_path), "w") as f:
        json.dump({"pid": 12345}, f)
    monkeypatch.setattr(psutil, "pid_exists", lambda pid: True)
    def _raise(pid):
        raise psutil.NoSuchProcess(pid)
    monkeypatch.setattr(psutil, "Process", _raise)
    assert live_executor._acquire_process_lock("main") is True


def test_acquire_succeeds_on_corrupt_lock_file(tmp_path):
    with open(_lock_path(tmp_path), "w") as f:
        f.write("not valid json{{{")
    assert live_executor._acquire_process_lock("main") is True


def test_acquire_succeeds_when_psutil_unavailable(tmp_path, monkeypatch):
    import sys
    monkeypatch.setitem(sys.modules, "psutil", None)   # forces ImportError on `import psutil`
    assert live_executor._acquire_process_lock("main") is True


# ============================================================
# Profile scoping -- different profiles never block each other
# ============================================================

def test_different_profiles_never_block_each_other(tmp_path, monkeypatch):
    live_executor._acquire_process_lock("main")
    # A second profile acquiring its own lock must succeed regardless of
    # main's lock existing -- separate wallets, legitimately concurrent.
    assert live_executor._acquire_process_lock("restart") is True


# ============================================================
# _release_process_lock
# ============================================================

def test_release_removes_the_lock_file(tmp_path):
    live_executor._acquire_process_lock("main")
    assert os.path.exists(_lock_path(tmp_path))
    live_executor._release_process_lock("main")
    assert not os.path.exists(_lock_path(tmp_path))


def test_release_on_a_missing_file_does_not_raise(tmp_path):
    live_executor._release_process_lock("main")   # never acquired -- must not raise


def test_exit_hook_never_deletes_another_process_lock(tmp_path, monkeypatch):
    # 2026-10-08: the atexit hook re-resolved the path at pytest exit (after
    # monkeypatch undo) and deleted the LIVE bot's real lock file.
    real = tmp_path / "real_lock.json"
    real.write_text(json.dumps({"pid": 999999}))
    live_executor._release_process_lock("main", str(real), owner_pid=os.getpid())
    assert real.exists(), "must not delete a lock owned by a different PID"
    real.write_text(json.dumps({"pid": os.getpid()}))
    live_executor._release_process_lock("main", str(real), owner_pid=os.getpid())
    assert not real.exists()
