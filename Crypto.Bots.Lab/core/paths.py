"""Where runtime data lives, and crash-safe file writes.

Runtime data (state.json, trades/equity/signals CSVs, heartbeats, logs, ML
models) lives OUTSIDE OneDrive, in ~/.cryptobotslab/data/<bot>/. Found
2026-11-26: with 24 books rewriting state every minute inside the synced
Desktop folder, OneDrive held files open mid-sync and os.replace() failed
with "Access is denied" -- 5 lab crashes in about an hour. LAB_DATA_ROOT
overrides the location (dry runs, tests).
"""
import os
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def data_root():
    return os.environ.get("LAB_DATA_ROOT") or os.path.join(os.path.expanduser("~"), ".cryptobotslab", "data")


def bot_data_dir(name):
    return os.path.join(data_root(), name)


def atomic_write(path, text, attempts=12):
    """Write via temp file + rename, retrying while Windows/antivirus/sync briefly
    locks the target. Raises OSError only after ~10s of trying."""
    tmp = path + ".tmp"
    for i in range(attempts):
        try:
            with open(tmp, "w", encoding="utf-8") as f:
                f.write(text)
            os.replace(tmp, path)
            return
        except PermissionError:
            if i == attempts - 1:
                raise
            time.sleep(min(2.0, 0.1 * 2 ** i))
