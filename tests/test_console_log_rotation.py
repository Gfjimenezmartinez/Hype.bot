"""Console log rotation + alt alerts reaching the console (2026-10-22)."""
import importlib
import os

live_executor = importlib.import_module("30_live_executor")


def _read(p):
    with open(p, encoding="utf-8") as f:
        return f.read()


def test_rotates_and_keeps_n_backups(tmp_path):
    path = str(tmp_path / "main_live.log")
    f = live_executor._RotatingLogFile(path, max_bytes=100, backups=2)
    for i in range(5):
        f.write(f"chunk{i}" + "x" * 95 + "\n")   # each write crosses the limit
    f.write("tail\n")
    assert _read(path) == "tail\n"
    assert _read(path + ".1").startswith("chunk4")
    assert _read(path + ".2").startswith("chunk3")
    assert not os.path.exists(path + ".3")


def test_oversized_existing_log_rotates_at_open(tmp_path):
    path = str(tmp_path / "main_live.log")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("old" * 100)
    f = live_executor._RotatingLogFile(path, max_bytes=100, backups=3)
    f.write("new\n")
    assert _read(path) == "new\n"
    assert _read(path + ".1") == "old" * 100


def test_failed_rename_keeps_logging_and_backs_off(tmp_path, monkeypatch):
    path = str(tmp_path / "main_live.log")
    f = live_executor._RotatingLogFile(path, max_bytes=80, backups=2)
    calls = []

    def locked(src, dst):
        calls.append(src)
        raise PermissionError("file in use")
    monkeypatch.setattr(live_executor.os, "replace", locked)
    for _ in range(4):
        f.write("y" * 30 + "\n")   # crosses 80 once; backoff adds 10 bytes, then crosses again
    assert _read(path).count("y" * 30) == 4   # nothing lost
    assert len(calls) < 4                     # not retried on every single write


def test_alert_and_print_prints_and_sends(monkeypatch, capsys):
    sent = []
    monkeypatch.setattr(live_executor, "send_alert", sent.append)
    live_executor._alert_and_print("[alt-book] vol_breakout ATOM: stop-entry rejected (x)")
    assert "stop-entry rejected" in capsys.readouterr().out
    assert sent == ["[alt-book] vol_breakout ATOM: stop-entry rejected (x)"]
