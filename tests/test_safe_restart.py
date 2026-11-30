"""safe_restart.py (added 2026-11-29): the checks that decide whether the lab may be restarted."""
import datetime as dt

import safe_restart as sr


def test_window_edges():
    at = lambda m: sr.in_window(dt.datetime(2026, 11, 30, 13, m))
    assert at(10) and at(52) and not at(9) and not at(53) and not at(59)


def test_porcelain_paths_with_spaces_and_renames():
    raw = " M core/ta.py\0?? bots/b1 x/bot.py\0R  bots/new/bot.py\0bots/old/bot.py\0"
    assert sr.dirty_paths(raw) == ["core/ta.py", "bots/b1 x/bot.py", "bots/new/bot.py", "bots/old/bot.py"]
    assert sr.dirty_paths("") == []


def test_only_lab_code_changed_since_the_lab_started_blocks():
    mt = {"bots/b52/bot.py": 50, "bots/b99/bot.py": 150, "core/hl.py": 150, "core/predmkt/x.py": 150,
          "scoreboard.md": 150, "run_all.py": 150, "core/ta.py": 10, "bots/b7/notes.md": 150}
    paths = list(mt) + ["bots/gone/bot.py"]                     # deleted: mtime None
    bad = sr.blocking(paths, 100, {"core/ta.py"}, mt.get)
    assert bad == ["bots/b99/bot.py", "core/hl.py", "run_all.py", "core/ta.py", "bots/gone/bot.py"]
    assert "core/ta.py" not in sr.blocking(["core/ta.py"], 100, set(), mt.get)   # old edit, not a --clean file


def test_pass_line_must_be_the_labs_own():
    assert sr.PASS.search("x\n13:12:05 pass: 71s, weight 506\n")
    assert not sr.PASS.search("first pass done")


def test_a_past_deadline_never_touches_the_lab(monkeypatch):
    monkeypatch.setattr("sys.argv", ["safe_restart.py", "--need", "x", "--expect", "97",
                                     "--deadline", "2020-01-01 00:00"])

    def fail(*a, **k):
        raise AssertionError("must not look at or stop any process")
    monkeypatch.setattr(sr, "lab_process", fail)
    monkeypatch.setattr(sr.subprocess, "run", fail)
    assert sr.main() == 1


def test_dry_run_passes_every_check_without_stopping_anything(monkeypatch, tmp_path):
    log = tmp_path / "lab.log"
    log.write_text("")
    monkeypatch.setattr(sr, "LOG", str(log))
    monkeypatch.setattr("sys.argv", ["safe_restart.py", "--need", "x", "--expect", "97",
                                     "--deadline", "2999-01-01 00:00", "--dry-run"])
    monkeypatch.setattr(sr, "git", lambda *a: "200" if a[0] == "show" else "")
    monkeypatch.setattr(sr, "lab_process", lambda: (1, 100.0))
    monkeypatch.setattr(sr, "problems", lambda *a: [])
    monkeypatch.setattr(sr, "import_errors", lambda: (97, []))
    monkeypatch.setattr(sr, "read_from", lambda pos: ("13:12:05 pass: 5s, weight 1\n", pos))

    def fail(*a, **k):
        raise AssertionError("a dry run must not run taskkill")
    monkeypatch.setattr(sr.subprocess, "run", fail)
    assert sr.main() == 0


def test_already_restarted_is_left_alone(monkeypatch, tmp_path):
    log = tmp_path / "lab.log"
    log.write_text("")
    monkeypatch.setattr(sr, "LOG", str(log))
    monkeypatch.setattr("sys.argv", ["safe_restart.py", "--need", "x", "--expect", "97",
                                     "--deadline", "2999-01-01 00:00"])
    monkeypatch.setattr(sr, "git", lambda *a: "200" if a[0] == "show" else "")
    monkeypatch.setattr(sr, "lab_process", lambda: (1, 300.0))          # started after the newest commit

    def fail(*a, **k):
        raise AssertionError("must not stop a lab that already runs the new code")
    monkeypatch.setattr(sr.subprocess, "run", fail)
    assert sr.main() == 0
