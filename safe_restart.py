"""Restart the paper lab once, only when it is safe (2026-11-29). Run by a one-time scheduled task.

It stops ONLY the run_all.py process; start_lab.ps1 (the wrapper) starts it again 60s later with
whatever is on disk. run_predmkt.py and the collectors are never touched. Paper trading only.

Every check must hold, and all are repeated right before the stop:
  * before --deadline, and between :10 and :52 past the hour (funding is booked at the hour and
    snapshotted at :59; see core/hl.py)
  * exactly one run_all.py, started by start_lab.ps1
  * every --need commit is in HEAD, and the running lab is OLDER than the newest of them
    (otherwise it has already been restarted on that code: exit without doing anything)
  * no uncommitted code edit newer than the running lab in bots/, core/ or run_all.py (older
    uncommitted files are what the lab already runs; core/predmkt belongs to run_predmkt.py), and
    no uncommitted change at all in a --clean file
  * --expect bot folders, each importing cleanly
  * the saved funding snapshots are under 75 minutes old
  * a full pass ("pass: Ns" in logs/lab.log) finished after this script started
A condition that can clear is re-checked every 20s until --deadline; then it gives up untouched.
After the stop it waits for the new process, its bot count and its first pass.
Exit codes: 0 restarted and verified (or not needed), 1 not restarted, 2 restarted but not verified.

    python safe_restart.py --need 95ed4f0 5d89f28 --expect 97 --clean core/ta.py --deadline "2026-11-30 15:52" --dry-run
"""
import argparse
import datetime as dt
import json
import os
import re
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
LOG = os.path.join(ROOT, "logs", "lab.log")
SNAPS = os.path.join(os.path.expanduser("~"), ".cryptobotslab", "funding_snapshots.json")
PASS = re.compile(r"^\d\d:\d\d:\d\d pass: \d+s", re.M)
SNAP_MAX_MIN, WINDOW = 75, (10, 52)


def say(msg):
    print(f"{dt.datetime.now():%Y-%m-%d %H:%M:%S} {msg}", flush=True)


def in_window(now):
    return WINDOW[0] <= now.minute <= WINDOW[1]


def dirty_paths(porcelain):
    """Paths from `git status --porcelain -uall -z` (a rename lists the new, then the old path)."""
    parts, out, i = porcelain.split("\0"), [], 0
    while i < len(parts):
        if parts[i]:
            out.append(parts[i][3:])
            if "R" in parts[i][:2] or "C" in parts[i][:2]:
                i += 1
                out.append(parts[i])
        i += 1
    return out


def blocking(paths, started, clean, mtime):
    """Uncommitted code that must stop the restart. mtime(path) -> timestamp, None if deleted."""
    bad = []
    for p in paths:
        if p in clean:
            bad.append(p)
            continue
        if p.startswith("core/predmkt/") or not (p == "run_all.py" or p.startswith(("bots/", "core/"))):
            continue
        if not p.endswith((".py", ".csv", ".json")):
            continue
        m = mtime(p)
        if m is None or m > started:
            bad.append(p)
    return bad


def git(*args):
    r = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, encoding="utf-8", timeout=60)
    if r.returncode:
        raise RuntimeError(f"git {args[0]}: {r.stderr.strip()}")
    return r.stdout


def lab_process():
    """(pid, start timestamp) of the one lab process under start_lab.ps1; raises otherwise."""
    ps = ("@(Get-CimInstance Win32_Process | Where-Object { $_.CommandLine } | ForEach-Object { [pscustomobject]@{"
          "id=$_.ProcessId; parent=$_.ParentProcessId; name=$_.Name; cmd=$_.CommandLine;"
          "t=([DateTimeOffset]$_.CreationDate).ToUnixTimeSeconds()} }) | ConvertTo-Json -Compress")
    r = subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True, text=True,
                       encoding="utf-8", errors="replace", timeout=120)
    if r.returncode or not r.stdout.strip():
        raise RuntimeError("could not list processes")
    procs = {p["id"]: p for p in json.loads(r.stdout)}
    labs = [p for p in procs.values() if p["name"].lower().startswith("python")
            and re.search(r"\brun_all\.py\b", p["cmd"]) and "--once" not in p["cmd"] and "--bot" not in p["cmd"]]
    if len(labs) != 1:
        raise RuntimeError(f"{len(labs)} run_all.py processes (need exactly 1)")
    q = labs[0]
    for _ in range(4):
        q = procs.get(q["parent"])
        if q is None:
            break
        if q["name"].lower() == "powershell.exe" and "start_lab.ps1" in q["cmd"]:
            return labs[0]["id"], float(labs[0]["t"])
    raise RuntimeError("the lab is not running under start_lab.ps1, so nothing would restart it")


def import_errors():
    """(bot folders, [errors]): every bot.py imported in a separate process (no tick is run)."""
    code = (
        "import importlib.util as u, json, os, sys\n"
        "sys.path.insert(0, os.getcwd())\n"
        "import core.runner\n"
        "n, bad = 0, []\n"
        "for b in sorted(os.listdir('bots')):\n"
        "    p = os.path.join('bots', b, 'bot.py')\n"
        "    if not os.path.exists(p): continue\n"
        "    n += 1\n"
        "    try:\n"
        "        s = u.spec_from_file_location('check_' + b, p); m = u.module_from_spec(s)\n"
        "        s.loader.exec_module(m); m.CONFIG; m.on_cycle\n"
        "    except Exception as e: bad.append(f'{b}: {type(e).__name__}: {e}')\n"
        "print('RESULT ' + json.dumps([n, bad]))\n")
    r = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, encoding="utf-8",
                       errors="replace", timeout=600, env=dict(os.environ, PYTHONIOENCODING="utf-8"))
    lines = [x for x in r.stdout.splitlines() if x.startswith("RESULT ")]
    if not lines:
        return 0, [f"import check failed: {r.stderr[-300:]}"]
    n, bad = json.loads(lines[-1][7:])
    return n, bad


def read_from(pos):
    """(text, end offset) of lab.log from a byte offset."""
    with open(LOG, "rb") as f:
        f.seek(pos)
        data = f.read()
    return data.decode("utf-8", "ignore"), pos + len(data)


def problems(a, started, now):
    """Conditions that may clear by themselves."""
    out = []
    if not in_window(now):
        out.append(f"minute {now.minute} is outside :{WINDOW[0]}-:{WINDOW[1]}")
    raw = git("status", "--porcelain", "-uall", "-z")

    def mtime(p):
        f = os.path.join(ROOT, p)
        return os.path.getmtime(f) if os.path.exists(f) else None
    bad = blocking(dirty_paths(raw), started, set(a.clean), mtime)
    if bad:
        out.append(f"uncommitted code: {bad[:5]}")
    age = (time.time() - os.path.getmtime(SNAPS)) / 60 if os.path.exists(SNAPS) else float("inf")
    if age > SNAP_MAX_MIN:
        out.append(f"funding snapshots are {age:.0f} min old")
    return out


def verify(old_pid, pos, expect, wait_s=2700):
    """After the stop: new process, bot count, first pass."""
    end, new_pid, text = time.time() + wait_s, None, ""
    while time.time() < end:
        time.sleep(20)
        more, pos = read_from(pos)
        text += more
        if new_pid is None:
            try:
                pid, _ = lab_process()
                if pid != old_pid:
                    new_pid = pid
                    say(f"new lab process {pid}")
            except Exception:
                continue
        count = re.findall(r"^lab: (\d+) bots", text, re.M)
        if new_pid and count and int(count[-1]) != expect:
            say(f"FAILED CHECK: the new lab loaded {count[-1]} bots, expected {expect}")
            return False
        tail = text[text.rfind("lab: "):] if count else ""
        if new_pid and count and PASS.search(tail):
            errors = sorted(set(re.findall(r"^\S+ (b\d+_\w+): (?:error|UNCAUGHT)", tail, re.M)))
            say(f"VERIFIED: {count[-1]} bots, first pass done; bots with errors in it: {errors or 'none'}")
            return not errors
    say("FAILED CHECK: no new process, bot count or finished pass in time; see logs/lab_wrapper.log and lab.log")
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--need", nargs="+", required=True)
    ap.add_argument("--expect", type=int, required=True)
    ap.add_argument("--clean", nargs="*", default=[])
    ap.add_argument("--deadline", required=True)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    deadline = dt.datetime.strptime(a.deadline, "%Y-%m-%d %H:%M")
    say(f"start{' (DRY RUN: nothing will be stopped)' if a.dry_run else ''}; deadline {deadline}")
    if dt.datetime.now() >= deadline:
        say("NOT RESTARTED: the deadline has passed")
        return 1
    pos = os.path.getsize(LOG)
    for c in a.need:
        git("merge-base", "--is-ancestor", c, "HEAD")
    newest = max(int(git("show", "-s", "--format=%ct", c)) for c in a.need)
    passed, last = False, None
    while dt.datetime.now() < deadline:
        try:
            pid, started = lab_process()
            if started > newest:
                say(f"NOT NEEDED: lab {pid} already started after the newest required commit")
                return 0
            issues = problems(a, started, dt.datetime.now())
        except Exception as e:
            issues = [str(e)]
        if not passed:
            text, pos = read_from(pos)
            passed = bool(PASS.search(text))
        if not passed:
            issues.append("waiting for a full pass to finish")
        if not issues:
            n, bad = import_errors()
            if n != a.expect or bad:
                issues = [f"{n} bot folders (expected {a.expect}), import errors {bad[:3]}"]
        if not issues:                                   # the import check took time: check again
            try:
                again = lab_process()
                issues = problems(a, started, dt.datetime.now())
                if again != (pid, started):
                    issues.append("the lab process changed during the checks")
            except Exception as e:
                issues = [str(e)]
            if dt.datetime.now() >= deadline:
                break
        if not issues:
            if a.dry_run:
                say(f"DRY RUN OK: every check passed; would stop lab process {pid}")
                return 0
            mark = os.path.getsize(LOG)
            r = subprocess.run(["taskkill", "/PID", str(pid), "/F"], capture_output=True, text=True)
            if r.returncode:
                say(f"NOT RESTARTED: could not stop {pid}: {r.stderr.strip()}")
                return 1
            say(f"stopped lab process {pid}; start_lab.ps1 restarts it in 60s")
            return 0 if verify(pid, mark, a.expect) else 2
        if issues != last:
            say("waiting: " + "; ".join(issues))
            last = issues
        time.sleep(20)
    say(f"NOT RESTARTED by the deadline: {'; '.join(last or ['checks did not finish in time'])}")
    return 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as e:
        say(f"STOPPED WITH AN ERROR: {type(e).__name__}: {e}")
        sys.exit(1)
