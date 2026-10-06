"""
Grep-based check for the "local time silently treated as UTC" bug class
(2026-09-16) -- run this before trusting a new module against a bug this
suite has already independently reintroduced three times (data_loader.py,
macro_events.py, risk_guards.py; a fourth live instance in six more files
found and fixed the same day this checker was written -- see git history).

Flags every bare `datetime.now()` / `pd.Timestamp.now()` call across the
suite that ISN'T inside clock.py itself, a test file, or a line already
carrying a `# naive-ok:` comment (an explicit, reviewed exemption for the
genuinely-safe cases: a purely cosmetic console print, or a same-units
relative-time delta where both sides of a comparison use local time
consistently so the offset cancels out -- see this file's own README-
style comment block below for examples of each).

Usage: python check_naive_datetime_now.py
Exit code 0 = clean, 1 = violations found (prints each one with a fix
suggestion). Not wired into CI/pre-commit automatically -- run by hand,
or wire it into a pre-commit hook yourself once you're ready to enforce
it on every commit.

Examples of the exemption comment in practice:
    print(f"  {datetime.now():%Y-%m-%d %H:%M}")  # naive-ok: cosmetic console timestamp only
    sleep_for = max(1.0, min(due_times) - datetime.now().timestamp())  # naive-ok: relative delta, both sides local
"""
import re
import sys
from pathlib import Path

SUITE_DIR = Path(__file__).resolve().parent
EXEMPT_FILES = {"clock.py", "check_naive_datetime_now.py"}
EXEMPT_DIR_PREFIXES = ("tests", ".git", ".cache", "strategy_gallery", "dashboard_cache")

PATTERN = re.compile(r"\b(datetime\.now\(\)|pd\.Timestamp\.now\(\))")


def find_violations():
    violations = []
    for path in SUITE_DIR.rglob("*.py"):
        rel = path.relative_to(SUITE_DIR)
        if rel.name in EXEMPT_FILES:
            continue
        if any(str(rel).startswith(prefix) for prefix in EXEMPT_DIR_PREFIXES):
            continue
        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            continue
        for lineno, line in enumerate(text.splitlines(), start=1):
            stripped = line.strip()
            if "naive-ok:" in line:
                continue
            if stripped.startswith("#"):
                continue   # pure-comment line (e.g. documenting an already-fixed bug) -- not live code
            if PATTERN.search(line):
                violations.append((rel, lineno, line.strip()))
    return violations


def main():
    violations = find_violations()
    if not violations:
        print("check_naive_datetime_now: clean -- no bare datetime.now()/pd.Timestamp.now() found.")
        return 0

    print(f"check_naive_datetime_now: {len(violations)} bare call(s) found "
          f"(local time, easy to mistake for UTC -- see clock.py):\n")
    for rel, lineno, line in violations:
        print(f"  {rel}:{lineno}: {line}")
    print("\nFix: use clock.utc_now()/utc_now_naive()/utc_now_epoch() instead, "
          "or add a `# naive-ok: <why>` comment on the line if it's a reviewed, "
          "genuinely-safe case (a cosmetic print, or a same-units relative delta).")
    return 1


if __name__ == "__main__":
    sys.exit(main())
