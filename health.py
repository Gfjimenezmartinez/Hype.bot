"""Silent-failure check: is every bot alive and cycling?

    python health.py        # exit code 1 if any bot is stale or erroring

The parent bot's worst problems ran for days unnoticed (ML never trained,
$0.01 equity halting every cycle, no order rows Nov 15-19). This flags:
  * no heartbeat in 10 minutes          -> the process is down
  * last decision cycle older than 2.5 x its interval -> cycles not running
  * last tick ended in an error
"""
import json
import os
import sys
from datetime import datetime, timezone

ROOT = os.path.dirname(os.path.abspath(__file__))
CYCLE_S = {"5m": 300, "15m": 900, "1h": 3600, "4h": 14400, "1d": 86400}


def lab_started():
    """Local time of the wrapper's last 'Starting' line (None if unknown)."""
    try:
        lines = [l for l in open(os.path.join(ROOT, "logs", "lab_wrapper.log"), encoding="utf-8") if "Starting" in l]
        return datetime.strptime(lines[-1][:19], "%Y-%m-%d %H:%M:%S") if lines else None
    except Exception:
        return None


def recent_crashes():
    """Wrapper restarts after a non-zero exit in the last 24h (local time)."""
    out = []
    try:
        for line in open(os.path.join(ROOT, "logs", "lab_wrapper.log"), encoding="utf-8"):
            # code -1 = stopped from outside (Stop-Process during a deliberate restart); a real crash exits 1
            if "exited with code" in line and "code 0" not in line and "code -1 " not in line:
                t = datetime.strptime(line[:19], "%Y-%m-%d %H:%M:%S")
                if (datetime.now() - t).total_seconds() < 86400:
                    out.append(line[:19])
    except Exception:
        pass
    return out


def main():
    now = datetime.now(timezone.utc).replace(tzinfo=None)
    started = lab_started()
    warming = started is not None and (datetime.now() - started).total_seconds() < 30 * 60
    sys.path.insert(0, ROOT)
    from core.paths import bot_data_dir
    bad = 0
    crashes = recent_crashes()
    if crashes:
        print(f"PROBLEM    lab process crashed {len(crashes)}x in the last 24h (last: {crashes[-1]}) -- see logs/lab.log")
        bad += 1
    for name in sorted(os.listdir(os.path.join(ROOT, "bots"))):
        d = bot_data_dir(name)
        path = os.path.join(d, "heartbeat.json")
        if not os.path.exists(os.path.join(ROOT, "bots", name, "bot.py")):
            continue
        if not os.path.exists(path):
            print(f"NEVER RAN  {name}")
            bad += 1
            continue
        hb = json.load(open(path))
        problems = []
        age = (now - datetime.fromisoformat(hb["last_tick"])).total_seconds()
        if age > 600 and not warming:
            problems.append(f"no tick for {age / 60:.0f} min")
        if hb.get("last_cycle"):
            cage = (now - datetime.fromisoformat(hb["last_cycle"])).total_seconds()
            if cage > 2.5 * CYCLE_S[hb["cycle"]]:
                problems.append(f"last cycle {cage / 3600:.1f}h ago")
        elif not warming:
            problems.append("no decision cycle yet")
        if hb.get("halted"):
            problems.append(f"CIRCUIT BREAKER: {hb['halted']}")
        if hb.get("status") != "ok":
            problems.append(f"error: {hb.get('error')}")
        bad += bool(problems)
        shadow = f" shadow={hb.get('shadow_equity')}/{hb.get('shadow_open')}" if hb.get("shadow_equity") is not None else ""
        api = hb.get("api") or {}
        if api.get("http_429"):
            shadow += f" 429s={api['http_429']}"
        print(f"{'PROBLEM' if problems else ('warming' if warming else 'ok'):10s} {name:22s} equity={hb.get('equity')} open={hb.get('open_positions')}"
              f"{shadow} ml={hb.get('ml_status')}({hb.get('ml_labeled')}) {'; '.join(problems)}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
