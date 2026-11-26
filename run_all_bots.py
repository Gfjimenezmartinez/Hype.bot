"""
================================================================
run_all_bots.py — Launch all (or a subset of) risk-tiered bots at once
================================================================
Thin process launcher -- starts one subprocess per profile, all with the
SAME flags (--live/--loop/--interval) applied uniformly. This file places
no orders itself and contains no trading logic; every actual decision
still happens inside each profile's own script, independently, in its own
process. Passing --live here means EVERY launched profile places real
orders on its own wallet -- there is no per-profile live/dry-run split in
one invocation (run them as separate commands yourself if you want that).

Rusty/Ziggy/Pebble (main/aggressive/conservative) all run
30_live_executor.py. Scout (new_listing_sniper.py) is a genuinely
different, standalone bot -- its own wallet, own script, own default
--interval (5 min vs. the systematic bots' 15) -- so it's excluded from
the default profile set and from the shared --interval override unless
you explicitly ask for it: pass --interval only when you want to force
every launched profile (Scout included, if launched) to the SAME
cadence; omit it and Scout keeps its own designed default.

(2026-09-14: the scalp bot, 54_scalp_trader.py, and the standalone news
entry bot, news_entry_bot.py, were both removed entirely -- neither ever
had a funded wallet or logged a real trade. Scalp was just decommissioned
(no replacement); the news bot's logic was merged INTO
30_live_executor.py instead (--enable-news, --news-ai-autonomous -- see
that file's own argparse help) as a third strategy sharing the main/
aggressive/conservative wallets already launched here, rather than
needing a 4th standalone process. Its signal has still never been
backtested (see 30_live_executor.py's own NEWS_* constants comment) --
watch it closely regardless of which way you run it.)

Each profile's output goes to its own log file (bot_logs/<profile>.log),
not interleaved on one console -- multiple processes printing concurrently
to the same stdout would be unreadable. Ctrl+C here terminates all
launched subprocesses together (with a grace period, then a hard kill),
so you never end up with orphaned bots still running in the background
after stopping the others.

When run with --loop, a profile's subprocess dying is treated as a crash,
not a normal exit: this launcher restarts it after a 30s backoff, up to 5
times per rolling hour per profile, logging every restart to
bot_logs/supervisor.log and sending a Telegram alert (alerts_config.json,
same schema as 30_live_executor.py's) if configured. Past that cap it stops
retrying and alerts loudly rather than crash-looping forever. This only
covers a subprocess dying -- if THIS process (or the machine) dies, nothing
in-repo restarts it; see start_bots.ps1 for that outer layer.

Usage:
    python run_all_bots.py                                  # dry run, main/aggressive/conservative, once
    python run_all_bots.py --live --loop                     # PLACES REAL ORDERS on all 3, forever
    python run_all_bots.py --profiles main aggressive        # only these two
    python run_all_bots.py --profiles main aggressive conservative scout --live --loop   # + Scout
    python run_all_bots.py --live --loop --interval 10        # force every launched profile to 10 min
================================================================
"""

import argparse
import os
import subprocess
import sys
import time

SUITE_DIR = os.path.dirname(os.path.abspath(__file__))
LOG_DIR = os.path.join(SUITE_DIR, "bot_logs")
ALL_PROFILES = ["main", "aggressive", "conservative"]   # testnet/scout excluded from the default
                                                          # set -- testnet is a sandbox for testing one
                                                          # profile's logic, not a real risk tier to run
                                                          # alongside these; Scout is its own standalone
                                                          # bot with a different cadence, opt-in only.
SCRIPTS = {
    "main": "30_live_executor.py",
    "aggressive": "30_live_executor.py",
    "conservative": "30_live_executor.py",
    "testnet": "30_live_executor.py",
    "scout": "new_listing_sniper.py",
}

RESTART_BACKOFF_SECONDS = 30
MAX_RESTARTS_PER_WINDOW = 5
RESTART_WINDOW_SECONDS = 60 * 60

# Deliberately NOT imported from 30_live_executor.py -- importing that module
# pulls in data_loader's import-time network fetch (SYMBOLS = get_top_universe()),
# which would make this thin process launcher itself network-dependent just to
# start subprocesses. Same alerts_config.json schema/contract, duplicated small.
ALERTS_CONFIG_PATH = os.path.join(SUITE_DIR, "alerts_config.json")
_alerts_config_cache = None


def _load_alerts_config():
    global _alerts_config_cache
    if _alerts_config_cache is None:
        _alerts_config_cache = {}
        if os.path.exists(ALERTS_CONFIG_PATH):
            try:
                import json
                with open(ALERTS_CONFIG_PATH) as f:
                    _alerts_config_cache = json.load(f)
            except Exception:
                pass   # malformed config -- alerting stays disabled, never crashes the launcher over this
    return _alerts_config_cache


def send_alert(message: str):
    """Best-effort Telegram notification. Never raises -- a failed alert must
    never be the thing that takes down the supervisor loop, and running
    without alerts_config.json configured is a fully supported no-op."""
    cfg = _load_alerts_config()
    token = cfg.get("telegram_bot_token")
    chat_id = cfg.get("telegram_chat_id")
    if not token or not chat_id:
        return
    try:
        import requests
        requests.post(f"https://api.telegram.org/bot{token}/sendMessage",
                       json={"chat_id": chat_id, "text": f"[run_all_bots] {message}"},
                       timeout=10)
    except Exception:
        pass


def _supervisor_log(message: str):
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {message}"
    print(f"[run_all_bots] {message}")
    try:
        with open(os.path.join(LOG_DIR, "supervisor.log"), "a") as f:
            f.write(line + "\n")
    except Exception:
        pass


def main():
    p = argparse.ArgumentParser(description="Launch multiple risk-tiered bots at once, one subprocess per profile")
    p.add_argument("--profiles", nargs="*", default=ALL_PROFILES,
                   choices=list(SCRIPTS),
                   help=f"Which profiles to launch (default: all of {ALL_PROFILES}).")
    p.add_argument("--live", action="store_true",
                   help="PLACES REAL ORDERS on EVERY launched profile's own wallet. Without this, all run dry-run.")
    p.add_argument("--shadow", action="store_true",
                   help="Passed to every launched profile: NO new entries are sent, would-be trades go to "
                        "the shadow book (see 30_live_executor.py --shadow). With --live, positions that "
                        "are already open keep being managed.")
    p.add_argument("--loop", action="store_true", help="Run forever on every launched profile.")
    p.add_argument("--interval", type=int, default=None, metavar="MINUTES",
                   help="Minutes between checks in --loop mode, applied to EVERY launched profile "
                        "including Scout. Default: omitted, so each script uses its own designed "
                        "default (15 for the systematic bots, 5 for Scout).")
    p.add_argument("--momentum-profiles", nargs="*", default=[], metavar="PROFILE",
                   help="Subset of --profiles to also pass --enable-momentum to (momentum runs as "
                        "a second strategy on that SAME profile's wallet, sharing its equity/margin "
                        "pool -- see 30_live_executor.py's --enable-momentum help). Default: none. "
                        "A profile listed here that isn't also in --profiles has no effect.")
    args = p.parse_args()

    os.makedirs(LOG_DIR, exist_ok=True)

    print(f"[run_all_bots] Launching {len(args.profiles)} profile(s): {', '.join(args.profiles)}"
          f"  [{'LIVE' if args.live else 'DRY_RUN'}]{'  --loop' if args.loop else ''}")
    if args.live:
        print("[run_all_bots] !! LIVE MODE -- every launched profile below will place real orders "
              "on its own wallet, simultaneously.")

    def _launch(profile):
        # 2026-09-11: explicit user choice to run Scout on the MAIN wallet
        # permanently rather than maintain a 4th funded wallet just for it
        # ("the only thing it does is scout" -- same "one wallet, not
        # several" reasoning already behind main/aggressive sharing one
        # real account, see 30_live_executor.py's _load_other_profile_
        # owned_coins()). The `scout` PROFILE LABEL still exists here (its
        # own bot_logs/scout.log, its own restart tracking, its own
        # position in --profiles) -- only the WALLET arg passed to the
        # actual script is overridden to "main", which is new_listing_
        # sniper.py's own already-supported test-profile value (see that
        # script's --profile choices/comment) and resolves to config.json,
        # the real main wallet. 30_live_executor.py's adopt_unprotected_
        # positions() has a matching exclusion (_load_scout_owned_coins())
        # so it never fights Scout over a position Scout opened.
        wallet_profile = "main" if profile == "scout" else profile
        cmd = [sys.executable, os.path.join(SUITE_DIR, SCRIPTS[profile]), "--profile", wallet_profile]
        if args.live:
            cmd.append("--live")
        if args.shadow:
            cmd.append("--shadow")
        if args.loop:
            cmd.append("--loop")
            if args.interval is not None:
                cmd += ["--interval", str(args.interval)]
        if profile in args.momentum_profiles and SCRIPTS[profile] == "30_live_executor.py":
            cmd.append("--enable-momentum")
        log_path = os.path.join(LOG_DIR, f"{profile}.log")
        print(f"  -> {profile}: {' '.join(cmd)}\n     output -> {log_path}")
        log_file = open(log_path, "a", buffering=1)
        proc = subprocess.Popen(cmd, cwd=SUITE_DIR, stdout=log_file, stderr=subprocess.STDOUT)
        return proc, log_file

    procs = []
    for profile in args.profiles:
        proc, log_file = _launch(profile)
        procs.append({"profile": profile, "proc": proc, "log_file": log_file, "restarts": []})

    print(f"\n[run_all_bots] {len(procs)} process(es) running. Ctrl+C to stop all of them.\n")

    try:
        while procs:
            time.sleep(5)
            still_running = []
            for entry in procs:
                if entry["proc"].poll() is None:
                    still_running.append(entry)
                    continue

                profile = entry["profile"]
                code = entry["proc"].returncode
                entry["log_file"].close()

                if not args.loop:
                    print(f"[run_all_bots] {profile} exited (code {code}) -- "
                          f"see bot_logs/{profile}.log. Others keep running.")
                    continue

                # --loop processes are expected to run forever -- exiting is a
                # crash, not a normal outcome. Restart with backoff, capped so
                # a genuine crash-loop doesn't retry forever.
                now = time.time()
                entry["restarts"] = [t for t in entry["restarts"] if now - t < RESTART_WINDOW_SECONDS]
                if len(entry["restarts"]) >= MAX_RESTARTS_PER_WINDOW:
                    msg = (f"{profile} exited (code {code}) {len(entry['restarts'])} times in the last "
                           f"{RESTART_WINDOW_SECONDS // 60} min -- giving up, NOT restarting again. "
                           f"Check bot_logs/{profile}.log.")
                    _supervisor_log(msg)
                    send_alert(msg)
                    continue

                _supervisor_log(f"{profile} exited (code {code}) -- restarting in "
                                 f"{RESTART_BACKOFF_SECONDS}s (restart {len(entry['restarts']) + 1}/"
                                 f"{MAX_RESTARTS_PER_WINDOW} in this window).")
                send_alert(f"{profile} crashed (code {code}) -- restarting in {RESTART_BACKOFF_SECONDS}s.")
                time.sleep(RESTART_BACKOFF_SECONDS)
                entry["restarts"].append(now)
                entry["proc"], entry["log_file"] = _launch(profile)
                still_running.append(entry)
            procs = still_running
        print("[run_all_bots] All profiles have exited (this is expected if none were run with --loop).")
    except KeyboardInterrupt:
        print("\n[run_all_bots] Stopping all profiles...")
        for entry in procs:
            entry["proc"].terminate()
        for entry in procs:
            try:
                entry["proc"].wait(timeout=15)
            except subprocess.TimeoutExpired:
                print(f"[run_all_bots] {entry['profile']} didn't stop in time -- killing it.")
                entry["proc"].kill()
            entry["log_file"].close()
        print("[run_all_bots] Stopped.")


if __name__ == "__main__":
    main()
