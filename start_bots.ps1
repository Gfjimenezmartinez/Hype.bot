# ================================================================
# start_bots.ps1 — outer-layer supervisor for run_all_bots.py
# ================================================================
# run_all_bots.py already restarts an individual --profile subprocess if it
# crashes (see its own module docstring). This script exists for the layer
# BELOW that: if the run_all_bots.py process itself dies (machine reboot,
# sleep, someone closing the terminal, python.exe crashing outright),
# nothing in-repo restarts it -- Python code can't protect against its own
# process disappearing.
#
# This wrapper is meant to be registered as a Windows Task Scheduler task
# with:
#   - Trigger: "At log on" (so it comes back after a reboot)
#   - Settings: "If the task fails, restart every 1 minute, up to 999 times"
#     (Task Scheduler's own built-in restart-on-failure option)
# Task Scheduler restarting THIS script covers the case run_all_bots.py's
# own internal restart logic can't: the whole process tree being gone.
#
# This script does NOT register itself -- registration is a system-level
# change outside the repo, done deliberately, once, by hand. Example:
#
#   $action  = New-ScheduledTaskAction -Execute "powershell.exe" `
#       -Argument '-NoProfile -ExecutionPolicy Bypass -File "C:\path\to\start_bots.ps1"'
#   $trigger = New-ScheduledTaskTrigger -AtLogOn
#   $settings = New-ScheduledTaskSettingsSet -RestartCount 999 -RestartInterval (New-TimeSpan -Minutes 1)
#   Register-ScheduledTask -TaskName "HypeBotSupervisor" -Action $action -Trigger $trigger -Settings $settings
#
# Edit $Profiles / $ExtraArgs below before registering -- defaults to
# LIVE MODE on main/aggressive/conservative. Review before running.
# ================================================================

$SuiteDir = $PSScriptRoot
# "scout" added 2026-09-11 -- new_listing_sniper.py had NEVER actually been
# launched by this wrapper (confirmed: .cache/known_hyperliquid_listings.json
# hadn't updated since 2026-07-24, a 7-week gap that missed PONS and 34
# other new listings entirely). Runs on the MAIN wallet (config.json), not a
# separate config.scout.json -- explicit user choice, "the only thing it
# does is scout," no interest in a 4th wallet to manage. This wrapper calls
# run_all_bots.py, which is where the actual wallet override lives (its own
# 2026-09-11 comment: "scout" as a --profiles label still gets its own log/
# restart tracking, only the underlying --profile passed to new_listing_
# sniper.py is forced to "main"). 30_live_executor.py's adopt_unprotected_
# positions() has a matching exclusion so it never fights Scout over a
# position Scout opened on the shared wallet.
# "aggressive" deliberately excluded (2026-08-19 user decision, unrelated to
# scout) -- config.aggressive.json turned out to hold MAIN's exact wallet
# credentials rather than its own, causing real double-order losses; user
# chose to just stop running that profile rather than fix the credential
# split. Never re-add it here without a genuinely separate wallet behind it.
# "conservative" also excluded (2026-09-11) -- config.conservative.json
# doesn't exist yet (only the .example template does), so including it here
# would just crash-loop that one subprocess under Task Scheduler's restart
# setting, forever, for no reason. Add it back once that wallet is actually
# set up.
$Profiles = @("main", "scout")
# --enable-momentum only on "main" (2026-09-11, matches the user's own
# actual live command -- --momentum-profiles is run_all_bots.py's per-
# profile opt-in, see that file's own flag).
$MomentumProfiles = @("main")
$ExtraArgs = @("--live", "--loop")

$LogDir = Join-Path $SuiteDir "bot_logs"
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null
$WrapperLog = Join-Path $LogDir "wrapper.log"

function Write-WrapperLog($Message) {
    $line = "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') $Message"
    Write-Output $line
    Add-Content -Path $WrapperLog -Value $line
}

Set-Location $SuiteDir
$cmdArgs = @("run_all_bots.py", "--profiles") + $Profiles + $ExtraArgs
if ($MomentumProfiles.Count -gt 0) {
    $cmdArgs += @("--momentum-profiles") + $MomentumProfiles
}
Write-WrapperLog "Starting: python $($cmdArgs -join ' ')"

try {
    & python @cmdArgs
    Write-WrapperLog "run_all_bots.py exited with code $LASTEXITCODE."
} catch {
    Write-WrapperLog "run_all_bots.py threw: $_"
}

# Non-zero/unexpected exit here means Task Scheduler's restart-on-failure
# setting is what brings this back -- this script does not loop itself, to
# avoid two independent retry loops (this one and run_all_bots.py's own)
# fighting each other.
exit 1
