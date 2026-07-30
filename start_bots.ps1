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
$Profiles = @("main", "aggressive", "conservative")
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
