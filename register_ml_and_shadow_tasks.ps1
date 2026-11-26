# ================================================================
# register_ml_and_shadow_tasks.ps1 -- one-time Task Scheduler setup (2026-11-24)
# ================================================================
# 1. QuantMLAccuracyDaily: runs 29_live_accuracy_check.py once a day, after the
#    00:00 UTC daily close (17:15 local = 01:15 UTC in PST). It grades
#    yesterday's ML calls in predictions_log.csv and logs today's -- the only
#    ML track record in the repo. It had never been scheduled, so
#    predictions_log.csv didn't exist. Paper only, places no orders.
#    Output: bot_logs\ml_accuracy.log
# 2. QuantShadowBot: starts start_shadow_bot.ps1 at log-on, so the shadow
#    (paper, no --live) bot comes back after a reboot. NOT started here --
#    a copy may already be running; start it by hand if not.
# Re-running this script replaces both tasks.
# ================================================================
$ErrorActionPreference = "Stop"
$Suite = $PSScriptRoot
$LogDir = Join-Path $Suite "bot_logs"
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null

function Set-QuantTask($Name, $Action, $Trigger, $Settings, $Description, $Principal = $null) {
    if (Get-ScheduledTask -TaskName $Name -ErrorAction SilentlyContinue) {
        Unregister-ScheduledTask -TaskName $Name -Confirm:$false
    }
    $extra = @{}
    if ($Principal) { $extra["Principal"] = $Principal }
    Register-ScheduledTask -TaskName $Name -Action $Action -Trigger $Trigger -Settings $Settings `
        -Description $Description @extra | Out-Null
    Write-Host "Registered $Name"
}

# --- 1. daily ML accuracy grader ---
$mlLog = Join-Path $LogDir "ml_accuracy.log"
$mlCmd = "/c cd /d `"$Suite`" && set PYTHONIOENCODING=utf-8 && echo ==== %DATE% %TIME% ==== >> `"$mlLog`" && python -u 29_live_accuracy_check.py >> `"$mlLog`" 2>&1"
$mlAction = New-ScheduledTaskAction -Execute "cmd.exe" -Argument $mlCmd -WorkingDirectory $Suite
$mlTrigger = New-ScheduledTaskTrigger -Daily -At "17:15"
# Battery flags (2026-11-25): Windows' default stops a task when a laptop
# unplugs -- that killed the first 17:15 run (0x8007042B).
$mlSettings = New-ScheduledTaskSettingsSet -StartWhenAvailable -ExecutionTimeLimit (New-TimeSpan -Hours 2) `
    -RestartCount 3 -RestartInterval (New-TimeSpan -Minutes 10) -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries
Set-QuantTask "QuantMLAccuracyDaily" $mlAction $mlTrigger $mlSettings `
    "Daily ML track record: grades yesterday's ML calls and logs today's (29_live_accuracy_check.py). Paper only."

# --- 2. shadow bot at log-on ---
$shadowScript = Join-Path $Suite "start_shadow_bot.ps1"
$shAction = New-ScheduledTaskAction -Execute "powershell.exe" `
    -Argument "-NoProfile -WindowStyle Minimized -ExecutionPolicy Bypass -File `"$shadowScript`"" -WorkingDirectory $Suite
# -User on the trigger + an Interactive principal = "at MY log-on", which a
# normal (non-admin) account may register; a bare -AtLogOn means any user's
# log-on and needs admin -- that's why this step failed the first time.
$me = "$env:USERDOMAIN\$env:USERNAME"
$shTrigger = New-ScheduledTaskTrigger -AtLogOn -User $me
$shPrincipal = New-ScheduledTaskPrincipal -UserId $me -LogonType Interactive -RunLevel Limited
$shSettings = New-ScheduledTaskSettingsSet -ExecutionTimeLimit (New-TimeSpan -Days 0) -MultipleInstances IgnoreNew `
    -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries
Set-QuantTask "QuantShadowBot" $shAction $shTrigger $shSettings `
    "Shadow (paper, no --live) main bot on paper equity via start_shadow_bot.ps1. No real orders." $shPrincipal

Get-ScheduledTask -TaskName "QuantMLAccuracyDaily", "QuantShadowBot" | Select-Object TaskName, State
