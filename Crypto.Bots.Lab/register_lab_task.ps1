# Registers two scheduled tasks (run once, from a normal PowerShell):
#   CryptoBotsLabKeepAlive - keepalive.ps1 every 30 min (restarts the lab if it isn't running)
#   CryptoBotsLabReview   - daily_review.ps1 at 10:30 and 18:30 (report in reports)
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
$ps = "powershell.exe"
# An AtLogOn trigger needs admin ("Access is denied" for a normal user), so the
# lab is kept alive by a 30-minute repeating task instead: it starts the lab
# whenever no run_all.py process exists (after a reboot, log-off or closed window).
$keep = New-ScheduledTaskAction -Execute $ps -Argument "-NoProfile -WindowStyle Hidden -ExecutionPolicy Bypass -File `"$root\keepalive.ps1`"" -WorkingDirectory $root
$every30 = New-ScheduledTaskTrigger -Once -At (Get-Date).AddMinutes(2) -RepetitionInterval (New-TimeSpan -Minutes 30)
Register-ScheduledTask -TaskName "CryptoBotsLabKeepAlive" -Action $keep -Trigger $every30 `
    -Settings (New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -StartWhenAvailable -MultipleInstances IgnoreNew) -Force
$review = New-ScheduledTaskAction -Execute $ps -Argument "-NoProfile -WindowStyle Hidden -ExecutionPolicy Bypass -File `"$root\daily_review.ps1`"" -WorkingDirectory $root
$times = @((New-ScheduledTaskTrigger -Daily -At 10:30), (New-ScheduledTaskTrigger -Daily -At 18:30))
Register-ScheduledTask -TaskName "CryptoBotsLabReview" -Action $review -Trigger $times `
    -Settings (New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -StartWhenAvailable -WakeToRun) -Force
Unregister-ScheduledTask -TaskName "CryptoBotsLabHealth" -Confirm:$false -ErrorAction SilentlyContinue
Write-Host "Registered CryptoBotsLabKeepAlive (every 30 min) and CryptoBotsLabReview (10:30 + 18:30 daily, wakes the PC, runs late if missed)."
