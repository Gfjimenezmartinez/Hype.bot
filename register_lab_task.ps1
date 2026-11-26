# Registers two scheduled tasks (run once, from a normal PowerShell):
#   CryptoBotsLab         - start_lab.ps1 at log-on (the lab survives reboots/log-offs)
#   CryptoBotsLabHealth   - health.py + scoreboard.py daily at 17:30
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
$ps = "powershell.exe"
$start = New-ScheduledTaskAction -Execute $ps -Argument "-NoProfile -WindowStyle Minimized -ExecutionPolicy Bypass -File `"$root\start_lab.ps1`"" -WorkingDirectory $root
Register-ScheduledTask -TaskName "CryptoBotsLab" -Action $start -Trigger (New-ScheduledTaskTrigger -AtLogOn) `
    -Settings (New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -ExecutionTimeLimit 0) -Force
$check = New-ScheduledTaskAction -Execute $ps -Argument "-NoProfile -WindowStyle Hidden -Command `"python health.py *> logs\health.log; python scoreboard.py *> logs\scoreboard.log`"" -WorkingDirectory $root
Register-ScheduledTask -TaskName "CryptoBotsLabHealth" -Action $check -Trigger (New-ScheduledTaskTrigger -Daily -At 17:30) -Force
Write-Host "Registered CryptoBotsLab (at log-on) and CryptoBotsLabHealth (daily 17:30)."
