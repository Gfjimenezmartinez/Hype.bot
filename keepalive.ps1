# keepalive.ps1 -- run every 30 min by Task Scheduler (CryptoBotsLabKeepAlive).
# Starts the lab if no run_all.py process exists (after a reboot, log-off, or
# a closed window). start_lab.ps1's own mutex prevents a second copy.
$Lab = $PSScriptRoot
$running = Get-CimInstance Win32_Process | Where-Object { $_.Name -like 'python*' -and $_.CommandLine -like '*run_all.py*' -and $_.CommandLine -notlike '*--once*' }
if (-not $running) {
    New-Item -ItemType Directory -Force (Join-Path $Lab "logs") | Out-Null
    Add-Content (Join-Path $Lab "logs\lab_wrapper.log") "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') keepalive: lab not running -- starting it"
    Start-Process powershell -WindowStyle Minimized -ArgumentList "-NoProfile -ExecutionPolicy Bypass -File `"$Lab\start_lab.ps1`"" -WorkingDirectory $Lab
}
