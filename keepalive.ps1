# keepalive.ps1 -- run every 30 min by Task Scheduler (CryptoBotsLabKeepAlive).
# Starts the lab (run_all.py), the data collectors (run_collectors.py) and the
# prediction-market bots (run_predmkt.py) if any process is missing (after a reboot, log-off, or a closed window).
# Each wrapper's own mutex prevents a second copy.
$Lab = $PSScriptRoot
New-Item -ItemType Directory -Force (Join-Path $Lab "logs") | Out-Null
$procs = Get-CimInstance Win32_Process | Where-Object { $_.Name -like 'python*' -and $_.CommandLine -notlike '*--once*' }
foreach ($job in @(@{ py = 'run_all.py'; ps1 = 'start_lab.ps1'; log = 'lab_wrapper.log'; name = 'lab' },
                   @{ py = 'run_collectors.py'; ps1 = 'start_collectors.ps1'; log = 'collectors_wrapper.log'; name = 'collectors' },
                   @{ py = 'run_predmkt.py'; ps1 = 'start_predmkt.ps1'; log = 'predmkt_wrapper.log'; name = 'predmkt' })) {
    $running = $procs | Where-Object { $_.CommandLine -like "*$($job.py)*" -and $_.CommandLine -notlike '*--minutes*' }
    if (-not $running) {
        Add-Content (Join-Path $Lab "logs\$($job.log)") "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') keepalive: $($job.name) not running -- starting it"
        Start-Process powershell -WindowStyle Minimized -ArgumentList "-NoProfile -ExecutionPolicy Bypass -File `"$Lab\$($job.ps1)`"" -WorkingDirectory $Lab
    }
}
