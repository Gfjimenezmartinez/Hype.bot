# Self-restarting loop for the paper-trading lab. Paper only: no keys, no real orders.
# Usage: .\start_lab.ps1      (Ctrl+C or stop the python/powershell process to end)
$ErrorActionPreference = "Continue"
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
$logs = Join-Path $root "logs"
New-Item -ItemType Directory -Force $logs | Out-Null
$wrapper = Join-Path $logs "lab_wrapper.log"
Set-Location $root
while ($true) {
    Add-Content -Path $wrapper -Value "$(Get-Date -Format s) starting run_all.py"
    & python run_all.py *>> (Join-Path $logs "lab.log")
    Add-Content -Path $wrapper -Value "$(Get-Date -Format s) run_all.py exited ($LASTEXITCODE); restarting in 30s"
    Start-Sleep -Seconds 30
}
