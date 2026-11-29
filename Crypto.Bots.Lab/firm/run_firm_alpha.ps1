# Hourly paper pass of the firm on the alpha book's weights (scheduled task CryptoBotsLab-FirmAlpha).
# Reads bot books, writes only ~/.cryptobotslab/firm_alpha/. Places no orders.
# Runs python through cmd like start_lab.ps1 does; -X faulthandler + the pass's own watchdog
# print a traceback instead of hanging the task.
$lab = Split-Path -Parent $PSScriptRoot
Set-Location $lab
$dir = Join-Path $env:USERPROFILE ".cryptobotslab\firm_alpha"
New-Item -ItemType Directory -Force $dir | Out-Null
$log = Join-Path $dir "firm.log"
cmd /c "python -u -X faulthandler -m firm.run_firm --alpha-book --once >> `"$log`" 2>&1"
