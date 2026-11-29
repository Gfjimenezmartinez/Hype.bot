# Hourly paper pass of the firm on the alpha book's weights (scheduled task CryptoBotsLab-FirmAlpha).
# Reads bot books, writes only ~/.cryptobotslab/firm_alpha/. Places no orders.
$lab = Split-Path -Parent $PSScriptRoot
Set-Location $lab
$log = Join-Path $env:USERPROFILE ".cryptobotslab\firm_alpha\firm.log"
New-Item -ItemType Directory -Force (Split-Path $log) | Out-Null
python -m firm.run_firm --alpha-book --once *>> $log
