# One-time safe lab restart, Mon Nov 30 2026 (scheduled task CryptoBotsLab-SafeRestart, 1:10pm).
# Loads b137-b140 and the b47/b100 fixes before b100's next decision at 4:14pm. All the safety
# checks are in safe_restart.py; it gives up untouched at 3:52pm. Result: logs\safe_restart.log
Set-Location $PSScriptRoot
$env:PYTHONIOENCODING = "utf-8"
New-Item -ItemType Directory -Force (Join-Path $PSScriptRoot "logs") | Out-Null
$log = Join-Path $PSScriptRoot "logs\safe_restart.log"
cmd /c "python -u safe_restart.py --need 95ed4f0 5d89f28 --expect 97 --clean core/ta.py --deadline `"2026-11-30 15:52`" >> `"$log`" 2>&1"
exit $LASTEXITCODE
