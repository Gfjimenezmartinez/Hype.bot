# ================================================================
# start_predmkt.ps1 -- keeps the prediction-market paper bots (run_predmkt.py) running
# ================================================================
# Same pattern as start_lab.ps1 / start_collectors.ps1:
#   * runs run_predmkt.py (predbots/ b64-b71: Polymarket + Hyperliquid HIP-4
#     binary contracts). PAPER ONLY: public data, no keys, no orders.
#   * restarts it 60s after it exits for ANY reason, forever, until this
#     window is closed
#   * appends everything to logs\predmkt.log; wrapper events to
#     logs\predmkt_wrapper.log
# Started (and restarted after a reboot) by keepalive.ps1 every 30 min.
# ================================================================

$LabDir = $PSScriptRoot
$BotArgs = @("-u", "run_predmkt.py")

$LogDir = Join-Path $LabDir "logs"
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null
$BotLog = Join-Path $LogDir "predmkt.log"
$WrapperLog = Join-Path $LogDir "predmkt_wrapper.log"

function Write-WrapperLog($Message) {
    $line = "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') $Message"
    Write-Output $line
    Add-Content -Path $WrapperLog -Value $line
}

Set-Location $LabDir
$env:PYTHONIOENCODING = "utf-8"

# Single instance: two labs would write the same state files.
$script:Mutex = New-Object System.Threading.Mutex($false, "Local\CryptoBotsLabPredmktWrapper")
if (-not $script:Mutex.WaitOne(0)) {
    Write-WrapperLog "Another start_predmkt.ps1 is already running -- this copy exits."
    exit 0
}

function Get-OtherLab {
    Get-CimInstance Win32_Process -Filter "Name like 'python%'" |
        Where-Object { $_.CommandLine -like '*run_predmkt.py*' -and $_.CommandLine -notlike '*--minutes*' }
}

while ($true) {
    $other = Get-OtherLab
    if ($other) {
        Write-WrapperLog "Prediction-market bots already running (PID $($other.ProcessId -join ', ')) -- not starting another; checking again in 60s."
        Start-Sleep -Seconds 60
        continue
    }
    Write-WrapperLog "Starting: python $($BotArgs -join ' ')"
    # cmd does the redirection: PowerShell 5.1 would wrap every stderr line
    # of a native exe in an ErrorRecord.
    cmd /c "python $($BotArgs -join ' ') >> `"$BotLog`" 2>&1"
    Write-WrapperLog "run_predmkt.py exited with code $LASTEXITCODE -- restarting in 60s."
    Start-Sleep -Seconds 60
}
