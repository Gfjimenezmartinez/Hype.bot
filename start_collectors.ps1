# ================================================================
# start_collectors.ps1 -- keeps the data collectors (run_collectors.py) running
# ================================================================
# Same pattern as start_lab.ps1:
#   * runs run_collectors.py (positioning census, market context, WebSocket
#     recorder -- docs/EDGE_RESEARCH_PLAN.md). READ-ONLY public data: no keys,
#     no orders on any venue.
#   * restarts it 60s after it exits for ANY reason, forever, until this
#     window is closed
#   * appends everything to logs\collectors.log; wrapper events to
#     logs\collectors_wrapper.log
# Started (and restarted after a reboot) by keepalive.ps1 every 30 min.
# ================================================================

$LabDir = $PSScriptRoot
$BotArgs = @("-u", "run_collectors.py")

$LogDir = Join-Path $LabDir "logs"
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null
$BotLog = Join-Path $LogDir "collectors.log"
$WrapperLog = Join-Path $LogDir "collectors_wrapper.log"

function Write-WrapperLog($Message) {
    $line = "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') $Message"
    Write-Output $line
    Add-Content -Path $WrapperLog -Value $line
}

Set-Location $LabDir
$env:PYTHONIOENCODING = "utf-8"

# Single instance: two labs would write the same state files.
$script:Mutex = New-Object System.Threading.Mutex($false, "Local\CryptoBotsLabCollectorsWrapper")
if (-not $script:Mutex.WaitOne(0)) {
    Write-WrapperLog "Another start_lab.ps1 is already running -- this copy exits."
    exit 0
}

function Get-OtherLab {
    Get-CimInstance Win32_Process -Filter "Name like 'python%'" |
        Where-Object { $_.CommandLine -like '*run_collectors.py*' -and $_.CommandLine -notlike '*--once*' }
}

while ($true) {
    $other = Get-OtherLab
    if ($other) {
        Write-WrapperLog "Collectors already running (PID $($other.ProcessId -join ', ')) -- not starting another; checking again in 60s."
        Start-Sleep -Seconds 60
        continue
    }
    Write-WrapperLog "Starting: python $($BotArgs -join ' ')"
    # cmd does the redirection: PowerShell 5.1 would wrap every stderr line
    # of a native exe in an ErrorRecord.
    cmd /c "python $($BotArgs -join ' ') >> `"$BotLog`" 2>&1"
    Write-WrapperLog "run_collectors.py exited with code $LASTEXITCODE -- restarting in 60s."
    Start-Sleep -Seconds 60
}
