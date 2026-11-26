# ================================================================
# start_lab.ps1 -- keeps the Crypto Bots Lab (7 paper bots) running
# ================================================================
# Same pattern as Crypto.Quant.AI.Bot.Auto\start_shadow_bot.ps1:
#   * runs run_all.py (every bot: main book + shadow book + shadow ML,
#     $10,000 paper equity each). PAPER ONLY: no keys, no real orders.
#   * restarts it 60s after it exits for ANY reason, forever, until this
#     window is closed
#   * appends everything to logs\lab.log (unbuffered); wrapper events to
#     logs\lab_wrapper.log
#
# Start it detached so closing the editor/terminal doesn't kill it:
#   Start-Process powershell -WindowStyle Minimized -ArgumentList `
#     '-NoProfile -ExecutionPolicy Bypass -File "<lab>\start_lab.ps1"'
# Stop it: close that minimized window (or Stop-Process the powershell +
# python processes). Survives sleep, NOT a reboot / log-off -- for that run
# register_lab_task.ps1 once.
# ================================================================

$LabDir = $PSScriptRoot
$BotArgs = @("-u", "run_all.py")

$LogDir = Join-Path $LabDir "logs"
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null
$BotLog = Join-Path $LogDir "lab.log"
$WrapperLog = Join-Path $LogDir "lab_wrapper.log"

function Write-WrapperLog($Message) {
    $line = "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') $Message"
    Write-Output $line
    Add-Content -Path $WrapperLog -Value $line
}

Set-Location $LabDir
$env:PYTHONIOENCODING = "utf-8"

# Single instance: two labs would write the same state files.
$script:Mutex = New-Object System.Threading.Mutex($false, "Local\CryptoBotsLabWrapper")
if (-not $script:Mutex.WaitOne(0)) {
    Write-WrapperLog "Another start_lab.ps1 is already running -- this copy exits."
    exit 0
}

function Get-OtherLab {
    Get-CimInstance Win32_Process -Filter "Name like 'python%'" |
        Where-Object { $_.CommandLine -like '*run_all.py*' -and $_.CommandLine -notlike '*--once*' }
}

while ($true) {
    $other = Get-OtherLab
    if ($other) {
        Write-WrapperLog "A lab is already running (PID $($other.ProcessId -join ', ')) -- not starting another; checking again in 60s."
        Start-Sleep -Seconds 60
        continue
    }
    Write-WrapperLog "Starting: python $($BotArgs -join ' ')"
    # cmd does the redirection: PowerShell 5.1 would wrap every stderr line
    # of a native exe in an ErrorRecord.
    cmd /c "python $($BotArgs -join ' ') >> `"$BotLog`" 2>&1"
    Write-WrapperLog "run_all.py exited with code $LASTEXITCODE -- restarting in 60s."
    Start-Sleep -Seconds 60
}
