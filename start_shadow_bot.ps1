# ================================================================
# start_shadow_bot.ps1 -- keeps the SHADOW (paper) main bot running
# ================================================================
# 2026-11-24: the wallet was emptied on Nov 21, and the shadow bot was then
# relaunched without --loop, so it ran a single cycle and exited, leaving
# Nov 21-24 with no shadow data. This wrapper:
#   * runs 30_live_executor.py --shadow --shadow-equity <paper $> --loop
#     WITHOUT --live: nothing can reach the exchange (wallet is empty anyway)
#   * restarts it 60s after it exits for ANY reason (crash, error, Ctrl+C
#     inside the child), forever, until this window is closed
#   * appends everything to bot_logs\main_shadow.log (unbuffered)
#
# Start it detached so closing the editor/terminal doesn't kill it:
#   Start-Process powershell -WindowStyle Minimized -ArgumentList `
#     '-NoProfile -ExecutionPolicy Bypass -File "<repo>\start_shadow_bot.ps1"'
# Stop it: close that minimized window (or Stop-Process the powershell +
# python processes). Survives sleep (it resumes on wake) but NOT a reboot /
# log-off -- for that, register it with Task Scheduler "At log on" like
# start_bots.ps1's header shows.
# ================================================================

$SuiteDir = $PSScriptRoot
$PaperEquity = 10000   # 2026-11-25: raised from 600 (user request). Shadow trades opened before 2026-11-26 02:10 UTC were sized off $600 -- compare across the change in R, not dollars.
$BotArgs = @("-u", "30_live_executor.py", "--profile", "main",
             "--shadow", "--shadow-equity", "$PaperEquity",
             "--enable-momentum", "--no-scout", "--loop")

$LogDir = Join-Path $SuiteDir "bot_logs"
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null
$BotLog = Join-Path $LogDir "main_shadow.log"
$WrapperLog = Join-Path $LogDir "shadow_wrapper.log"

function Write-WrapperLog($Message) {
    $line = "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') $Message"
    Write-Output $line
    Add-Content -Path $WrapperLog -Value $line
}

Set-Location $SuiteDir
$env:PYTHONIOENCODING = "utf-8"

# Single-instance guard (2026-11-25): a second wrapper (log-on task + a manual
# start, or two sessions) would run two shadow bots writing the same logs and
# state files. The mutex stops a second wrapper; the process check below also
# covers a shadow bot started some other way (e.g. by hand, or by a wrapper
# launched before this guard existed).
$script:Mutex = New-Object System.Threading.Mutex($false, "Local\QuantShadowBotWrapper")
if (-not $script:Mutex.WaitOne(0)) {
    Write-WrapperLog "Another start_shadow_bot.ps1 is already running -- this copy exits."
    exit 0
}

function Get-OtherShadowBot {
    Get-CimInstance Win32_Process -Filter "Name like 'python%'" |
        Where-Object { $_.CommandLine -like '*30_live_executor.py*' -and $_.CommandLine -like '*--shadow*' }
}

while ($true) {
    $other = Get-OtherShadowBot
    if ($other) {
        Write-WrapperLog "A shadow bot is already running (PID $($other.ProcessId -join ', ')) -- not starting another; checking again in 60s."
        Start-Sleep -Seconds 60
        continue
    }
    Write-WrapperLog "Starting: python $($BotArgs -join ' ')"
    # cmd does the redirection: PowerShell 5.1 would wrap every stderr line
    # of a native exe in an ErrorRecord.
    cmd /c "python $($BotArgs -join ' ') >> `"$BotLog`" 2>&1"
    Write-WrapperLog "30_live_executor.py exited with code $LASTEXITCODE -- restarting in 60s."
    Start-Sleep -Seconds 60
}
