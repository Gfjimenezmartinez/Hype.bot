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
while ($true) {
    Write-WrapperLog "Starting: python $($BotArgs -join ' ')"
    # cmd does the redirection: PowerShell 5.1 would wrap every stderr line
    # of a native exe in an ErrorRecord.
    cmd /c "python $($BotArgs -join ' ') >> `"$BotLog`" 2>&1"
    Write-WrapperLog "30_live_executor.py exited with code $LASTEXITCODE -- restarting in 60s."
    Start-Sleep -Seconds 60
}
