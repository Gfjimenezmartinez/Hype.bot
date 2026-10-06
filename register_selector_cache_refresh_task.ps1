# ================================================================
# register_selector_cache_refresh_task.ps1 — one-time setup for
# SelectorCacheRefresh (keeps Scripts 57/62's caches from going stale)
# ================================================================
# Run this ONCE from an Administrator PowerShell window:
#   powershell -ExecutionPolicy Bypass -File "C:\Users\lfjim\OneDrive\Desktop\Crypto.Quant.AI - Copy\register_selector_cache_refresh_task.ps1"
# Registers refresh_selector_caches.ps1 as a weekly Windows Scheduled
# Task -- see that script's own header for why this exists (a real,
# confirmed gap: 57's cache had gone ~46 days stale with nothing to
# refresh it, silently degrading the live bot back to its HMM-only
# fallback for over a month).
#
# Trigger: weekly, Sunday 03:00 (quiet hours, unlikely to overlap with
# active manual trading) -- both underlying scripts' own cache TTLs are
# 7 days, so a weekly cadence keeps entries fresh with margin rather than
# right at the edge of going stale again.
# ================================================================

$ErrorActionPreference = "Stop"
$ScriptPath = Join-Path $PSScriptRoot "refresh_selector_caches.ps1"

Write-Host "Registering SelectorCacheRefresh to run: $ScriptPath"

$action = New-ScheduledTaskAction -Execute "powershell.exe" `
    -Argument "-NoProfile -ExecutionPolicy Bypass -File `"$ScriptPath`""
$trigger = New-ScheduledTaskTrigger -Weekly -DaysOfWeek Sunday -At 3am
# 62_strategy_selector.py alone can run long (7 backtests/ticker) --
# give this plenty of headroom rather than have Task Scheduler kill a
# still-running refresh partway through.
$settings = New-ScheduledTaskSettingsSet -ExecutionTimeLimit (New-TimeSpan -Hours 6) `
    -StartWhenAvailable

$existing = Get-ScheduledTask -TaskName "SelectorCacheRefresh" -ErrorAction SilentlyContinue
if ($existing) {
    Write-Host "Task already exists -- unregistering old version first."
    Unregister-ScheduledTask -TaskName "SelectorCacheRefresh" -Confirm:$false
}

Register-ScheduledTask -TaskName "SelectorCacheRefresh" -Action $action -Trigger $trigger -Settings $settings `
    -Description "Weekly refresh of Scripts 57/62's per-ticker validated-selection caches (regime method, strategy override) so the live bots never silently fall back to their default for weeks unnoticed." | Out-Null

Write-Host "Registered. It will run next Sunday at 3:00 AM (or at next logon if the machine is off then, per -StartWhenAvailable)."
Write-Host ""
Write-Host "To run it once right now instead of waiting for Sunday:"
Write-Host "  Start-ScheduledTask -TaskName SelectorCacheRefresh"
Write-Host ""
Write-Host "Check progress/history with:"
Write-Host '  Get-Content "C:\Users\lfjim\OneDrive\Desktop\Crypto.Quant.AI - Copy\bot_logs\selector_cache_refresh.log" -Tail 30'
