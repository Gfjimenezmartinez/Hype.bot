# ================================================================
# register_quantile_levels_refresh_task.ps1 — one-time setup for
# QuantileLevelsRefresh (keeps the LLM advisor's levels from going stale)
# ================================================================
# Run this ONCE from a PowerShell window:
#   powershell -ExecutionPolicy Bypass -File "<this folder>\register_quantile_levels_refresh_task.ps1"
# Registers refresh_quantile_levels.ps1 as a Windows Scheduled Task --
# see that script's header for why. Same deliberate, by-hand registration
# pattern as register_selector_cache_refresh_task.ps1.
#
# Trigger: twice daily, 06:00 and 18:00 local. The advisor drops levels
# older than 48h, and the 1d band is a next-day range around the as-of
# price, so twice a day keeps it close to the live price with plenty of
# margin. -StartWhenAvailable catches up after the machine was off.
# ================================================================

$ErrorActionPreference = "Stop"
$ScriptPath = Join-Path $PSScriptRoot "refresh_quantile_levels.ps1"
$TaskName = "QuantileLevelsRefresh"

Write-Host "Registering $TaskName to run: $ScriptPath"

$action = New-ScheduledTaskAction -Execute "powershell.exe" `
    -Argument "-NoProfile -ExecutionPolicy Bypass -File `"$ScriptPath`""
$triggers = @((New-ScheduledTaskTrigger -Daily -At 6am), (New-ScheduledTaskTrigger -Daily -At 6pm))
$settings = New-ScheduledTaskSettingsSet -ExecutionTimeLimit (New-TimeSpan -Minutes 30) -StartWhenAvailable

$existing = Get-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue
if ($existing) {
    Write-Host "Task already exists -- unregistering old version first."
    Unregister-ScheduledTask -TaskName $TaskName -Confirm:$false
}

Register-ScheduledTask -TaskName $TaskName -Action $action -Trigger $triggers -Settings $settings `
    -Description "Twice-daily refresh of quantile_ladder.py's level CSVs so llm_advisor's entry reviews keep their quantile / support-resistance context (dropped when > 48h old)." | Out-Null

Write-Host "Registered. Next runs at 06:00 and 18:00 (or at next logon if the machine was off)."
Write-Host ""
Write-Host "To run it once right now:"
Write-Host "  Start-ScheduledTask -TaskName $TaskName"
Write-Host ""
Write-Host "Check history with:"
Write-Host "  Get-Content `"$PSScriptRoot\bot_logs\quantile_levels_refresh.log`" -Tail 30"
