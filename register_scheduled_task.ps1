# ================================================================
# register_scheduled_task.ps1 — one-time setup for HypeBotSupervisor
# ================================================================
# Run this ONCE from an Administrator PowerShell window:
#   powershell -ExecutionPolicy Bypass -File "C:\Users\lfjim\OneDrive\Desktop\Crypto.Quant.AI - Copy\register_scheduled_task.ps1"
# Registers start_bots.ps1 as a Windows Scheduled Task that survives
# machine sleep, terminal/VS Code closure, and reboots -- see
# start_bots.ps1's own docstring for why this exists.
# ================================================================

$ErrorActionPreference = "Stop"
$ScriptPath = Join-Path $PSScriptRoot "start_bots.ps1"

Write-Host "Registering HypeBotSupervisor to run: $ScriptPath"

$action = New-ScheduledTaskAction -Execute "powershell.exe" `
    -Argument "-NoProfile -ExecutionPolicy Bypass -File `"$ScriptPath`""
$trigger = New-ScheduledTaskTrigger -AtLogOn
$settings = New-ScheduledTaskSettingsSet -RestartCount 999 -RestartInterval (New-TimeSpan -Minutes 1) -ExecutionTimeLimit (New-TimeSpan -Days 0)

$existing = Get-ScheduledTask -TaskName "HypeBotSupervisor" -ErrorAction SilentlyContinue
if ($existing) {
    Write-Host "Task already exists -- unregistering old version first."
    Unregister-ScheduledTask -TaskName "HypeBotSupervisor" -Confirm:$false
}

Register-ScheduledTask -TaskName "HypeBotSupervisor" -Action $action -Trigger $trigger -Settings $settings `
    -Description "Auto-restarting supervisor for 30_live_executor.py (main+scout, live) -- survives sleep/terminal-close/reboot" | Out-Null

Write-Host "Registered. Starting it now..."
Start-ScheduledTask -TaskName "HypeBotSupervisor"

Start-Sleep -Seconds 3
$info = Get-ScheduledTask -TaskName "HypeBotSupervisor" | Get-ScheduledTaskInfo
Write-Host ""
Write-Host "LastRunTime:   $($info.LastRunTime)"
Write-Host "LastTaskResult: $($info.LastTaskResult)  (0 = OK so far; -2147024636/0x80041308 briefly while it's still starting is normal)"
Write-Host ""
Write-Host "Check it actually launched the bot with:"
Write-Host '  Get-Content "C:\Users\lfjim\OneDrive\Desktop\Crypto.Quant.AI - Copy\bot_logs\main.log" -Tail 15'
