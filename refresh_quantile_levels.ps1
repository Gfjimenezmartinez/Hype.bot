# ================================================================
# refresh_quantile_levels.ps1 — keeps quantile_ladder.py's level files fresh
# ================================================================
# 2026-11-21. llm_advisor.quantile_levels_context() feeds the quantile /
# support-resistance levels (quantile_ladder_multi_horizon.csv,
# support_resistance_levels.csv) into every entry review, but only while
# they are < QUANTILE_MAX_AGE_HOURS (48h) old -- past that it silently
# drops them and the advisor reviews without levels. Nothing refreshed
# them except a human running the script, the same gap that left Script
# 57's cache 46 days stale (see refresh_selector_caches.ps1).
#
# Runs `python quantile_ladder.py` (no --copy: an unattended run must not
# overwrite whatever is on the clipboard). Public Hyperliquid candles only;
# places nothing, touches no broker. A few minutes per run.
# Registered by register_quantile_levels_refresh_task.ps1 (run that once).
# ================================================================

$SuiteDir = $PSScriptRoot
$LogDir = Join-Path $SuiteDir "bot_logs"
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null
$LogPath = Join-Path $LogDir "quantile_levels_refresh.log"

function Write-RefreshLog($Message) {
    $line = "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') $Message"
    Write-Output $line
    Add-Content -Path $LogPath -Value $line
}

Set-Location $SuiteDir

Write-RefreshLog "=== Starting quantile level refresh ==="
try {
    # Out-File -Encoding utf8, not *>>: PowerShell 5's *>> appends UTF-16 into this UTF-8 log
    & python "quantile_ladder.py" 2>&1 | Out-File -FilePath $LogPath -Append -Encoding utf8
    Write-RefreshLog "quantile_ladder.py exited with code $LASTEXITCODE."
} catch {
    Write-RefreshLog "quantile_ladder.py threw: $_"
}
Write-RefreshLog "=== Quantile level refresh complete ==="
