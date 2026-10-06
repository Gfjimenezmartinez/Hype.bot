# ================================================================
# refresh_selector_caches.ps1 — keeps Scripts 57/62's per-ticker
# validated-selection caches from silently going stale
# ================================================================
# 2026-09-13, built after finding a real, live gap: 15_regime_detection.py
# and 17_trade_planner.py both already read these two scripts' caches
# automatically (read-only) whenever a fresh entry exists -- confirmed
# genuinely wired in, not "standalone" as both scripts' own docstrings
# used to (wrongly) claim. But NOTHING in this repo ever refreshes either
# cache on a schedule; they only update when a human runs the script by
# hand. Found live: .cache/regime_method_selection.json had gone ~46 days
# stale against its 7-day TTL, so the bot had been silently running
# HMM-only for every ticker for over a month with nothing to notice.
#
# This is the fix for THAT root cause -- a standing job that keeps both
# caches fresh automatically, same "system-level change, done deliberately,
# once, by hand" registration pattern as register_scheduled_task.ps1 (see
# that file's own comment for why this script does not register itself).
#
# Runs 57 then 62 SEQUENTIALLY, not in parallel -- both are CPU-bound
# backtest sweeps (real generate_plan()/16_backtesting.py runs per
# ticker), and running them concurrently would just make both slower by
# fighting over the same cores with no offsetting benefit. Expect this to
# take a while: 57 is ~50-80s/ticker (roughly 45-65 min for the full
# universe); 62 runs SEVEN backtests per ticker (its own docstring: "even
# more expensive to recompute casually" than 57) and can run considerably
# longer -- this is exactly why it belongs on a scheduled, unattended
# trigger (e.g. weekly, overnight) rather than something run interactively.
#
# Neither script places an order, touches a broker, or opens a position --
# both are read-only backtests over cached OHLCV history. Safe to run
# alongside the live bots; the only real cost is CPU/time, not money.
#
# To register this as a weekly Windows Scheduled Task, run (ONCE, from an
# Administrator PowerShell window):
#   powershell -ExecutionPolicy Bypass -File "C:\Users\lfjim\OneDrive\Desktop\Crypto.Quant.AI - Copy\register_selector_cache_refresh_task.ps1"
# ================================================================

$SuiteDir = $PSScriptRoot
$LogDir = Join-Path $SuiteDir "bot_logs"
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null
$LogPath = Join-Path $LogDir "selector_cache_refresh.log"

function Write-RefreshLog($Message) {
    $line = "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') $Message"
    Write-Output $line
    Add-Content -Path $LogPath -Value $line
}

Set-Location $SuiteDir

Write-RefreshLog "=== Starting selector cache refresh ==="

Write-RefreshLog "Running 57_regime_method_selector.py..."
try {
    & python "57_regime_method_selector.py" *>> $LogPath
    Write-RefreshLog "57_regime_method_selector.py exited with code $LASTEXITCODE."
} catch {
    Write-RefreshLog "57_regime_method_selector.py threw: $_"
}

Write-RefreshLog "Running 62_strategy_selector.py..."
try {
    & python "62_strategy_selector.py" *>> $LogPath
    Write-RefreshLog "62_strategy_selector.py exited with code $LASTEXITCODE."
} catch {
    Write-RefreshLog "62_strategy_selector.py threw: $_"
}

Write-RefreshLog "=== Selector cache refresh complete ==="
