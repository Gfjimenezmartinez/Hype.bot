# Runs shadow_review.py once (Task Scheduler job QuantShadowReview, 2026-12-02 10:00
# local) and opens the report it writes. Read-only: places no orders. Output also
# goes to bot_logs\shadow_review_run.log.
$SuiteDir = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $SuiteDir
$env:PYTHONIOENCODING = "utf-8"
$RunLog = Join-Path $SuiteDir "bot_logs\shadow_review_run.log"
Add-Content -Path $RunLog -Value "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') starting shadow_review.py"
$out = & python -W ignore shadow_review.py 2>&1 | Out-String
Add-Content -Path $RunLog -Value $out
$m = [regex]::Match($out, "wrote (.+?\.md)")
if ($m.Success -and (Test-Path $m.Groups[1].Value)) {
    Start-Process $m.Groups[1].Value
} else {
    Start-Process $RunLog
}
