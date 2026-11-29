# ================================================================
# daily_review.ps1 -- unattended lab check, writes one report file
# ================================================================
# Runs health.py, audit.py, scoreboard.py and firm\promotion.py, checks that
# the lab and the parent shadow bot processes are alive, and RESTARTS the lab
# if its process is gone. Output: reports\review_<date>_<time>.md
# Scheduled by register_lab_task.ps1 (10:30 and 18:30 daily).
# ================================================================
$Lab = $PSScriptRoot
Set-Location $Lab
$env:PYTHONIOENCODING = "utf-8"
New-Item -ItemType Directory -Force (Join-Path $Lab "reports") | Out-Null
$stamp = Get-Date -Format "yyyy-MM-dd_HHmm"
$out = Join-Path $Lab "reports\review_$stamp.md"

function Section($title, $cmd) {
    Add-Content $out "`n## $title`n"
    Add-Content $out '```'
    $text = cmd /c "$cmd 2>&1"
    $code = $LASTEXITCODE
    Add-Content $out ($text -join "`n")
    Add-Content $out '```'
    Add-Content $out "exit code: $code"
    return $code
}

Set-Content $out "# Lab review $stamp"

# processes
$labProc = Get-CimInstance Win32_Process | Where-Object { $_.Name -like 'python*' -and $_.CommandLine -like '*run_all.py*' -and $_.CommandLine -notlike '*--once*' }
$parent = Get-CimInstance Win32_Process | Where-Object { $_.Name -like 'python*' -and $_.CommandLine -like '*30_live_executor.py*' -and $_.CommandLine -like '*--shadow*' }
Add-Content $out "`n## Processes`n"
Add-Content $out ("- lab (run_all.py): " + $(if ($labProc) { "running, PID $($labProc.ProcessId -join ', ')" } else { "NOT RUNNING -- restarting it now" }))
Add-Content $out ("- parent shadow bot (30_live_executor.py --shadow): " + $(if ($parent) { "running, PID $($parent.ProcessId -join ', ')" } else { "NOT RUNNING (not restarted by this script -- it belongs to the parent repo)" }))
if (-not $labProc) {
    Start-Process powershell -WindowStyle Minimized -ArgumentList "-NoProfile -ExecutionPolicy Bypass -File `"$Lab\start_lab.ps1`"" -WorkingDirectory $Lab
    Add-Content $out "- lab restart issued at $(Get-Date -Format s)"
}

$h = Section "Health" "python health.py"
$a = Section "Audit (independent recomputation)" "python audit.py"
$s = Section "Scoreboard" "python scoreboard.py"
$p = Section "Promotion status" "python firm\promotion.py"
Section "Alpha book (paper CVaR allocator on BTC-hedged bot returns)" "python firm\alpha_book.py" | Out-Null
Section "Firm on the alpha book (one netted paper ledger, a pass per review)" "python -m firm.run_firm --alpha-book --once && python -m firm.feed" | Out-Null

# Edge studies (docs/EDGE_RESEARCH_PLAN.md) once a day, on the evening run only: the
# execution study must see every signal within HL's ~3.5 days of 1m bars; the others
# report INSUFFICIENT until their data exists. Informational -- not part of the verdict.
if ((Get-Date).Hour -ge 17) {
    Section "Edge #2: maker-first execution (cumulative)" "python research\edge\execution_study.py" | Out-Null
    Section "Edge #1: positioning / liquidation maps" "python research\edge\positioning_study.py" | Out-Null
    Section "Edge #4: lead-lag on 1s quotes" "python research\edge\leadlag_1s_study.py" | Out-Null
    Section "Edge #5: meta-labeling" "python research\edge\meta_label.py" | Out-Null
}

$verdict = if ($labProc -and $h -eq 0 -and $a -eq 0) { "ALL OK" } else { "NEEDS ATTENTION (health=$h audit=$a lab=$([bool]$labProc))" }
Add-Content $out "`n## Verdict: $verdict"
Set-Content (Join-Path $Lab "reports\LATEST.txt") "$stamp  $verdict  -> reports\review_$stamp.md"
