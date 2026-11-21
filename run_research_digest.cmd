@echo off
rem Scheduled-task entry point for research_digest.py.
rem   usage: run_research_digest.cmd 3d | 1w | 1m
rem Output of every run is appended to research_digests\scheduler_<horizon>.log
cd /d "%~dp0"
if not exist research_digests mkdir research_digests
echo ===== %DATE% %TIME%  horizon=%1 ===== >> "research_digests\scheduler_%1.log"
"C:\Users\lfjim\AppData\Local\Microsoft\WindowsApps\python.exe" research_digest.py --horizon %1 >> "research_digests\scheduler_%1.log" 2>&1
echo ===== exit code %ERRORLEVEL% ===== >> "research_digests\scheduler_%1.log"
