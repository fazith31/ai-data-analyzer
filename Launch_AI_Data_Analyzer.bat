@echo off
title AI Data Analyzer - Native Desktop Launcher
color 0A
echo ========================================================
echo    Launching AI Data Analyzer in Native Desktop Mode
echo ========================================================

cd /d "%~dp0"

set EDGE_EXE="C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
set CHROME_EXE="C:\Program Files\Google\Chrome\Application\chrome.exe"

if exist %EDGE_EXE% (
    start "" %EDGE_EXE% --app=http://127.0.0.1:8000 --window-size=1360,900
) else if exist %CHROME_EXE% (
    start "" %CHROME_EXE% --app=http://127.0.0.1:8000 --window-size=1360,900
) else (
    start http://127.0.0.1:8000
)

echo [OK] Standalone Desktop App window opened!
exit
