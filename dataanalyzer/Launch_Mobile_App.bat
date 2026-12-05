@echo off
title AI Data Analyzer - Mobile Launcher
color 0B
echo ========================================================
echo    Starting AI Data Analyzer for Mobile & Remote
echo ========================================================

cd /d "%~dp0"

set PYTHON_EXE="%~dp0..\venv\Scripts\python.exe"
if not exist %PYTHON_EXE% (
    set PYTHON_EXE="%~dp0venv\Scripts\python.exe"
    if not exist %PYTHON_EXE% (
        set PYTHON_EXE=python
    )
)

%PYTHON_EXE% mobile_launcher.py
pause

