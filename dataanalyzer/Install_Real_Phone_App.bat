@echo off
title AI Data Analyzer - Real Mobile App Installer
color 0A
echo ========================================================
echo    AI Data Analyzer - Real Mobile App Installer
echo ========================================================
echo.

cd /d "%~dp0"

set PYTHON_EXE="%~dp0..\venv\Scripts\python.exe"
if not exist %PYTHON_EXE% (
    set PYTHON_EXE="%~dp0venv\Scripts\python.exe"
    if not exist %PYTHON_EXE% (
        set PYTHON_EXE=python
    )
)

echo [*] Starting Django backend and generating secure mobile link...
%PYTHON_EXE% mobile_launcher.py
pause

