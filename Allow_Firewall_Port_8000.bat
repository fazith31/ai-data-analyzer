@echo off
title AI Data Analyzer - Allow Firewall Port 8000
echo ========================================================
echo    Opening Port 8000 in Windows Defender Firewall
echo ========================================================

:: Check for Administrative Privileges and auto-elevate
net session >nul 2>&1
if %errorLevel% neq 0 (
    echo [*] Requesting administrator permission...
    powershell -Command "Start-Process '%~f0' -Verb RunAs"
    exit /b
)

echo [*] Adding Inbound Firewall Rule for Port 8000...
netsh advfirewall firewall add rule name="AI Data Analyzer Port 8000" dir=in action=allow protocol=TCP localport=8000 >nul 2>&1

if %errorLevel% equ 0 (
    echo.
    echo ========================================================
    echo   [SUCCESS] Port 8000 is now OPEN in Windows Firewall!
    echo ========================================================
    echo.
    echo Your mobile phone can now connect directly via:
    echo http://10.61.255.102:8000
    echo.
) else (
    echo.
    echo [!] Could not add firewall rule automatically.
)

pause

