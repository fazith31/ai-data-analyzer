@echo off
title AI Data Analyzer - Cloudflare Mobile Tunnel
color 0B
echo ========================================================
echo   AI Data Analyzer - Cloudflare HTTPS Tunnel
echo ========================================================
echo.

cd /d "%~dp0"

if not exist cloudflared.exe (
    if exist "..\cloudflared.exe" (
        copy "..\cloudflared.exe" "cloudflared.exe" >nul
    ) else (
        echo [*] Downloading Cloudflare tunnel helper (one-time setup)...
        curl.exe -Lo cloudflared.exe "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-windows-amd64.exe"
    )
)

echo.
echo [*] Starting secure tunnel to port 8000...
echo ========================================================
echo Look for the link ending in .trycloudflare.com below:
echo ========================================================
echo.

cloudflared.exe tunnel --url http://127.0.0.1:8000
pause

