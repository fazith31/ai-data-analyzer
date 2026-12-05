@echo off
title AI Data Analyzer - Live Mobile HTTPS Tunnel
color 0A
echo ========================================================
echo   Connecting to Secure Mobile HTTPS Tunnel (localhost.run)
echo ========================================================
echo.
echo [*] Ensure Django server is running on port 8000...
echo [*] Connecting... (No account or password needed)
echo.
echo Look for the link starting with https:// below:
echo ========================================================
echo.

ssh -o StrictHostKeyChecking=no -R 80:localhost:8000 nokey@localhost.run

echo.
echo [Tunnel disconnected]
pause

