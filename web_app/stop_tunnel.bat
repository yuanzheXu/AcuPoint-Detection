@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo 正在停止公网隧道 ...
taskkill /IM cloudflared.exe /F >nul 2>&1
if exist "tunnel_url.txt" del /q "tunnel_url.txt"
echo 已停止。本机服务（8000 端口）不受影响。
pause
