@echo off
chcp 65001 >nul
cd /d "%~dp0"
if not exist "venv\Scripts\python.exe" (
  echo.
  echo 未找到虚拟环境。请先运行 install.bat。
  echo.
  pause
  exit /b 1
)
start "" cmd /c "timeout /t 8 >nul & start "" http://127.0.0.1:8000"
echo 穴位视觉已启动：http://127.0.0.1:8000
echo 关闭此窗口即停止服务。
venv\Scripts\python.exe server\app.py
pause
