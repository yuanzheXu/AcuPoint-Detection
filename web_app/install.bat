@echo off
chcp 65001 >nul
cd /d "%~dp0"
python -m venv --system-site-packages venv
venv\Scripts\python.exe -m pip install --upgrade pip
venv\Scripts\python.exe -m pip install ultralytics timm fastapi uvicorn python-multipart
echo.
echo 安装完成。双击 start.bat 启动站点。
pause
