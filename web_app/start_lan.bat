@echo off
chcp 65001 >nul
cd /d "%~dp0"
if not exist "venv\Scripts\python.exe" (
  echo 未找到虚拟环境，请先运行 install.bat。
  pause
  exit /b 1
)
venv\Scripts\python.exe server\make_cert.py
for /f "delims=" %%i in ('venv\Scripts\python.exe server\lan_ip.py') do set LANIP=%%i
set ACU_HOST=0.0.0.0
set ACU_PORT=8443
set ACU_SSL_CERT=%CD%\certs\server.crt
set ACU_SSL_KEY=%CD%\certs\server.key
echo.
echo 本机：      https://localhost:8443
echo 手机同一 Wi-Fi：https://%LANIP%:8443
echo.
echo 手机首次打开会提示证书不受信任，选择继续访问。
echo 若摄像头仍被浏览器拦截，可在页面里下载 CA 并安装后重试。
echo Windows 防火墙若弹窗，请允许专用网络访问。
echo.
start "" cmd /c "timeout /t 8 >nul & start "" https://localhost:8443"
venv\Scripts\python.exe server\app.py
pause
