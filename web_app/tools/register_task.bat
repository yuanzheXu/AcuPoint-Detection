@echo off
rem Keepalive tasks: every 30 minutes, plus once at logon.
rem Remove with: schtasks /Delete /TN "AcupointWebKeepalive" /F
rem              schtasks /Delete /TN "AcupointWebKeepaliveLogon" /F
schtasks /Create /TN "AcupointWebKeepalive" /TR "powershell.exe -NoProfile -WindowStyle Hidden -ExecutionPolicy Bypass -File D:\acupoint_web\tools\keepalive.ps1 -Once" /SC MINUTE /MO 30 /F
schtasks /Create /TN "AcupointWebKeepaliveLogon" /TR "powershell.exe -NoProfile -WindowStyle Hidden -ExecutionPolicy Bypass -File D:\acupoint_web\tools\keepalive.ps1 -Once" /SC ONLOGON /F
