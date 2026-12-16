# Registers (or removes) the Windows scheduled task that keeps the site online.
#
#   powershell -ExecutionPolicy Bypass -File tools\register_keepalive_task.ps1
#   powershell -ExecutionPolicy Bypass -File tools\register_keepalive_task.ps1 -Remove
#
# The task runs tools\keepalive.ps1 -Once every 30 minutes and once at logon.

param([switch]$Remove)

$ErrorActionPreference = 'Stop'
$name = 'AcupointWebKeepalive'

if ($Remove) {
    Unregister-ScheduledTask -TaskName $name -Confirm:$false
    Write-Host "removed task $name"
    exit 0
}

$script = Join-Path $PSScriptRoot 'keepalive.ps1'
$action = New-ScheduledTaskAction -Execute 'powershell.exe' `
    -Argument ('-NoProfile -WindowStyle Hidden -ExecutionPolicy Bypass -File "{0}" -Once' -f $script)

$atLogon = New-ScheduledTaskTrigger -AtLogOn
$repeat  = New-ScheduledTaskTrigger -Once -At ((Get-Date).AddMinutes(30)) `
    -RepetitionInterval (New-TimeSpan -Minutes 30) `
    -RepetitionDuration (New-TimeSpan -Days 3650)

$settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries `
    -StartWhenAvailable -MultipleInstances IgnoreNew -ExecutionTimeLimit (New-TimeSpan -Minutes 30)

Register-ScheduledTask -TaskName $name -Action $action -Trigger @($atLogon, $repeat) `
    -Settings $settings -Description 'Keep the acupoint web server and Cloudflare tunnel online' -Force | Out-Null

Write-Host "registered task $name"
Get-ScheduledTask -TaskName $name | Select-Object TaskName, State | Format-Table -AutoSize
