# Acupoint Vision keepalive.
# Ensures the local FastAPI server (127.0.0.1:8000) and the Cloudflare quick
# tunnel are both alive; restarts whichever is down and rewrites tunnel_url.txt.
#
#   powershell -NoProfile -ExecutionPolicy Bypass -File tools\keepalive.ps1 -Once
#   powershell -NoProfile -ExecutionPolicy Bypass -File tools\keepalive.ps1
#
# -Once does a single check and exits (used by Task Scheduler and manual calls).
# Without -Once it loops forever with -Interval seconds between checks.

param(
    [switch]$Once,
    [int]$Interval = 1800
)

$ErrorActionPreference = 'SilentlyContinue'

$root    = Split-Path -Parent $PSScriptRoot
$exe     = Join-Path $PSScriptRoot 'cloudflared.exe'
# pythonw.exe has no console, so closing/ending the parent console cannot kill it.
$py      = Join-Path $root 'venv\Scripts\pythonw.exe'
if (-not (Test-Path $py)) { $py = Join-Path $root 'venv\Scripts\python.exe' }
$log     = Join-Path $root 'tunnel.log'
$outLog  = Join-Path $root 'tunnel.out.log'
$urlFile = Join-Path $root 'tunnel_url.txt'
$state   = Join-Path $root 'keepalive.state'
$keepLog = Join-Path $root 'keepalive.log'
$target  = 'http://127.0.0.1:8000'
$pattern = 'https://[a-z0-9-]+\.trycloudflare\.com'

function Log([string]$m) {
    $line = "[{0}] {1}" -f (Get-Date -Format 'yyyy-MM-dd HH:mm:ss'), $m
    Write-Host $line
    Add-Content -Path $keepLog -Value $line -Encoding UTF8
}

function Test-Server {
    try {
        $h = Invoke-RestMethod -Uri "$target/api/health" -TimeoutSec 8
        return [bool]$h.ok
    } catch { return $false }
}

function Get-ServerPids {
    @(Get-CimInstance Win32_Process -Filter "Name = 'python.exe' OR Name = 'pythonw.exe'" |
        Where-Object { $_.CommandLine -and $_.CommandLine -match 'server[\\/]app\.py' } |
        ForEach-Object { $_.ProcessId })
}

function Start-Server {
    Log 'local server is down, starting it'
    foreach ($p in (Get-ServerPids)) { Stop-Process -Id $p -Force }
    Start-Process -FilePath $py -ArgumentList 'server\app.py' -WorkingDirectory $root `
        -RedirectStandardOutput (Join-Path $root 'server_run.log') `
        -RedirectStandardError  (Join-Path $root 'server_err.log') `
        -WindowStyle Hidden
    for ($i = 0; $i -lt 90; $i++) {
        Start-Sleep -Seconds 2
        if (Test-Server) { Log 'local server is up'; return $true }
    }
    Log 'local server failed to start, see server_err.log'
    return $false
}

function Get-TunnelUrl([int]$timeoutSec = 60) {
    $deadline = (Get-Date).AddSeconds($timeoutSec)
    while ((Get-Date) -lt $deadline) {
        if (Test-Path $log) {
            $m = Select-String -Path $log -Pattern $pattern -AllMatches | Select-Object -First 1
            if ($m) { return $m.Matches[0].Value }
        }
        Start-Sleep -Milliseconds 500
    }
    return $null
}

function Start-Tunnel {
    Log 'tunnel is down, restarting cloudflared (URL will change)'
    foreach ($p in @(Get-Process cloudflared)) { Stop-Process -Id $p.Id -Force }
    Start-Sleep -Seconds 2
    Remove-Item $log, $outLog -ErrorAction SilentlyContinue
    Start-Process -FilePath $exe `
        -ArgumentList @('tunnel', '--url', $target, '--no-autoupdate', '--protocol', 'http2', '--loglevel', 'info') `
        -RedirectStandardError $log -RedirectStandardOutput $outLog -WindowStyle Hidden
    $u = Get-TunnelUrl 60
    if ($u) {
        Set-Content -Path $urlFile -Value $u -NoNewline -Encoding ascii
        Log "tunnel url is $u"
        return $u
    }
    Log 'tunnel failed to start, see tunnel.log'
    return $null
}

function Test-Public([string]$url) {
    if (-not $url) { return @{ ok = $false; ms = 0 } }
    try {
        $sw = [System.Diagnostics.Stopwatch]::StartNew()
        $r = Invoke-RestMethod -Uri "$url/api/health" -TimeoutSec 25
        return @{ ok = [bool]$r.ok; ms = [int]$sw.ElapsedMilliseconds }
    } catch {
        return @{ ok = $false; ms = 0 }
    }
}

function Check {
    $serverOk = Test-Server
    if (-not $serverOk) {
        # Record whether the process was gone or just unresponsive - tells us
        # whether something kills it or it merely hangs.
        $pids = Get-ServerPids
        $live = @(Get-Process -Id $pids -ErrorAction SilentlyContinue)
        $ws = 0
        if ($live.Count -gt 0) { $ws = [int]((($live | Measure-Object -Property WS -Sum).Sum) / 1MB) }
        Log ("health probe failed: pids=[{0}] alive={1} ws={2}MB" -f ($pids -join ','), $live.Count, $ws)
        $serverOk = Start-Server
    }

    $cf  = @(Get-Process cloudflared)
    $url = $null
    if (Test-Path $urlFile) { $url = (Get-Content $urlFile -Raw).Trim() }
    if ($cf.Count -eq 0 -or $url -notmatch $pattern) { $url = Start-Tunnel }

    $probe = Test-Public $url
    $fails = 0
    if (Test-Path $state) { $fails = [int]((Get-Content $state -Raw).Trim()) }

    if ($probe.ok) {
        $fails = 0
        Log "OK local=up tunnel=up public=ok ($($probe.ms) ms) url=$url"
    } else {
        $fails++
        Log "WARN public probe failed ($fails/2) serverOk=$serverOk url=$url"
        if ($fails -ge 2) {
            $fails = 0
            $url = Start-Tunnel
            $probe = Test-Public $url
            if ($probe.ok) { Log "OK rebuilt tunnel works ($($probe.ms) ms) url=$url" }
            else { Log 'WARN rebuilt tunnel still not reachable' }
        }
    }

    Set-Content -Path $state -Value $fails -Encoding ascii
    return $url
}

if ($Once) {
    $u = Check
    Write-Output "URL=$u"
    exit 0
}

while ($true) {
    Check
    Start-Sleep -Seconds $Interval
}
