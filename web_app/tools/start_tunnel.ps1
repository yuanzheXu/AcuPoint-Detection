# 穴位视觉 · 公网隧道（Cloudflare Quick Tunnel）
# 将本机 http://127.0.0.1:8000 暴露为公网 HTTPS 地址，手机蜂窝网络也能打开。
# 用法：双击 start_tunnel.bat，或 powershell -ExecutionPolicy Bypass -File tools\start_tunnel.ps1

$ErrorActionPreference = 'Stop'

$root    = Split-Path -Parent $PSScriptRoot
$exe     = Join-Path $PSScriptRoot 'cloudflared.exe'
$log     = Join-Path $root 'tunnel.log'
$outLog  = Join-Path $root 'tunnel.out.log'
$urlFile = Join-Path $root 'tunnel_url.txt'
$target  = 'http://127.0.0.1:8000'
$pattern = 'https://[a-z0-9-]+\.trycloudflare\.com'

function Write-Banner([string]$url) {
    Write-Host ''
    Write-Host '  ════════════════════════════════════════════════════════════' -ForegroundColor DarkCyan
    Write-Host '   穴位视觉 · 公网地址（手机可直接打开）' -ForegroundColor Cyan
    Write-Host ''
    Write-Host "   首页    $url/" -ForegroundColor White
    Write-Host "   用户端  $url/#/user/demo" -ForegroundColor White
    Write-Host "   实时    $url/#/user/live" -ForegroundColor White
    Write-Host "   管理    $url/#/admin/overview" -ForegroundColor White
    Write-Host ''
    Write-Host "   二维码  $url/api/qr?text=$([uri]::EscapeDataString("$url/"))" -ForegroundColor DarkGray
    Write-Host '  ════════════════════════════════════════════════════════════' -ForegroundColor DarkCyan
    Write-Host ''
}

function Get-PublicUrl([int]$TimeoutSec = 45) {
    $deadline = (Get-Date).AddSeconds($TimeoutSec)
    while ((Get-Date) -lt $deadline) {
        if (Test-Path $log) {
            $m = Select-String -Path $log -Pattern $pattern -AllMatches -ErrorAction SilentlyContinue |
                 Select-Object -First 1
            if ($m) { return $m.Matches[0].Value }
        }
        Start-Sleep -Milliseconds 500
    }
    return $null
}

if (-not (Test-Path $exe)) {
    Write-Host '  缺少 tools\cloudflared.exe，请先重新下载。' -ForegroundColor Red
    exit 1
}

# 1) 本机服务必须在线
$health = $null
try { $health = Invoke-RestMethod -Uri "$target/api/health" -TimeoutSec 6 } catch { $health = $null }
if (-not $health) {
    Write-Host '  本机服务未启动：请先双击 start.bat（端口 8000）。' -ForegroundColor Red
    exit 1
}
$ready = ($health.ready.PSObject.Properties | Where-Object { $_.Value }).Name -join ' / '
Write-Host "  本机服务在线，模型就绪：$ready" -ForegroundColor DarkGray

# 2) 已有可用隧道则复用
$running = @(Get-Process cloudflared -ErrorAction SilentlyContinue)
if ($running.Count -gt 0 -and (Test-Path $urlFile)) {
    $existing = (Get-Content $urlFile -Raw).Trim()
    if ($existing -match $pattern) {
        try {
            $probe = Invoke-RestMethod -Uri "$existing/api/health" -TimeoutSec 15
            if ($probe.ok) {
                Write-Host "  已有隧道在运行（PID $($running.Id -join ',')），复用现有地址。" -ForegroundColor Yellow
                Write-Banner $existing
                Write-Host '  关闭此窗口不会断开隧道；要停止请运行 stop_tunnel.bat。' -ForegroundColor DarkGray
                Read-Host '  按回车关闭本窗口'
                exit 0
            }
        } catch { }
    }
}

# 3) 清掉旧进程后重新建隧道
foreach ($p in $running) { try { Stop-Process -Id $p.Id -Force -ErrorAction Stop } catch { } }
Remove-Item $log, $outLog -ErrorAction SilentlyContinue
Write-Host '  正在建立 Cloudflare 隧道 ...' -ForegroundColor DarkGray

$proc = Start-Process -FilePath $exe `
    -ArgumentList @('tunnel', '--url', $target, '--no-autoupdate', '--protocol', 'http2', '--loglevel', 'info') `
    -RedirectStandardError $log -RedirectStandardOutput $outLog -WindowStyle Hidden -PassThru

$url = Get-PublicUrl 45
if (-not $url) {
    Write-Host '  隧道建立失败，日志末尾：' -ForegroundColor Red
    if (Test-Path $log) { Get-Content $log -Tail 15 }
    exit 1
}
Set-Content -Path $urlFile -Value $url -NoNewline -Encoding utf8
Write-Banner $url

# 4) 自检：经公网回环一次
try {
    $sw = [System.Diagnostics.Stopwatch]::StartNew()
    $pub = Invoke-RestMethod -Uri "$url/api/health" -TimeoutSec 30
    $ms = [int]$sw.ElapsedMilliseconds
    if ($pub.ok) { Write-Host "  公网自检通过（${ms} ms）" -ForegroundColor Green }
} catch {
    Write-Host "  公网自检未通过：$($_.Exception.Message)" -ForegroundColor Yellow
}

Write-Host '  隧道运行中。关闭此窗口不会断开；要停止请运行 stop_tunnel.bat。' -ForegroundColor DarkGray
Write-Host ''

# 5) 守护：进程退出后自动重建并刷新地址
while ($true) {
    Start-Sleep -Seconds 5
    if ($proc.HasExited) {
        Write-Host "  [$(Get-Date -Format HH:mm:ss)] 隧道断开，正在重连 ..." -ForegroundColor Yellow
        Remove-Item $log -ErrorAction SilentlyContinue
        $proc = Start-Process -FilePath $exe `
            -ArgumentList @('tunnel', '--url', $target, '--no-autoupdate', '--protocol', 'http2', '--loglevel', 'info') `
            -RedirectStandardError $log -RedirectStandardOutput $outLog -WindowStyle Hidden -PassThru
        $newUrl = Get-PublicUrl 45
        if ($newUrl -and $newUrl -ne $url) {
            $url = $newUrl
            Set-Content -Path $urlFile -Value $url -NoNewline -Encoding utf8
            Write-Banner $url
        }
    } elseif (-not (Test-Path $urlFile)) {
        Set-Content -Path $urlFile -Value $url -NoNewline -Encoding utf8
    }
}
