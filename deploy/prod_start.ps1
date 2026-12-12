<#
Vibe Trading 生产启动脚本（Windows 本机部署）
用法:
  powershell -ExecutionPolicy Bypass -File deploy\prod_start.ps1 [-Port 8899]
  powershell -ExecutionPolicy Bypass -File deploy\prod_start.ps1 -AllowAuthDisabled   # 仅本地调试

动作: 检查 .venv / 鉴权 → 停旧进程 → 后台启动 app_server → 健康检查 → 输出预览地址
#>
param(
    [int]$Port = 8899,
    [switch]$AllowAuthDisabled
)

$ErrorActionPreference = 'Stop'
$repo = Split-Path $PSScriptRoot -Parent
$deploy = $PSScriptRoot
$logDir = Join-Path $repo 'logs\server'
New-Item -ItemType Directory -Force $logDir | Out-Null
$ts = Get-Date -Format 'yyyyMMdd_HHmmss'
$outLog = Join-Path $logDir "server_$ts.out.log"
$errLog = Join-Path $logDir "server_$ts.err.log"
$pidFile = Join-Path $logDir 'server.pid'
$tokenFile = Join-Path $deploy 'data\auth_token.txt'

# ── 0) 生产前置检查 ──────────────────────────────────────────
$python = Join-Path $repo '.venv\Scripts\python.exe'
if (-not (Test-Path $python)) {
    Write-Host "FAIL: 未找到生产解释器 $python"
    Write-Host "请先创建/激活本机 .venv（python -m venv .venv && .\.venv\Scripts\pip install -e .）"
    exit 1
}

$authDisabled = ($env:VIBE_AUTH_DISABLED -eq '1')
if ($authDisabled -and -not $AllowAuthDisabled) {
    Write-Host "FAIL: 检测到 VIBE_AUTH_DISABLED=1，生产启动默认拒绝。"
    Write-Host "若确需本地无鉴权调试，请显式传入 -AllowAuthDisabled。"
    exit 1
}
if ($authDisabled -and $AllowAuthDisabled) {
    Write-Host "WARN: 鉴权已禁用（VIBE_AUTH_DISABLED=1 + -AllowAuthDisabled），仅供本地调试。"
}

Write-Host "token 文件: $tokenFile"
if (-not (Test-Path $tokenFile)) {
    Write-Host "INFO: token 文件尚不存在；首次启动 app_server 会自动生成。"
} else {
    Write-Host "INFO: 启动后用 Authorization: Bearer TOKEN 访问受保护 API（见上方文件）。"
}

# ── 1) 停掉端口占用/上次记录的旧进程 ────────────────────────
if (Test-Path $pidFile) {
    $old = Get-Content $pidFile -ErrorAction SilentlyContinue
    if ($old) { Stop-Process -Id ([int]$old) -Force -ErrorAction SilentlyContinue }
    Remove-Item $pidFile -Force -ErrorAction SilentlyContinue
}
Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue |
  ForEach-Object { Stop-Process -Id $_.OwningProcess -Force -ErrorAction SilentlyContinue }
Start-Sleep -Seconds 1

# ── 2) 后台启动（日志落盘，窗口不驻留） ─────────────────────
$env:PORT = "$Port"
$env:PYTHONPATH = $repo + ';' + $env:PYTHONPATH
if (-not $env:QUANT_MINING_TASKS) {
    $env:QUANT_MINING_TASKS = Join-Path $repo 'deploy\data\mining_tasks.json'
}
$p = Start-Process -FilePath $python -ArgumentList '-u','deploy/app_server.py' `
  -WorkingDirectory $repo -WindowStyle Hidden -PassThru `
  -RedirectStandardOutput $outLog -RedirectStandardError $errLog
Set-Content $pidFile $p.Id

# ── 3) 健康检查（最长 20s） ─────────────────────────────────
$ok = $false
foreach ($i in 1..40) {
    Start-Sleep -Milliseconds 500
    try {
        $r = Invoke-RestMethod -Uri "http://127.0.0.1:$Port/api/health" -TimeoutSec 2
        if ($r.ok) { $ok = $true; break }
    } catch {}
}
if (-not $ok) {
    Write-Host "FAIL: health check timeout, pid=$(Get-Content $pidFile -ErrorAction SilentlyContinue), see $errLog"
    if (Test-Path $errLog) {
        Write-Host "──── err log (last 50 lines) ────"
        Get-Content $errLog -Tail 50 | ForEach-Object { Write-Host $_ }
        Write-Host "────────────────────────────────"
    } else {
        Write-Host "(err log missing: $errLog)"
    }
    exit 1
}
Write-Host "OK: Vibe Trading on http://localhost:$Port/  pid=$(Get-Content $pidFile)"
Write-Host "logs: $outLog"
Write-Host "mining tasks: $env:QUANT_MINING_TASKS"
Write-Host "token: $tokenFile"
