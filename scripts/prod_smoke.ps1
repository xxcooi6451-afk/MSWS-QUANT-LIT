<#
本机生产烟雾检查（MVP Prod 门禁）。
用法:
  powershell -ExecutionPolicy Bypass -File scripts\prod_smoke.ps1 [-Port 8899] [-StartIfDown] [-SkipBacktest]

步骤:
  1) .venv + 关键 quant 模块 import
  2) 探测/可选启动 8899
  3) GET /api/health
  4) 本地最小 next_open 回测（可 -SkipBacktest）
#>
param(
    [int]$Port = 8899,
    [switch]$StartIfDown,
    [switch]$SkipBacktest,
    [switch]$RequireAuth
)

$ErrorActionPreference = 'Stop'
$repo = Split-Path $PSScriptRoot -Parent
$python = Join-Path $repo '.venv\Scripts\python.exe'

function Fail([string]$msg) {
    Write-Host "FAIL: $msg"
    exit 1
}

function Invoke-Py([string]$Code) {
    # 原生进程写 stderr 在 $ErrorActionPreference=Stop 下会变终止错误；临时放宽。
    $prev = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    & $python -c $Code 2>&1 | ForEach-Object {
        if ($_ -is [System.Management.Automation.ErrorRecord]) {
            Write-Host $_.ToString()
        } else {
            Write-Host $_
        }
    }
    $rc = $LASTEXITCODE
    $ErrorActionPreference = $prev
    return $rc
}

if (-not (Test-Path $python)) {
    Fail "缺少生产解释器 $python"
}

if ($env:VIBE_AUTH_DISABLED -eq '1') {
    Write-Host "WARN: 当前环境 VIBE_AUTH_DISABLED=1（非生产口径）。烟雾仍继续；StartIfDown 将拒绝自动启动。"
}

Write-Host "==> [1/4] import 关键 quant 模块"
$rc = Invoke-Py @"
import sys
mods = [
    'quant',
    'quant.engine_v2',
    'quant.policies',
    'quant.data.providers.tdx_local',
    'quant.services.backtest_service',
]
failed = []
for m in mods:
    try:
        __import__(m)
        print('  ok', m)
    except Exception as e:
        failed.append((m, e))
        print('  FAIL', m, ':', e)
if failed:
    sys.exit(1)
print('IMPORT_OK')
"@
if ($rc -ne 0) { Fail "关键模块 import 失败" }

Write-Host "==> [2/4] 探测 http://127.0.0.1:$Port/api/health"
$healthUrl = "http://127.0.0.1:$Port/api/health"
$up = $false
try {
    $r = Invoke-RestMethod -Uri $healthUrl -TimeoutSec 3
    if ($r.ok) { $up = $true; Write-Host "  已在运行: ok=$($r.ok) version=$($r.version)" }
} catch {
    Write-Host "  当前未响应"
}

if (-not $up) {
    if (-not $StartIfDown) {
        Fail "端口 $Port 无健康响应。先跑 deploy\prod_start.ps1，或加 -StartIfDown"
    }
    if ($env:VIBE_AUTH_DISABLED -eq '1') {
        Fail "StartIfDown 拒绝在 VIBE_AUTH_DISABLED=1 下自动启动。请清除该变量后执行 deploy\prod_start.ps1，或显式 -AllowAuthDisabled（仅调试）。"
    }
    Write-Host "  调用 prod_start.ps1 …"
    $prev = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    & powershell -ExecutionPolicy Bypass -File (Join-Path $repo 'deploy\prod_start.ps1') -Port $Port
    $startRc = $LASTEXITCODE
    $ErrorActionPreference = $prev
    if ($startRc -ne 0) { Fail "prod_start 失败" }
    $r = Invoke-RestMethod -Uri $healthUrl -TimeoutSec 5
    if (-not $r.ok) { Fail "启动后 health 仍失败" }
}

Write-Host "==> [3/4] health 再确认"
$r = Invoke-RestMethod -Uri $healthUrl -TimeoutSec 5
if (-not $r.ok) { Fail "health.ok != true: $($r | ConvertTo-Json -Compress)" }
Write-Host "  OK version=$($r.version) disk_used_pct=$($r.disk_used_pct)"
if ($null -ne $r.auth_disabled -and $r.auth_disabled -eq $true) {
    $msg = "health.auth_disabled=true（非生产口径；请清除 VIBE_AUTH_DISABLED 后重启）"
    if ($RequireAuth) { Fail $msg }
    Write-Host "WARN: $msg"
}
if ($RequireAuth) {
    try {
        $auth = Invoke-RestMethod -Uri "http://127.0.0.1:$Port/api/auth/status" -TimeoutSec 5
        if ($auth.auth_required -ne $true) {
            Fail "RequireAuth: /api/auth/status.auth_required 应为 true"
        }
        Write-Host "  auth_required=true token_set=$($auth.token_set)"
    } catch {
        Fail "RequireAuth: 无法读取 /api/auth/status — $($_.Exception.Message)"
    }
}
if ($r.optional_deps) {
    $miss = @($r.optional_deps.PSObject.Properties | Where-Object { -not $_.Value } | ForEach-Object { $_.Name })
    if ($miss.Count) { Write-Host ("  optional_deps missing: " + ($miss -join ', ')) }
}

if ($SkipBacktest) {
    Write-Host "==> [4/4] 跳过回测（-SkipBacktest）"
    Write-Host "SMOKE_OK"
    exit 0
}

Write-Host "==> [4/4] 本地最小 next_open 回测"
$rc = Invoke-Py @"
from quant.engine_v2 import run_next_open
from quant.policies import CostPolicy, ExecutionPolicy

bars = []
for i in range(12):
    d = f'2024-03-{i+1:02d}'
    px = 100.0 + i
    bars.append({
        'date': d, 'open': px, 'high': px + 1, 'low': px - 1,
        'close': px, 'volume': 10000,
    })
signals = [1] + [0] * 5 + [-1] + [0] * (len(bars) - 7)
cost = CostPolicy(fee_rate=0.0003, slippage_rate=0.001)
exe = ExecutionPolicy(timing='next_open', delay_bars=1, max_wait_bars=10)
nav, trades = run_next_open(bars, signals, cost, exe, 100_000.0)
assert nav and trades, (len(nav), len(trades))
print('  bars', len(bars), 'nav', len(nav), 'trades', len(trades))
print('BACKTEST_OK')
"@
if ($rc -ne 0) { Fail "最小回测失败" }

Write-Host "SMOKE_OK"
exit 0
