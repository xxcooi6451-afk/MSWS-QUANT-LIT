<#
Dashboard（P4-B 实验栈）启动包装 — 非生产主入口。
缺 fastapi/uvicorn 或弱 SECRET_KEY 时 exit 2。
#>
param(
    [int]$Port = 8000,
    [string]$HostAddr = '127.0.0.1'
)

$ErrorActionPreference = 'Stop'
$repo = Split-Path $PSScriptRoot -Parent
$python = Join-Path $repo '.venv\Scripts\python.exe'
if (-not (Test-Path $python)) { $python = 'python' }

Write-Host "WARN: dashboard 为实验栈（见 dashboard\EXPERIMENTAL.md）。生产请用 deploy\prod_start.ps1"

& $python (Join-Path $PSScriptRoot 'check_dashboard_ready.py')
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

$env:PYTHONPATH = (Join-Path $repo 'dashboard\backend') + ';' + $repo + ';' + $env:PYTHONPATH
Set-Location (Join-Path $repo 'dashboard\backend')
& $python -m uvicorn app.main:app --host $HostAddr --port $Port
