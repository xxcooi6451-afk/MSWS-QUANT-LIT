<#
Friday (or any) main-force research weekly check.
ASCII-only for Windows PowerShell 5.1.

Usage:
  .\scripts\run_main_force_weekly.ps1
  .\scripts\run_main_force_weekly.ps1 -RefreshEvents
  .\scripts\run_main_force_weekly.ps1 -Tag 2026
#>
param(
    [string]$Tag = '',
    [switch]$RefreshEvents,
    [string]$Codes = '600519,300750,688981,000001,601318,300274',
    [string]$StockDbHome = ''
)

$ErrorActionPreference = 'Stop'
$repo = Split-Path $PSScriptRoot -Parent
$python = Join-Path $repo '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $python)) { $python = 'python' }

if ($StockDbHome) { $env:STOCKDB_HOME = $StockDbHome }
if (-not $env:STOCKDB_HOME) {
    $stockDbFolder = -join ([char[]](0x6570, 0x636e, 0x5e93))
    $env:STOCKDB_HOME = Join-Path "D:\$stockDbFolder" 'stockdb'
}
$env:PYTHONUTF8 = '1'
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)

$logDir = Join-Path $repo 'logs\main_force_weekly'
New-Item -ItemType Directory -Force -Path $logDir | Out-Null
$logFile = Join-Path $logDir ("weekly_" + (Get-Date -Format 'yyyyMMdd_HHmmss') + '.log')

if (-not $Tag) { $Tag = (Get-Date).Year.ToString() }

$prev = $ErrorActionPreference
$ErrorActionPreference = 'Continue'

if ($RefreshEvents) {
    Write-Host "Refreshing yearly events tag=$Tag ..."
    & $python -u -m scripts.research_main_force_yearly_events --codes $Codes --tag $Tag 2>&1 |
        Tee-Object -FilePath $logFile -Append
    if ($LASTEXITCODE -ne 0) {
        Write-Host "FAIL: yearly events exit=$LASTEXITCODE"
        exit $LASTEXITCODE
    }
}

Write-Host "Weekly check tag=$Tag ..."
& $python -u -m scripts.research_main_force_weekly_check --codes $Codes --tag $Tag --skip-run 2>&1 |
    Tee-Object -FilePath $logFile -Append
$exitCode = $LASTEXITCODE
$ErrorActionPreference = $prev

if ($exitCode -ne 0) {
    Write-Host "FAIL: weekly check exit=$exitCode (see $logFile)"
    exit $exitCode
}
Write-Host "OK: weekly check (log $logFile)"
exit 0
