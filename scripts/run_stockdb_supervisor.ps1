<#
Run one inspectable StockDB supervision command and append its JSON to a log.
The installer schedules ensure-running at 18:45 and 19:25 Asia/Shanghai.
#>
param(
    [ValidateSet('status', 'start', 'ensure-running', 'diagnose', 'heal')]
    [string]$Command = 'status',
    [string]$StockDbHome = ''
)

$ErrorActionPreference = 'Stop'
$repo = Split-Path $PSScriptRoot -Parent
$python = Join-Path $repo '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $python)) { $python = 'python' }
if ($StockDbHome) { $env:STOCKDB_HOME = $StockDbHome }
if (-not $env:STOCKDB_HOME) {
    # Keep this file ASCII-only: Windows PowerShell 5.1 misreads UTF-8 without BOM.
    $stockDbFolder = -join ([char[]](0x6570, 0x636e, 0x5e93))
    $env:STOCKDB_HOME = Join-Path "D:\$stockDbFolder" 'stockdb'
}
$env:PYTHONUTF8 = '1'
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)

$logDir = Join-Path $repo 'logs\theme_close'
New-Item -ItemType Directory -Force -Path $logDir | Out-Null
$pythonArgs = @((Join-Path $repo 'scripts\stockdb_supervisor.py'), $Command)

$prev = $ErrorActionPreference
$ErrorActionPreference = 'Continue'
& $python -u @pythonArgs 2>&1 | Tee-Object -FilePath (Join-Path $logDir 'stockdb_supervisor.log') -Append
$exitCode = $LASTEXITCODE
$ErrorActionPreference = $prev
if ($exitCode -ne 0) {
    Write-Host "FAIL: StockDB $Command exit=$exitCode"
    exit $exitCode
}
Write-Host "OK: StockDB $Command"
exit 0
